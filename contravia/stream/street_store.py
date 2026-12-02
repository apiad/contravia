"""The indexed CTG container and its lazy, read-only record views."""

from __future__ import annotations

import json
import sqlite3
import struct
import zlib
from collections.abc import Mapping, Sequence
from contextlib import closing
from operator import index
from pathlib import Path
from threading import Lock

SQLITE_MAGIC = b"SQLite format 3\0"
APPLICATION_ID = 0x43544700
VERSION = 4
INDEXED_VERSIONS = (2, 3, VERSION)
CACHE_KIB = 8192
KEY_BATCH = 512
COARSE_WIDTH = 10

_SCHEMA = """
CREATE TABLE manifest (record TEXT NOT NULL);
CREATE TABLE nodes (id TEXT PRIMARY KEY, record BLOB NOT NULL) WITHOUT ROWID;
CREATE TABLE profiles (ref INTEGER PRIMARY KEY, record BLOB NOT NULL);
CREATE TABLE turn_rules (ref INTEGER PRIMARY KEY, record BLOB NOT NULL);
CREATE TABLE edges (
    ref INTEGER PRIMARY KEY, id TEXT NOT NULL, width REAL NOT NULL,
    x0 REAL NOT NULL, z0 REAL NOT NULL, x1 REAL NOT NULL, z1 REAL NOT NULL,
    record BLOB NOT NULL
);
CREATE UNIQUE INDEX edge_id ON edges(id);
CREATE VIRTUAL TABLE boxes USING rtree(ref, x0, x1, z0, z1);
CREATE VIRTUAL TABLE coarse_boxes USING rtree(ref, x0, x1, z0, z1);
CREATE VIRTUAL TABLE country_boxes USING rtree(ref, x0, x1, z0, z1);
CREATE TABLE map_lines (
    ref INTEGER PRIMARY KEY, points BLOB NOT NULL, surface TEXT, layer INTEGER NOT NULL, joins INTEGER NOT NULL
);
"""


def _encode(record):
    return json.dumps(record, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _pack(record):
    return zlib.compress(_encode(record).encode(), level=1)


def _unpack(record):
    return json.loads(zlib.decompress(record))


def _encode_map_line(row):
    ref, points, _, surface, layer, start, end = row
    packed = struct.pack(f"<{2 * len(points)}d", *(coordinate for point in points for coordinate in point))
    return ref, packed, surface, layer, int(start) | (int(end) << 1)


def write(path: Path, data: dict, country, map_rows) -> None:
    """Write an indexed database at the packer's temporary path."""
    names = ("nodes", "edges", "profiles", "turn_rules")
    manifest = {key: value for key, value in data.items() if key not in names}
    manifest["counts"] = {name: len(data[name]) for name in names}
    if not manifest["counts"]["edges"]:
        raise ValueError("empty street graph")
    edges, profiles = data["edges"], data["profiles"]
    with closing(sqlite3.connect(path)) as db:
        # The packer only publishes the file after the entire transaction succeeds.
        db.executescript(f"""
            PRAGMA application_id = {APPLICATION_ID};
            PRAGMA user_version = {VERSION};
            PRAGMA journal_mode = OFF;
            PRAGMA cache_size = -{CACHE_KIB};
            PRAGMA temp_store = FILE;
            {_SCHEMA}
        """)
        db.execute("INSERT INTO manifest VALUES (?)", (_encode(manifest),))
        db.executemany("INSERT INTO nodes VALUES (?, ?)",
                       ((key, _pack(record)) for key, record in sorted(data["nodes"].items())))
        for table in ("profiles", "turn_rules"):
            db.executemany(f"INSERT INTO {table} VALUES (?, ?)",
                           ((ref, _pack(record)) for ref, record in enumerate(data[table], 1)))
        db.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
            (ref, edge["id"], profiles[edge["profile"]]["width_m"], *edge["bbox"], _pack(edge))
            for ref, edge in enumerate(edges, 1)
        ))
        db.execute("INSERT INTO boxes SELECT ref, x0, x1, z0, z1 FROM edges")
        db.execute("INSERT INTO coarse_boxes SELECT ref, x0, x1, z0, z1 FROM edges WHERE width >= ?",
                   (COARSE_WIDTH,))
        db.executemany("INSERT INTO map_lines VALUES (?, ?, ?, ?, ?)", map(_encode_map_line, map_rows))
        db.executemany("INSERT INTO country_boxes SELECT ref, x0, x1, z0, z1 FROM edges WHERE ref = ?",
                       ((ref,) for ref in sorted(country)))
        db.commit()


class StreetStore:
    """Share one bounded SQLite page cache across native worker threads."""

    def __init__(self, path: Path):
        # The producer replaces completed packs atomically. Open readers keep their
        # original file. Never edit or truncate an installed database in place.
        self._db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                   uri=True, check_same_thread=False)
        self._lock = Lock()
        try:
            self._db.execute(f"PRAGMA cache_size = -{CACHE_KIB}")
            self.version = self.one("PRAGMA user_version")
            if self.one("PRAGMA application_id") != APPLICATION_ID or self.version not in INDEXED_VERSIONS:
                raise ValueError(f"unsupported format or version {self.version} for CTG; supported versions: {INDEXED_VERSIONS}")
            self.manifest = json.loads(self.one("SELECT record FROM manifest"))
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._lock:
            self._db.close()

    def one(self, sql, args=()):
        with self._lock:
            row = self._db.execute(sql, args).fetchone()
        return row[0] if row is not None else None

    def keys(self, after):
        with self._lock:
            if after is None:
                rows = self._db.execute("SELECT id FROM nodes ORDER BY id LIMIT ?", (KEY_BATCH,))
            else:
                rows = self._db.execute("SELECT id FROM nodes WHERE id > ? ORDER BY id LIMIT ?", (after, KEY_BATCH))
            return [key for key, in rows]

    def edge_ref(self, ident):
        ref = self.one("SELECT ref FROM edges WHERE id = ?", (ident,))
        if ref is None:
            raise KeyError(ident)
        return ref

    def query(self, bounds, width):
        x0, z0, x1, z1 = map(float, bounds)
        # R*Tree coordinates round outwards to float32. Recheck the original
        # float64 bounds so boundary queries return precisely the legacy refs.
        table = "coarse_boxes" if width >= COARSE_WIDTH else "boxes"
        with self._lock:
            rows = self._db.execute(f"""
                SELECT edges.ref FROM {table} AS b CROSS JOIN edges ON edges.ref = b.ref
                WHERE b.x0 <= ? AND b.x1 >= ? AND b.z0 <= ? AND b.z1 >= ?
                  AND edges.x0 <= ? AND edges.x1 >= ? AND edges.z0 <= ? AND edges.z1 >= ?
                  AND edges.width >= ?
            """, (x1, x0, z1, z0, x1, x0, z1, z0, width))
            refs = [ref for ref, in rows]
        return tuple(sorted(refs))

    def map_lines(self, bounds, width, country):
        """Read only intersecting rows, releasing the shared lock between batches."""
        x0, z0, x1, z1 = map(float, bounds)
        table = "country_boxes" if country else "coarse_boxes" if width >= COARSE_WIDTH else "boxes"
        args = (x1, x0, z1, z0, x1, x0, z1, z0, width)
        with self._lock:
            cursor = self._db.execute(f"""
                SELECT e.ref, m.points, e.width, m.surface, m.layer, m.joins
                FROM {table} AS b
                CROSS JOIN edges AS e ON e.ref = b.ref
                CROSS JOIN map_lines AS m ON m.ref = e.ref
                WHERE b.x0 <= ? AND b.x1 >= ? AND b.z0 <= ? AND b.z1 >= ?
                  AND e.x0 <= ? AND e.x1 >= ? AND e.z0 <= ? AND e.z1 >= ?
                  AND e.width >= ?
            """, args)
        try:
            while True:
                with self._lock:
                    rows = cursor.fetchmany(KEY_BATCH)
                if not rows:
                    break
                for ref, packed, full_width, surface, layer, joins in rows:
                    points = tuple(struct.iter_unpack("<dd", packed))
                    yield ref, points, full_width, surface, layer, bool(joins & 1), bool(joins & 2)
        finally:
            with self._lock:
                cursor.close()

    def map_records(self, bounds, width, select_profile):
        """Read edge records, shared profiles and endpoint nodes in batches."""
        refs = self.query(bounds, width)
        profiles = {}
        for offset in range(0, len(refs), KEY_BATCH // 2):
            edge_batch = self._map_lookup("edges", "ref", refs[offset:offset + KEY_BATCH // 2])
            missing = {edge["profile"] + 1 for edge in edge_batch.values()} - profiles.keys()
            profiles.update(self._map_lookup("profiles", "ref", missing))
            selected = [(ref, edge, profiles[edge["profile"] + 1]) for ref, edge in edge_batch.items()
                        if select_profile(profiles[edge["profile"] + 1])]
            nodes = self._map_lookup("nodes", "id", {edge[k] for _, edge, _ in selected for k in ("a", "b")})
            for ref, edge, profile in selected:
                yield ref, edge, profile, nodes[edge["a"]], nodes[edge["b"]]

    def _map_lookup(self, table, column, keys):
        if not keys:
            return {}
        marks = ",".join("?" for _ in keys)
        with self._lock:
            rows = self._db.execute(
                f"SELECT {column}, record FROM {table} WHERE {column} IN ({marks}) ORDER BY {column}", tuple(keys)
            ).fetchall()
        return {key: _unpack(record) for key, record in rows}


class NodeRecords(Mapping):
    """Expose node rows by OSM string ID."""

    def __init__(self, store, count):
        self._store, self._count = store, count

    def __len__(self):
        return self._count

    def __iter__(self):
        after = None
        while keys := self._store.keys(after):
            yield from keys
            after = keys[-1]

    def __getitem__(self, key):
        if not isinstance(key, str):
            raise KeyError(key)
        record = self._store.one("SELECT record FROM nodes WHERE id = ?", (key,))
        if record is None:
            raise KeyError(key)
        return _unpack(record)


class Records(Sequence):
    """Expose packed rows in source order using zero-based sequence indexing."""

    def __init__(self, store, table, count):
        self._store, self._table, self._count = store, table, count

    def __len__(self):
        return self._count

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(self._count))]
        i = index(key)
        if i < 0:
            i += self._count
        if not 0 <= i < self._count:
            raise IndexError(key)
        record = self._store.one(f"SELECT record FROM {self._table} WHERE ref = ?", (i + 1,))
        if record is None:
            raise ValueError(f"missing {self._table} record {i + 1}")
        return _unpack(record)
