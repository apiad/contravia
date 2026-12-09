"""Closed ground-level block faces from the normalized street footprint.

A block face is the land enclosed by the ground-level edges of the normalized road network: the two
corridor sides of every edge and the packed ring of every junction. Bridges, tunnels and the decks of
compounds carry no ground boundary, so a road above a block never closes it. The lines are the same
station and mouth geometry the street surface draws, so a face meets the kerb exactly.

Only closed rings are kept. A face cut by the requested window never becomes a polygon, so a tile border
cannot invent a block. Each face is identified by the source boundary pieces that enclose it, quantized in
world metres: the same face has the same identity when a neighbouring tile asks for it, and a face spanning
a tile seam is the same object on both sides.

Traffic islands, medians and the road surface are not blocks. A face covered by a corridor ribbon or a
junction plate is road; a face inside a junction ring is an island; a narrow face between the two
carriageways of one named street is a median. The work runs outside the frame and is cached per tile, like
the street mesh.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from weakref import WeakValueDictionary

import numpy as np
import shapely
from shapely.ops import polygonize

HALO = 160.0  # metres of graph context beyond the requested box
SNAP = 0.01  # metres: packed mouths and station samples agree to a millimetre, round both to a centimetre
MIN_BLOCK = 8.0  # m², below this a closed ring is a road gap rather than a block
MAX_BLOCK = 30_000.0  # m², as in contravia.prepare: larger faces are not city blocks
MAX_MEDIAN = 23.0  # metres: a face narrower than this between opposing carriageways is a median
TRAFFIC_ISLAND = 120.0  # m²: a small face at a slip lane is an island, not a block
REGIONS = 32  # recent level-1 regions kept decoded
CACHE_VERSION = 1
CACHE = 4096  # cached corridor and junction boundaries


@dataclass(frozen=True)
class BlockFace:
    """One closed land face, its area and the boundary pieces that identify it."""

    id: int
    polygon: shapely.Polygon
    sources: tuple[str, ...]

    @property
    def area(self) -> float:
        return float(self.polygon.area)

    @property
    def centre(self) -> tuple[float, float]:
        point = self.polygon.representative_point()
        return float(point.x), float(point.y)


def _xy(row) -> np.ndarray:
    """A corridor row (station, x, y, z) or a junction ring (x, y, z) as world x/z."""
    row = np.asarray(row, dtype=float)
    return row[:, [1, 3]] if row.shape[1] == 4 else row[:, [0, 2]]


def _line(coords) -> shapely.LineString:
    return shapely.set_precision(shapely.LineString(coords), SNAP)


def _ring(row) -> shapely.LinearRing:
    return shapely.set_precision(shapely.LinearRing(_xy(row)), SNAP)


class BlockFaces:
    """Derive and cache the closed ground-level block faces of a street surface."""

    def __init__(self, surface, *, halo: float = HALO, min_area: float = MIN_BLOCK,
                 max_area: float = MAX_BLOCK):
        self.surface = surface
        self.halo, self.min_area, self.max_area = halo, min_area, max_area
        self.computes = 0  # tile face computations, for the checks and the bench
        self._corridor = lru_cache(maxsize=CACHE)(self._corridor_lines)
        self._junction = lru_cache(maxsize=CACHE)(self._junction_lines)
        self._interned = WeakValueDictionary()
        self._region = lru_cache(maxsize=REGIONS)(self._region_faces)
        self._disk = None
        self._disk_checked = False

    def at(self, level: int, a: int, b: int) -> tuple[BlockFace, ...]:
        """Read the same immutable footprints for a level-1 region and its children."""
        if level > 1:
            return self._tile_faces(level, a, b)
        faces = self._region(a // 2, b // 2) if level == 0 else self._region(a, b)
        if level == 1:
            return faces
        x, z, side = self.surface.terrain.node_box(level, a, b)
        frame = shapely.box(x, z, x + side, z + side)
        return tuple(face for face in faces if face.polygon.intersects(frame))

    def _region_faces(self, a, b):
        if not self._disk_checked:
            self._disk = self._cache_path()
            self._disk_checked = True
        faces = self._cached_region(a, b) if self._disk is not None else self._tile_faces(1, a, b)
        return tuple(self._interned.setdefault(face.id, face) for face in faces)

    def _cache_path(self):
        # The installed graph can have been opened before its path was replaced.
        # Its open-file signature identifies the data actually used by this worker.
        from contravia.stream import sidewalk_profile

        terrain, graph = self.surface.terrain, self.surface.graph
        signature = getattr(graph, "_signature", None)
        if signature is None or not hasattr(terrain, "folder"):
            return None
        folder = terrain.folder
        parts = [CACHE_VERSION, sidewalk_profile.VERSION, terrain.origin, terrain.cell, signature]
        for name in ("island.ctr", "shore.src", "water.src", "causeways.src"):
            try:
                st = (folder / name).stat()
            except FileNotFoundError:
                parts.append(None)
            except OSError:
                return None
            else:
                parts.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        fingerprint = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        return folder / f"blocks-{fingerprint}.sqlite"

    def _cached_region(self, a, b):
        try:
            with closing(sqlite3.connect(self._disk, timeout=0)) as db:
                db.execute("PRAGMA max_page_count=16384")
                db.execute("CREATE TABLE IF NOT EXISTS faces (a INT, b INT, payload TEXT, PRIMARY KEY (a,b))")
                row = db.execute("SELECT payload FROM faces WHERE a=? AND b=?", (a, b)).fetchone()
                if row is not None:
                    return tuple(BlockFace(ident, shapely.from_wkb(wkb), tuple(sources))
                                 for ident, wkb, sources in json.loads(row[0]))
        except (sqlite3.Error, ValueError, shapely.errors.GEOSException):
            return self._tile_faces(1, a, b)
        faces = self._tile_faces(1, a, b)
        payload = json.dumps([(face.id, face.polygon.wkb_hex, face.sources) for face in faces])
        try:
            with closing(sqlite3.connect(self._disk, timeout=0)) as db, db:
                db.execute("PRAGMA max_page_count=16384")
                db.execute("INSERT OR IGNORE INTO faces VALUES (?,?,?)", (a, b, payload))
        except sqlite3.Error:
            pass  # The pack may be read-only or another session may be hydrating it.
        return faces

    def around(self, bounds) -> tuple[BlockFace, ...]:
        """The faces that overlap a world rectangle; uncached, for a probe or an overlay."""
        return self._faces(bounds)

    # ------------------------------------------------------------ boundary sources

    def _corridor_lines(self, ref: int):
        """The two graded sides of one ground edge, and the ribbon they enclose."""
        boundary = self.surface.ground_corridor_boundary(ref)
        if boundary is None:
            return None
        ident, (left, right) = boundary
        ident = abs(ident)
        left_xy, right_xy = _xy(left), _xy(right)
        if len(left_xy) < 2 or len(right_xy) < 2:
            return None
        left_line, right_line = _line(left_xy), _line(right_xy)
        # A tight bend can fold its two sides into a self-intersecting ribbon.
        ribbon = shapely.make_valid(shapely.Polygon(np.vstack((left_line.coords, right_line.coords))))
        ribbon = shapely.set_precision(ribbon, SNAP)
        return (f"e:{ident}:L", left_line, f"e:{ident}:R", right_line, ribbon)

    def _junction_lines(self, node):
        """The ground ring of one junction or compound, its holes and its plate."""
        boundary = self.surface.block_junction_boundary(node)
        if boundary is None:
            return None
        ident, rings, _ = boundary
        lines, plates = [], []
        for i, ringset in enumerate(rings):
            exterior, holes = _ring(ringset[0]), [_ring(hole) for hole in ringset[1:]]
            if not exterior.is_valid or exterior.is_empty:
                continue
            lines.append((f"j:{ident}:{i}:O", shapely.set_precision(shapely.LineString(exterior), SNAP)))
            for k, hole in enumerate(holes):
                if hole.is_valid and not hole.is_empty:
                    lines.append((f"j:{ident}:{i}:H{k}",
                                  shapely.set_precision(shapely.LineString(hole), SNAP)))
            plate = shapely.set_precision(shapely.Polygon(exterior, holes), SNAP)
            if plate.is_valid:
                plates.append(plate)
                # A face inside the plate's outer ring is at the junction, not between blocks:
                # keep the hole-free ring too, so a roundabout island is not a block.
                plates.append(shapely.set_precision(shapely.Polygon(exterior), SNAP))
        return tuple(lines), tuple(plates)

    # ------------------------------------------------------------ faces

    def _tile_faces(self, level: int, a: int, b: int) -> tuple[BlockFace, ...]:
        x, z, side = self.surface.terrain.node_box(level, a, b)
        return self._faces((x, z, x + side, z + side))

    def _faces(self, bounds) -> tuple[BlockFace, ...]:
        self.computes += 1
        x0, z0, x1, z1 = (float(v) for v in bounds)
        context = (x0 - self.halo, z0 - self.halo, x1 + self.halo, z1 + self.halo)
        refs = self.surface.graph.query(context, 0)

        registry, roads, plates = {}, [], []
        nodes = set()
        for ref in refs:
            item = self._corridor(ref)
            if item is None:
                continue
            key_left, left, key_right, right, ribbon = item
            registry[key_left], registry[key_right] = left, right
            roads.append(ribbon)
            edge = self.surface.graph.edge(ref)
            nodes.update((edge["a"], edge["b"]))
            # A dead end has no junction ring, so its flat tip would be open and a land face
            # could wrap over the last few square metres of the carriageway.
            if len(self.surface.graph.nodes[edge["a"]]["mouths"]) == 1:
                cap = _line([left.coords[0], right.coords[-1]])
                if cap.length > SNAP:
                    registry[f"e:{ref}:CAP0"] = cap
            if len(self.surface.graph.nodes[edge["b"]]["mouths"]) == 1:
                cap = _line([left.coords[-1], right.coords[0]])
                if cap.length > SNAP:
                    registry[f"e:{ref}:CAP1"] = cap
        for node in sorted(nodes):
            item = self._junction(node)
            if item is None:
                continue
            lines, rings = item
            registry.update(lines)
            plates.extend(rings)
            roads.extend(rings)
        if not registry:
            return ()

        lines = shapely.union_all(tuple(registry.values()))
        candidates = list(polygonize(lines))
        if not candidates:
            return ()
        road_tree = shapely.STRtree(plates + roads)
        line_tree = shapely.STRtree(list(registry.values()))
        frame = shapely.box(x0, z0, x1, z1)
        faces = []
        for polygon in candidates:
            area = float(polygon.area)
            if not self.min_area <= area <= self.max_area:
                continue
            if not polygon.intersects(frame):
                continue
            point = polygon.representative_point()
            if len(road_tree.query(point, predicate="intersects")):
                continue  # the corridor ribbon, median or junction plate, not land
            pieces = self._boundary_pieces(polygon, registry, line_tree)
            if len(pieces) < 2:
                continue
            corridors = {key.split(":")[1] for key, _ in pieces if key.startswith("e:")}
            if not corridors or self._is_island(corridors, area):
                continue
            if self._is_median(polygon, pieces):
                continue
            faces.append(BlockFace(self._identity(pieces), polygon,
                                   tuple(sorted({registry_key for registry_key, _ in pieces}))))
        # Stable order, so two requests that see the same faces agree line for line.
        return tuple(sorted(faces, key=lambda face: (face.id, face.area)))

    @staticmethod
    def _boundary_pieces(polygon, registry, tree):
        """Return (source key, boundary piece) pairs that follow the face's ring."""
        keys = list(registry)
        result = []
        for index in np.atleast_1d(tree.query(polygon.boundary, predicate="dwithin", distance=2 * SNAP)):
            part = registry[keys[index]].intersection(polygon.boundary)
            if part.is_empty:
                continue
            merged = shapely.line_merge(part)
            for piece in shapely.get_parts(merged):
                if piece.geom_type == "LineString" and piece.length > 0.01:
                    result.append((keys[index], piece))
        return result

    @staticmethod
    def _identity(pieces) -> int:
        """A stable identifier from the quantized source pieces around the face."""
        rows = []
        for key, piece in pieces:
            coords = shapely.get_coordinates(piece)
            a, b = coords[0], coords[-1]
            if (a[0], a[1]) > (b[0], b[1]):
                a, b = b, a
            rows.append(f"{key}@{a[0]:.2f},{a[1]:.2f},{b[0]:.2f},{b[1]:.2f}")
        payload = "\n".join(sorted(rows)).encode()
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")

    def _is_island(self, refs, area: float) -> bool:
        """A ring of roundabout carriageways, or a small triangle at a slip lane, is not a block."""
        profiles = [self.surface.graph.profile(int(ref))["osm"] for ref in refs]
        if all(profile.get("junction") in {"roundabout", "circular"} for profile in profiles):
            return True
        return area < TRAFFIC_ISLAND and any(profile["highway"].endswith("_link") for profile in profiles)

    def _is_median(self, polygon, pieces) -> bool:
        """A narrow face between the two carriageways of one named street is a median."""
        width = 2 * polygon.area / polygon.length if polygon.length else 0.0
        if width > MAX_MEDIAN:
            return False
        named = {}
        for key, piece in pieces:
            if not key.startswith("e:"):
                continue
            _, ref, _ = key.split(":")
            name = self.surface.graph.profile(int(ref))["osm"].get("name", "").split(" (", 1)[0].casefold()
            if name:
                named.setdefault(name, {}).setdefault(int(ref), []).append(piece)
        if not named:
            return False
        corridor_total = sum(piece.length for key, piece in pieces if key.startswith("e:"))
        if not corridor_total:
            return False
        point = polygon.representative_point()

        def tangent(group):
            piece = max(group, key=lambda geometry: geometry.length)
            station = piece.project(point)
            a = piece.interpolate(max(0.0, station - 0.5))
            b = piece.interpolate(min(piece.length, station + 0.5))
            direction = np.array([b.x - a.x, b.y - a.y])
            length = np.linalg.norm(direction)
            return direction / length if length else direction

        for edges in named.values():
            share = sum(piece.length for group in edges.values() for piece in group)
            if share < 0.5 * corridor_total:
                continue
            tangents = [tangent(group) for group in edges.values()]
            if any(float(np.dot(tangents[i], tangents[j])) < -0.5
                   for i in range(len(tangents)) for j in range(i + 1, len(tangents))):
                return True
        return False
