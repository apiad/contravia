"""Read the optional indexed layer of mapped building footprints."""

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import shapely

FILENAME = "buildings.sqlite"
VERSION = 1
FACADE_VERSION = 1


@dataclass(frozen=True)
class Building:
    """One building in a local east/north frame anchored at game-world x/z."""

    id: str
    origin: tuple[float, float]
    polygons: tuple
    ground_m: float
    base_m: float
    height_m: float
    provenance: dict
    style: str
    landmark: str | None
    facade: dict | None = None
    facade_roof: float | None = None
    facade_top: float | None = None


class BuildingStore:
    """Open one reader per worker, with empty results when the layer is absent."""

    def __init__(self, path):
        path = Path(path).resolve()
        self._db = None
        try:
            path.stat()
        except FileNotFoundError:
            return
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        try:
            if db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
                raise ValueError(f"unsupported building layer: {path}")
            grid = db.execute("SELECT x, z, cell FROM grid").fetchall()
            if len(grid) != 1 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in grid[0]):
                raise ValueError(f"invalid building grid: {path}")
            if grid[0][2] <= 0:
                raise ValueError(f"invalid building cell size: {path}")
            db.execute("SELECT b.id FROM bounds JOIN buildings b ON b.rowid = bounds.rowid LIMIT 0")
        except Exception:
            db.close()
            raise
        self._facades = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'facade_plans'"
        ).fetchone() is not None
        self._grid, = grid
        self._db = db

    @classmethod
    def discover(cls, folder):
        """Open buildings.sqlite beside island.ctr."""
        return cls(Path(folder) / FILENAME)

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def at(self, level, a, b):
        """Read a streaming quadtree cell by its (level, a, b) key."""
        if self._db is None:
            return ()
        x, z, cell = self._grid
        side = cell * (1 << level)
        x, z = x + a * side, z + b * side
        return self.around((x, z, x + side, z + side))

    def geographic(self, bounds):
        """Read a WGS84 (west, south, east, north) rectangle."""
        from contravia.geo import to_local

        frame = shapely.segmentize(shapely.box(*bounds), 0.001)
        frame = shapely.transform(frame, lambda points: to_local(points[:, 1], points[:, 0]))
        return self._query(frame)

    def around(self, bounds):
        """Read whole footprints intersecting a game-world x/z rectangle."""
        return self._query(shapely.box(*bounds))

    def _query(self, frame):
        if self._db is None:
            return ()
        x0, z0, x1, z1 = frame.bounds
        fields, join = "NULL, NULL, NULL", ""
        if self._facades:
            fields = "f.plan, f.roof, f.top"
            join = f"LEFT JOIN facade_plans f ON f.id = b.id AND f.version = {FACADE_VERSION}"
        rows = self._db.execute(f"""
            SELECT b.id, x, z, ground, base, height, shape, provenance, style, landmark, {fields}
            FROM bounds i JOIN buildings b ON b.rowid = i.rowid {join}
            WHERE i.x0 <= ? AND i.x1 >= ? AND i.z0 <= ? AND i.z1 >= ?
            ORDER BY b.id
        """, (x1, x0, z1, z0))
        result = []
        for ident, x, z, ground, base, height, wkb, provenance, style, landmark, plan, roof, top in rows:
            shape = shapely.from_wkb(wkb)
            if shape.intersects(frame):
                polygons = tuple(
                    tuple(tuple((px - x, z - pz) for px, pz in ring.coords)
                          for ring in (poly.exterior, *poly.interiors))
                    for poly in shape.geoms
                )
                result.append(Building(ident, (x, z), polygons, ground, base, height,
                                       json.loads(provenance), style, landmark,
                                       json.loads(plan) if plan is not None else None, roof, top))
        return tuple(result)
