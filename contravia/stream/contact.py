"""Publish prepared driving contact from a worker to the frame consumer."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, cos, floor, sin
from threading import Event, Thread
from types import MappingProxyType

import numpy as np

from contravia.stream.rules.structures import ROOF
from contravia.stream.streets import HEIGHT_TILE, StreetContact, _HeightTriangles


def keys(x, z, radius):
    """Include the preceding tile at a seam, as the street lookup does."""
    return ((a, b)
            for a in range(ceil((x - radius) / HEIGHT_TILE) - 1, floor((x + radius) / HEIGHT_TILE) + 1)
            for b in range(ceil((z - radius) / HEIGHT_TILE) - 1, floor((z + radius) / HEIGHT_TILE) + 1))


@dataclass(frozen=True)
class Tile:
    ground: tuple
    roads: _HeightTriangles | None
    roofs: _HeightTriangles


@dataclass(frozen=True)
class Snapshot:
    version: int
    generation: int
    tiles: MappingProxyType
    error: str | None = None

    def covers(self, x, z, radius):
        return all(key in self.tiles for key in keys(x, z, radius))


class ResidentGround:
    def __init__(self, source, snapshot):
        self.source = source
        self.snapshot = snapshot

    def height(self, x, z, near=None):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        out = np.full(x.shape, np.nan)
        groups = defaultdict(list)
        for i, (px, pz) in enumerate(zip(x.flat, z.flat)):
            if np.isfinite(px) and np.isfinite(pz):
                groups[floor(px / HEIGHT_TILE), floor(pz / HEIGHT_TILE)].append(i)
        for key, indices in groups.items():
            window = self.snapshot.tiles[key].ground
            out.flat[indices] = self.source._sample(0, x.flat[indices], z.flat[indices], resident=window)
        return out


class ResidentContact(StreetContact):
    """Read one version for all wheels and camera queries in a frame."""

    def __init__(self, terrain, snapshot, streets):
        self.terrain = ResidentGround(terrain, snapshot)
        self.snapshot = snapshot
        self.streets = streets

    def _height_tile(self, a, b):
        return self.snapshot.tiles[a, b].roads

    def height(self, x, z, near=None):
        if not self.streets:
            return self.terrain.height(x, z, near)
        return super().height(x, z, near)

    def roof(self, x, z, above):
        roof = self.snapshot.tiles[int(x // HEIGHT_TILE), int(z // HEIGHT_TILE)].roofs
        heights = roof.hits((x, z))
        heights = heights[(heights - above > 0) & (heights - above <= ROOF)]
        return heights.min() if len(heights) else None


class ContactWorker:
    """Keep only the latest corridor request and publish complete tiles incrementally."""

    def __init__(self, terrain, streets):
        self.terrain = terrain
        self.streets = streets
        self.snapshot = Snapshot(0, 0, MappingProxyType({}))
        self._request = None
        self._stop = Event()
        self._thread = Thread(target=self._run, name="driving-contact", daemon=True)
        self._thread.start()

    def focus(self, generation, x, z, yaw, speed, radius):
        """Order required tiles first, then lead the car in its direction of travel."""
        ahead = max(-80.0, min(80.0, speed * 2.0))
        dx, dz = cos(yaw) * ahead, sin(yaw) * ahead

        def distance(key, px, pz):
            a, b = key
            return (max(a * HEIGHT_TILE - px, px - (a + 1) * HEIGHT_TILE, 0) ** 2
                    + max(b * HEIGHT_TILE - pz, pz - (b + 1) * HEIGHT_TILE, 0) ** 2)

        required = set(keys(x, z, radius))
        corridor = required.union(*(keys(x + dx * t, z + dz * t, radius + 8.0)
                                    for t in (0.0, 0.25, 0.5, 0.75, 1.0)))
        ordered = tuple(sorted(corridor, key=lambda key: (
            key not in required, distance(key, x, z), distance(key, x + dx, z + dz), key,
        )))
        self._request = generation, ordered

    def _build(self, a, b):
        terrain = self.terrain
        x, z = a * HEIGHT_TILE, b * HEIGHT_TILE
        u = np.clip((np.array([x, x + HEIGHT_TILE]) - terrain.ox) / terrain.step, 0, terrain.cols - 1)
        v = np.clip((np.array([z, z + HEIGHT_TILE]) - terrain.oz) / terrain.step, 0, terrain.rows - 1)
        r0, c0 = floor(v[0]), floor(u[0])
        r1, c1 = min(terrain.rows, floor(v[1]) + 2), min(terrain.cols, floor(u[1]) + 2)
        ground = terrain.store.window(0, r0, c0, r1, c1).astype(np.float32) / 10.0
        ground.flags.writeable = False
        roads = None
        roofs = []
        if self.streets is not None:
            roads = self.streets._build_height_tile(a, b)
            structures = self.streets.structures
            roofs = [structures.parts(ref)[2] for ref in structures._near_tunnels(a, b)]
        roof = _HeightTriangles(np.concatenate(roofs) if roofs else np.empty((0, 3, 3)))
        for triangles in (roads, roof):
            if triangles is not None:
                for array in vars(triangles).values():
                    array.flags.writeable = False
        return Tile((r0, c0, ground), roads, roof)

    def _publish(self, generation, tiles, error=None):
        self.snapshot = Snapshot(self.snapshot.version + 1, generation, MappingProxyType(tiles.copy()), error)

    def _run(self):
        tiles = {}
        active = None
        failed = None
        while not self._stop.is_set():
            request = self._request
            if request is None:
                self._stop.wait(0.002)
                continue
            generation, ordered = request
            if request != active:
                if active is not None and generation != active[0]:
                    tiles.clear()
                    failed = None
                # Retain one tile beyond the requested corridor to avoid churn at its edges.
                keep = {(a + u, b + v) for a, b in ordered for u in (-1, 0, 1) for v in (-1, 0, 1)}
                tiles = {key: tile for key, tile in tiles.items() if key in keep}
                self._publish(generation, tiles, failed)
                active = request
            missing = next((key for key in ordered if key not in tiles), None)
            if missing is None or failed is not None:
                self._stop.wait(0.002)
                continue
            try:
                tile = self._build(*missing)
            except Exception as exc:
                failed = str(exc)
                self._publish(generation, tiles, failed)
                continue
            current = self._request
            if (current is not None and current[0] == generation
                    and missing in current[1] and not self._stop.is_set()):
                tiles[missing] = tile
                self._publish(generation, tiles)

    def cancel(self):
        """Stop producing for the previous destination."""
        self._request = None

    def close(self):
        """Join only on shutdown, before the underlying world files close."""
        self._stop.set()
        self._thread.join()
