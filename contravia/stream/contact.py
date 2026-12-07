"""Publish prepared driving contact from a worker to the frame consumer."""

from dataclasses import dataclass
from math import atan2, ceil, cos, floor, sin
from threading import Event, Thread

import numpy as np

from contravia.stream.rules.structures import ROOF
from contravia.stream.streets import CLEARANCE, EPS, HEIGHT_TILE, _HeightTriangles


def keys(x, z, radius):
    """Include the preceding tile at a seam, as the street lookup does."""
    return ((a, b)
            for a in range(ceil((x - radius) / HEIGHT_TILE) - 1, floor((x + radius) / HEIGHT_TILE) + 1)
            for b in range(ceil((z - radius) / HEIGHT_TILE) - 1, floor((z + radius) / HEIGHT_TILE) + 1))


@dataclass(frozen=True)
class Snapshot:
    version: int
    generation: int
    native: object
    tile_count: int
    error: str | None = None

    def covers(self, x, z, radius):
        return self.native is not None and self.native.covers(x, z, radius)


class ResidentContact:
    """Hold one native snapshot through the existing Python vehicle and camera step."""

    def __init__(self, snapshot):
        self.snapshot = snapshot

    def height(self, x, z, near=None):
        native = self.snapshot.native
        if not any(getattr(value, "ndim", 0) or isinstance(value, (tuple, list))
                   for value in (x, z, near)):
            return native.height(x, z, near)
        # Adapt the existing solver's array-shaped arguments. Geometry queries
        # run detached in Rust, without the array objects.
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        hints = (None for _ in range(x.size)) if near is None else np.broadcast_to(near, x.shape).flat
        return np.asarray(native.heights(list(zip(x.flat, z.flat, hints)))).reshape(x.shape)

    def roof(self, x, z, above):
        return self.snapshot.native.roof(x, z, above)


def triangle_rows(triangles):
    if triangles is None:
        return []
    return np.column_stack((triangles.origin, triangles.edge_u, triangles.edge_v,
                            triangles.area, triangles.base, triangles.rise_u,
                            triangles.rise_v)).tolist()


class ContactWorker:
    """Keep only the latest corridor request and publish complete tiles incrementally."""

    def __init__(self, terrain, streets, *, feedback=None, radius=12.0):
        self.terrain = terrain
        self.streets = streets
        from manifoldx._core_native import _ContactFeed, _ContactSnapshot, _ContactTile

        self.feed = _ContactFeed()
        self._native_snapshot = _ContactSnapshot
        self._native_tile = _ContactTile
        self._buildings = False
        self._grid = ((terrain.ox, terrain.oz), terrain.step, (terrain.rows, terrain.cols))
        self.snapshot = Snapshot(0, 0, None, 0)
        self._request = None
        self._placement = None
        self._ordered_request = None
        self._feedback = feedback
        self._feedback_tick = None
        self._feedback_destination = None
        self._feedback_generation = 0
        self._feedback_radius = radius
        self._stop = Event()
        self._thread = Thread(target=self._run, name="driving-contact", daemon=True)
        self._thread.start()

    def buildings(self, enabled):
        """Version the job inputs when the collision layer changes."""
        self._buildings = enabled

    def focus(self, generation, x, z, yaw, speed, radius):
        """Replace the demand without computing or waiting on the corridor."""
        if self._feedback is not None and self._feedback_tick is None:
            self._feedback_generation = generation
        self._request = generation, x, z, yaw, speed, radius

    def prepare_placement(self, generation, x, z, yaw, radius):
        self._placement = generation, x, z, yaw, 0.0, radius

    def follow_vehicle(self):
        if self._placement is not None:
            self._feedback_generation = self._placement[0]
            self._request = None
            self._placement = None

    def _corridor(self):
        request = self._placement or self._request
        if request is None:
            return None
        if request != self._ordered_request:
            self._ordered = self._order(*request)
            self._ordered_request = request
        return self._ordered

    @staticmethod
    def _order(generation, x, z, yaw, speed, radius):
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
        return generation, ordered

    def _build(self, a, b, buildings=False):
        terrain = self.terrain
        x, z = a * HEIGHT_TILE, b * HEIGHT_TILE
        u = np.clip((np.array([x, x + HEIGHT_TILE]) - terrain.ox) / terrain.step, 0, terrain.cols - 1)
        v = np.clip((np.array([z, z + HEIGHT_TILE]) - terrain.oz) / terrain.step, 0, terrain.rows - 1)
        r0, c0 = floor(v[0]), floor(u[0])
        r1, c1 = min(terrain.rows, floor(v[1]) + 2), min(terrain.cols, floor(u[1]) + 2)
        ground = terrain.store.window(0, r0, c0, r1, c1).astype(np.float32) / 10.0
        roads = None
        roofs = []
        if self.streets is not None:
            roads = self.streets._build_height_tile(a, b)
            structures = self.streets.structures
            roofs = [structures.parts(ref)[2] for ref in structures._near_tunnels(a, b)]
        roof = _HeightTriangles(np.concatenate(roofs) if roofs else np.empty((0, 3, 3)))
        inputs = ((r0, c0), ground.shape, ground.ravel().tolist(), triangle_rows(roads), triangle_rows(roof))
        if not buildings:
            return self._native_tile(*inputs)
        from contravia.stream.building_mesh import tile_obstacles

        bounds = (x, z, x + HEIGHT_TILE, z + HEIGHT_TILE)
        return self._native_tile(*inputs, tile_obstacles(terrain.folder, terrain, bounds))

    def _make_snapshot(self, tiles):
        return self._native_snapshot(self._grid, (HEIGHT_TILE, EPS, CLEARANCE, ROOF), tiles)

    def _publish(self, generation, tiles, error=None):
        version = self.snapshot.version + 1
        native = self._make_snapshot(tiles)
        self.feed.publish(version, native)
        self.snapshot = Snapshot(version, generation, native, len(tiles), error)

    def _follow_desktop(self):
        """Read the most recent native observation on the producer thread."""
        if self._feedback is None or self._placement is not None:
            return
        sample = self._feedback.latest(self._feedback_tick)
        if sample is None:
            return
        self._feedback_tick, _, _, _, vehicle, relocation = sample
        if relocation is not None:
            serial, (x, z) = relocation
            if serial != self._feedback_destination:
                self._feedback_destination = serial
                self._feedback_generation += 1
            self.focus(self._feedback_generation, x, z, 0.0, 0.0, self._feedback_radius)
        elif vehicle is not None:
            (x, _, z), (qx, qy, qz, qw), (vx, _, vz), _, _, _ = vehicle
            forward_x = 1.0 - 2.0 * (qy * qy + qz * qz)
            forward_z = 2.0 * (qx * qz - qw * qy)
            yaw = atan2(forward_z, forward_x)
            self.focus(self._feedback_generation, x, z, yaw, vx * forward_x + vz * forward_z,
                       self._feedback_radius)

    def _run(self):
        tiles = {}
        active = None
        failed = None
        active_buildings = False
        while not self._stop.is_set():
            self._follow_desktop()
            request = self._corridor()
            if request is None:
                self._stop.wait(0.002)
                continue
            generation, ordered = request
            buildings = self._buildings
            if request != active or buildings != active_buildings:
                if buildings != active_buildings or (active is not None and generation != active[0]):
                    tiles.clear()
                    failed = None
                # Retain one tile beyond the requested corridor to avoid churn at its edges.
                keep = {(a + u, b + v) for a, b in ordered for u in (-1, 0, 1) for v in (-1, 0, 1)}
                tiles = {key: tile for key, tile in tiles.items() if key in keep}
                self._publish(generation, tiles, failed)
                active = request
                active_buildings = buildings
            missing = next((key for key in ordered if key not in tiles), None)
            if missing is None or failed is not None:
                self._stop.wait(0.002)
                continue
            try:
                tile = self._build(*missing, True) if buildings else self._build(*missing)
            except Exception as exc:
                failed = str(exc)
                self._publish(generation, tiles, failed)
                continue
            current = self._corridor()
            if (current is not None and current[0] == generation
                    and buildings == self._buildings and missing in current[1] and not self._stop.is_set()):
                tiles[missing] = tile
                self._publish(generation, tiles)

    def cancel(self):
        """Stop producing for the previous destination."""
        self._request = None

    def close(self):
        """Join only on shutdown, before the underlying world files close."""
        self._stop.set()
        self._thread.join()
