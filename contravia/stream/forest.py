"""Grow vegetation from the stream's cover and own its instances with the drawn terrain nodes."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from math import hypot
from threading import Event, Thread
from time import perf_counter

import numpy as np

from contravia.forest import Stand, levels, linear
from contravia.grass import patch
from contravia.rules import foliage, shore, trees
from contravia.rules.ground import SEA
from contravia.rules.species import SPECIES, TRUNK_R
from contravia.rules.treegrammar import PARTS, meshes
from contravia.stream import canopy
from contravia.stream.shore import surface

REACH = 520.0  # metres to the nearest point of a node
SIDE = 400.0  # larger nodes show the distant ground cover alone
MOVE = 5.0  # metres the camera moves before revisiting a node's LOD
FADE_SECONDS = 0.25
BATCH = 16  # instance group changes per frame
NATURE_LAYER = 1  # the main scene uses the default layer 0
CHUNK = 512  # rows in a single spawn or destruction
INSTANCES = 2048  # rows published or destroyed per frame for each operation
PUBLISH_SECONDS = 0.002  # stop taking new work after this much submission time
JOBS = 4  # work admitted at once, including work that has already started for an old cut
MEADOW = 0.065  # fraction of woodland density in grassland
GRASS_STEP = 4.0
GRASS_REACH = 85.0
GRASS_HOLD = 5.0
MANGLE = "mangle"
TRUNK_RADII = np.array([TRUNK_R[species] for species in SPECIES])


@dataclass
class Batch:
    """One group of instances sharing a mesh and material."""

    ids: np.ndarray
    geometry: dict
    pos: np.ndarray
    rot: np.ndarray | None = None
    scale: np.ndarray | None = None
    tint: np.ndarray | None = None
    tile: tuple | None = None
    native_rows: tuple | None = None


@dataclass
class Plot:
    """The vegetation data, selected batches and live handles of one terrain node."""

    plants: tuple[Stand | None, np.ndarray] | None = None
    future: Future | None = None
    eye: np.ndarray | None = None
    lod: np.ndarray | None = None
    near: np.ndarray | None = None
    grass: np.ndarray | None = None
    batches: dict = field(default_factory=dict)
    live: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    staged: dict = field(default_factory=dict)
    transition: tuple | None = None
    wanted: bool = True


def _groups(stand, idx, variant, lod):
    """Group the selected trees by the four attributes that pick their mesh."""
    keys = np.stack((stand.t.species[idx], variant, lod), axis=1)
    for crown in np.unique(stand.crown[idx]):
        mask = stand.crown[idx] == crown
        for species, var, level in np.unique(keys[mask], axis=0):
            yield (SPECIES[species], int(var), crown, int(level)), idx[mask & (keys == (species, var, level)).all(axis=1)]


@lru_cache(maxsize=1)
def _grass_geometry():
    return patch(20, height=(0.17, 0.43), width=0.045, seed=41)


def _prepare(plants, eye, old_lod, old_near, old_grass):
    """Pick LODs and prepare shared meshes on a worker, without touching live entities."""
    stand, grass = plants
    batches = {}
    lod = near = None
    if stand is not None:
        d = np.linalg.norm(stand.pos + (0.0, 5.0, 0.0) - eye, axis=1)
        lod = levels(d, old_lod)
        near = foliage.near(d, old_near) & (lod == 0)
        idx = np.arange(len(stand.t))
        for (species, var, crown, level), group in _groups(stand, idx, np.where(lod == 0, stand.variant, 0), lod):
            if level == 2:
                # A distant tree spans few pixels. Submit trunk and crown together.
                tone = stand.t.tone[group]
                leaf = canopy.palette(stand.tint[group, 1], tone)
                accent = canopy.palette(stand.tint[group, 2], tone)
                colors = np.column_stack((leaf, accent))
                for pair in np.unique(colors, axis=0):
                    rows = group[(colors == pair).all(axis=1)]
                    hues = (tuple(pair[:3]), tuple(pair[3:]))
                    geo = canopy.distant(species, crown, *hues)
                    tint = stand.tint[rows, 1] / np.maximum(linear(pair[:3] / 255.), 1e-6)
                    batches["tree", species, var, crown, hues, level, "wood"] = Batch(
                        rows, geo, stand.pos[rows], stand.rot[rows], stand.scale[rows], tint)
                continue
            trunks = (canopy.wood(species, crown, var) if level == 0 else
                      {"wood": meshes(species, level, crown, var)["wood"]})
            geometry = {**trunks, **canopy.crowns(species, level, crown, var)}
            palm = species in ("palma", "coco")
            for part, geo in geometry.items():
                p = PARTS.index(part) if part != "cap" else 0
                tile = None
                if p:
                    colors = canopy.palette(stand.tint[group, p], stand.t.tone[group])
                    styles = np.column_stack((colors, near[group]))
                    for style in np.unique(styles, axis=0):
                        rows = group[(styles == style).all(axis=1)]
                        moving = bool(style[3])
                        kind = "leaf" if moving else "tree"
                        tile = ("frond" if palm else "spray", tuple(style[:3]), moving)
                        batches[kind, species, var, crown, tile, level, part] = Batch(
                            rows, geo, stand.pos[rows], stand.rot[rows], stand.scale[rows], tile=tile)
                else:
                    if level == 0 and part == "wood":
                        tile = ("palm" if palm else "bark", (), False)
                    batches["tree", species, var, crown, tile, level, part] = Batch(
                        group, geo, stand.pos[group], stand.rot[group], stand.scale[group], stand.tint[group, p], tile)
    d = np.linalg.norm(grass - eye, axis=1)
    reach = GRASS_REACH if old_grass is None else np.where(old_grass, GRASS_REACH + GRASS_HOLD, GRASS_REACH - GRASS_HOLD)
    active = d < reach
    idx = np.flatnonzero(active)
    if len(idx):
        batches["grass",] = Batch(idx, _grass_geometry(), grass[idx])
    return batches, lod, near, active


def _chunked_plan(plants, eye, old_lod, old_near, old_grass, *, native=False):
    batches, lod, near, active = _prepare(plants, eye, old_lod, old_near, old_grass)
    chunks = {}
    for key, batch in batches.items():
        for start in range(0, len(batch.ids), CHUNK):
            end = start + CHUNK
            chunk = chunks[key, start // CHUNK] = Batch(
                batch.ids[start:end], batch.geometry, batch.pos[start:end],
                *[None if values is None else values[start:end]
                  for values in (batch.rot, batch.scale, batch.tint)],
                batch.tile,
            )
            if native:
                from manifoldx.components import Tint, Transform

                anchor = np.asarray(chunk.pos[0], dtype=np.float64)
                transforms = Transform(pos=chunk.pos - anchor, rot=chunk.rot, scale=chunk.scale)
                tint = None if chunk.tint is None else Tint(rgb=chunk.tint).get_data(len(chunk.ids))
                chunk.native_rows = (anchor.tolist(), transforms.get_data(len(chunk.ids)).ravel().tolist(),
                                     None if tint is None else tint.ravel().tolist())
    return chunks, lod, near, active


class Forest:
    """Own the trees, mangroves and grass of the terrain nodes that are close and drawn."""

    def __init__(self, engine, terrain, day=None, workers: int = 2, *, scatter_clear=None):
        from manifoldx.resources import StandardMaterial

        self.engine, self.terrain = engine, terrain
        self.day = day or trees.today()
        self.scatter_clear = scatter_clear
        native = getattr(engine, "_graphics", None)
        self._native = native if hasattr(native, "stream_transition") else None
        if self._native is not None:
            from manifoldx.components import Fade

            engine._register_component(Fade)
        base = dict(roughness=0.9, vertex_colors=True, faded=self._native is not None)
        self.material = StandardMaterial("#ffffff", tinted=True, **base)
        self.grass_material = StandardMaterial("#ffffff", sway=0.08, sway_reach=0.8, **base)
        self.plots: dict[tuple[int, int, int], Plot] = {}
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="stream-nature")
        self._jobs: set[Future] = set()
        self._retirements = deque()
        self._hiding = set()
        self._last_published = None
        self._restore_layers = None
        self._meshes = {}
        self._tile_materials = {}

    def rows(self, level: int, a: int, b: int, field=None):
        """Grow one node's woodland, sparse grassland trees and shore mangroves."""
        x0, z0, side = self.terrain.node_box(level, a, b)
        store, step = self.terrain.store, self.terrain.step
        r0, c0 = max(0, int(np.floor((z0 - store.oz) / step))), max(0, int(np.floor((x0 - store.ox) / step)))
        r1 = min(store.rows, int(np.ceil((z0 + side - store.oz) / step)) + 1)
        c1 = min(store.cols, int(np.ceil((x0 + side - store.ox) / step)) + 1)
        spots = np.empty((0, 2))
        if r0 < r1 and c0 < c1:
            cls = store.classes(0, r0, c0, r1, c1)
            rr, cc = np.nonzero(np.isin(cls, (10, 30)))
            x, z = store.ox + (cc + c0) * step, store.oz + (rr + r0) * step
            corner = np.stack((x, z), axis=1)
            corners = corner[:, None, :] + (step / 2) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            tris = np.concatenate((corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]), axis=1)
            seeds = np.repeat((rr + r0) * store.cols + (cc + c0), 2)
            spots = trees.in_green(tris, seeds)
            low = np.array([x0, z0])
            spots = spots[((spots >= low) & (spots < low + side)).all(axis=1)]
        stand = None
        if len(spots):
            x, z = spots.T
            codes = self.terrain.codes(x, z)
            keep = (codes == 10) | ((codes == 30) & (trees.unit(trees.point_seeds(spots), 46) < MEADOW))
            spots = spots[keep]
            if len(spots):
                y = self._land_height((level, a, b), spots, field)
                keep = y > SEA + 0.2
                if keep.any():
                    stand = trees.grow(spots[keep], self.terrain, trees.OUT)
                    stand.y[:] = y[keep]
        if field is not None and np.any(field.w[..., shore.MANGROVE] > 0.5):
            xz, y = shore.mangroves(field)
            mangles = trees.of_species(xz, y, MANGLE)
            stand = mangles if stand is None else trees.join(stand, mangles)
        return stand if stand is not None and len(stand) else None

    def _land_height(self, node, points, field):
        x, z = points.T
        y = self.terrain.node_height(node, x, z)
        if field is not None:
            d = field.sample(field.d, x, z)
            y = np.where(np.abs(d) < shore.REACH, field.height(x, z), y)
            y = np.where(d < 1.5, -np.inf, y)
        if self.terrain.water is not None:
            wet, _ = self.terrain.water.raster(x, z)
            y = np.where(wet, -np.inf, y)
        return y

    def _grass(self, node, field):
        """Stage seed-stable grass patches on this node; the frame only draws those within reach."""
        x0, z0, side = self.terrain.node_box(*node)
        t = np.arange(GRASS_STEP / 2, side, GRASS_STEP)
        x, z = np.meshgrid(x0 + t, z0 + t)
        xz = np.c_[x.ravel(), z.ravel()]
        seeds = trees.point_seeds(xz)
        xz += (np.c_[trees.unit(seeds, 42), trees.unit(seeds, 43)] - 0.5) * GRASS_STEP * 0.6
        codes = self.terrain.codes(*xz.T)
        density = np.where(codes == 30, 0.8, np.where(codes == 10, 0.3, 0.0))
        points = xz[trees.unit(seeds, 44) < density]
        if not len(points):
            return np.empty((0, 3))
        y = self._land_height(node, points, field)
        keep = y > SEA + 0.2
        return np.c_[points[keep, 0], y[keep] - 0.04, points[keep, 1]]

    def _grow(self, node, eye):
        field = surface(self.terrain, *self.terrain.node_box(*node))
        f = field[0] if field is not None else None
        rows = self.rows(*node, field=f)
        grass = self._grass(node, f)
        if self.scatter_clear is not None:
            rows, grass = self._clear_streets(rows, grass)
        plants = Stand(rows, self.day) if rows is not None else None, grass
        return plants, _chunked_plan(plants, eye, None, None, None, native=self._native is not None)

    def _clear_streets(self, rows, grass):
        """Filter seed-stable placements before creating or refreshing any LOD batches."""
        vertices = _grass_geometry()["positions"]
        # The blades sway a little beyond their static footprint.
        grass_radius = np.linalg.norm(vertices[:, [0, 2]], axis=1).max() + 0.08
        grass_height = vertices[:, 1].max()
        xz, y = grass[:, [0, 2]], grass[:, 1]
        radius = np.full(len(grass), grass_radius)
        height = np.full(len(grass), grass_height)
        if rows is not None:
            xz = np.concatenate((xz, rows.xz))
            y = np.concatenate((y, rows.y))
            trunk_radius = TRUNK_RADII[rows.species] * rows.scale * np.sqrt(2) + trees.TRUNK_CLEAR
            radius = np.concatenate((radius, trunk_radius))
            # Check the road-level part of the trunk so a deck can pass over the woodland.
            height = np.concatenate((height, np.full(len(rows), 1.5)))
        keep = self.scatter_clear(xz, y, radius, height)
        if rows is not None:
            retained = keep[len(grass):]
            rows = trees.Trees(rows.xz[retained], rows.y[retained], rows.species[retained],
                               rows.scale[retained], rows.yaw[retained], rows.shift[retained],
                               rows.tone[retained]) if retained.any() else None
        return rows, grass[keep[:len(grass)]]

    def _refresh(self, plants, eye, lod, near, grass):
        return plants, _chunked_plan(plants, eye, lod, near, grass, native=self._native is not None)

    def update(self, drawn, eye) -> None:
        """Retire obsolete work and publish prepared rows within the frame budget."""
        eye = np.asarray(eye, float)
        ex, _, ez = (float(value) for value in eye)
        wanted = {}
        for node in drawn:
            x0, z0, side = self.terrain.node_box(*node)
            if side <= SIDE:
                distance = hypot(max(x0 - ex, ex - x0 - side, 0),
                                 max(z0 - ez, ez - z0 - side, 0))
                if distance <= REACH:
                    wanted[node] = distance
        if self._native is None:
            self._retire(self.plots.keys() - wanted.keys())
        else:
            for node, plot in self.plots.items():
                plot.wanted = node in wanted
                if not plot.wanted and plot.future is not None and plot.future.cancel():
                    plot.future = None
                    plot.eye = None
        self._jobs = {job for job in self._jobs if not job.done()}
        order = sorted(wanted, key=lambda node: (wanted[node], node))
        for node in order:
            plot = self.plots.get(node)
            if plot is None:
                plot = self.plots[node] = Plot()
            if plot.future is not None and plot.future.done():
                plot.plants, plan = plot.future.result()
                plot.batches, plot.lod, plot.near, plot.grass = plan
                plot.future = None
            if plot.future is not None or len(self._jobs) >= JOBS:
                continue
            if plot.eye is not None and np.linalg.norm(plot.eye - eye) < MOVE:
                continue
            plot.eye = eye.copy()
            if plot.plants is None:
                plot.future = self._pool.submit(self._grow, node, plot.eye)
            else:
                plot.future = self._pool.submit(self._refresh, plot.plants, plot.eye, plot.lod, plot.near, plot.grass)
            self._jobs.add(plot.future)
        if self._native is None:
            self._step(order)
        else:
            self._step_native([*order, *(self.plots.keys() - wanted.keys())])

    def _step(self, order):
        from manifoldx.components import Layer, Material, Mesh, Tint, Transform

        started = perf_counter()
        changed = published = retired = 0

        def can_change():
            return changed < BATCH and (not changed or perf_counter() - started < PUBLISH_SECONDS)

        while self._retirements and can_change():
            indices = self._retirements[0]
            if retired + len(indices) > INSTANCES:
                return
            self._retirements.popleft()
            self.engine.destroy(indices)
            retired += len(indices)
            changed += 1
        if self._retirements:
            return
        if self._restore_layers is not None:
            self.engine.camera.layers, = self._restore_layers
            self._restore_layers = None
        if self._last_published in order:
            start = order.index(self._last_published) + 1
            order = order[start:] + order[:start]
        for node in order:
            plot = self.plots[node]
            for key, (_, handle) in tuple(plot.live.items()):
                if key in plot.batches:
                    continue
                if not can_change() or retired + len(handle.indices) > INSTANCES:
                    return
                self.engine.destroy(handle.indices)
                del plot.live[key]
                retired += len(handle.indices)
                changed += 1
            for key, batch in plot.batches.items():
                old = plot.live.get(key)
                if old is not None and np.array_equal(old[0], batch.ids):
                    continue
                old_rows = 0 if old is None else len(old[0])
                if (not can_change() or published + len(batch.ids) > INSTANCES
                        or retired + old_rows > INSTANCES):
                    return
                mesh = self._meshes.get(id(batch.geometry))
                if mesh is None:
                    mesh = self._meshes[id(batch.geometry)] = Mesh(batch.geometry)
                material = self._material(key, batch)
                components = [mesh, Material(material), Layer(layer=NATURE_LAYER),
                              Transform(pos=batch.pos, rot=batch.rot, scale=batch.scale)]
                if batch.tint is not None:
                    components.append(Tint(rgb=batch.tint))
                handle = self.engine.spawn(*components, n=len(batch.pos))
                if old is not None:
                    self.engine.destroy(old[1].indices)
                plot.live[key] = (batch.ids, handle)
                published += len(batch.ids)
                retired += old_rows
                changed += 1
                self._last_published = node

    def _material(self, key, batch):
        if batch.tile is None:
            return self.grass_material if key[0][0] == "grass" else self.material
        if batch.tile not in self._tile_materials:
            self._tile_materials[batch.tile] = canopy.material(self.engine, *batch.tile, faded=self._native is not None)
        return self._tile_materials[batch.tile]

    @staticmethod
    def _matches(batch, ids):
        return batch is not None and np.array_equal(ids, batch.ids)

    def _collect_native(self, plot, *, retiring=False):
        desired = plot.batches if plot.wanted and not retiring else {}
        for key, (ids, identity, version) in tuple(plot.pending.items()):
            obsolete = not self._matches(desired.get(key), ids)
            if obsolete and self._native.stream_cancel(identity, version):
                del plot.pending[key]
            elif self._native.stream_result(version):
                plot.staged[key] = (ids, (identity, version))
                del plot.pending[key]
        for key, (ids, handle) in tuple(plot.staged.items()):
            if not self._matches(desired.get(key), ids):
                self._retirements.append(handle)
                del plot.staged[key]
        if plot.transition is not None:
            receipt, outgoing = plot.transition
            if retiring:
                self._native.stream_discard_results([receipt])
            if retiring or self._native.stream_result(receipt):
                self._retirements.extend(outgoing)
                plot.transition = None

    def _step_native(self, order):
        started = perf_counter()
        submitted = 0

        def can_submit():
            return submitted < BATCH and (not submitted or perf_counter() - started < PUBLISH_SECONDS)

        for version in tuple(self._hiding):
            if self._native.stream_result(version):
                self._hiding.remove(version)
        for node in order:
            self._collect_native(self.plots[node])

        while self._retirements and can_submit():
            identity, version = self._retirements[0]
            if not self._native.stream_remove(identity, version):
                return
            self._retirements.popleft()
            self._hiding.add(version)
            submitted += 1
        if self._retirements:
            return
        if self._restore_layers is not None:
            if self._hiding:
                return
            self.engine.camera.layers, = self._restore_layers
            self._restore_layers = None

        if self._last_published in order:
            start = order.index(self._last_published) + 1
            order = order[start:] + order[:start]
        for node in order:
            plot = self.plots[node]
            if plot.transition is not None:
                continue
            desired = plot.batches if plot.wanted else {}
            for key, batch in desired.items():
                if key in plot.pending or key in plot.staged:
                    continue
                old = plot.live.get(key)
                if old is not None and self._matches(batch, old[0]):
                    continue
                if not can_submit():
                    return
                version = next(self.engine._cell_versions)
                identity = (id(self), 0, version, 0)
                mesh = self.engine._mesh(batch.geometry)
                material = self.engine._material(self._material(key, batch))
                anchor, transforms, tint = batch.native_rows
                if not self._native.stream_instances(identity, version, mesh, material, anchor,
                                                     transforms, NATURE_LAYER, tint, initial_fade=0.0):
                    return
                plot.pending[key] = (batch.ids, identity, version)
                submitted += 1
                self._last_published = node
            if plot.pending:
                continue
            outgoing = [
                handle for key, (ids, handle) in plot.live.items()
                if not self._matches(desired.get(key), ids)
            ]
            incoming = [handle for _, handle in plot.staged.values()]
            if incoming or outgoing:
                if not can_submit():
                    return
                receipt = next(self.engine._cell_versions)
                if not self._native.stream_transition(receipt, incoming, outgoing, FADE_SECONDS):
                    return
                plot.transition = receipt, outgoing
                plot.live = {key: item for key, item in plot.live.items() if key in desired}
                plot.live.update(plot.staged)
                plot.staged.clear()
                submitted += 1
            if not plot.wanted and not plot.live and not plot.transition:
                del self.plots[node]

    def _retire(self, nodes):
        for node in nodes:
            plot = self.plots.pop(node)
            if plot.future is not None:
                plot.future.cancel()
            if self._native is None:
                self._retirements.extend(handle.indices for _, handle in plot.live.values())
            else:
                self._collect_native(plot, retiring=True)
                self._retirements.extend(handle for _, handle in plot.live.values())

    def reset(self) -> None:
        """Invalidate the old cut and retire it through subsequent frames."""
        self._retire(list(self.plots))
        if (self._retirements or self._hiding) and self._restore_layers is None:
            layers = self.engine.camera.layers
            self._restore_layers = (layers,)
            self.engine.camera.layers = {0} if layers is None else layers - {NATURE_LAYER}
        self._last_published = None

    def close(self) -> None:
        self.reset()
        if self._native is None:
            while self._retirements:
                self.engine.destroy(self._retirements.popleft())
        else:
            while self._retirements:
                self._native.stream_hide(*self._retirements.popleft())
            self._native.stream_discard_results(list(self._hiding))
            self._hiding.clear()
        if self._restore_layers is not None:
            self.engine.camera.layers, = self._restore_layers
            self._restore_layers = None
        self._pool.shutdown(wait=True, cancel_futures=True)

    def waiting(self) -> int:
        return len(self._retirements) + len(self._hiding) + sum(
            not plot.wanted or plot.transition is not None or bool(plot.staged) or
            plot.plants is None or plot.future is not None or bool(plot.pending) or plot.live.keys() != plot.batches.keys() or any(
                not np.array_equal(batch.ids, plot.live[key][0]) for key, batch in plot.batches.items())
            for plot in self.plots.values())

    def counts(self) -> dict:
        """Count trees and grass currently submitted to the renderer."""
        lod = [0, 0, 0]
        grass = mangles = leaves = 0
        for plot in self.plots.values():
            for (key, _), (idx, _) in plot.live.items():
                if key[0] == "grass":
                    grass += len(idx)
                elif key[0] == "leaf":
                    _, species, variant, crown, _, _, part = key
                    leaves += len(idx) * canopy.group_count(species, variant, crown, part)
                elif key[-1] == "wood":
                    lod[key[-2]] += len(idx)
                    if key[1] == MANGLE:
                        mangles += len(idx)
        return {"trees": sum(lod), "mangroves": mangles, "lod": lod, "leaves": leaves, "grass": grass,
                "nodes": len(self.plots), "waiting": self.waiting()}


class ForestPublisher:
    """Publish the latest visible cut without making the desktop wait for vegetation."""

    def __init__(self, forest):
        self._forest = forest
        self._request = (0, (), (0.0, 0.0, 0.0))
        self._result = (0, forest.counts(), 0.0)
        self._wake = Event()
        self._stop = False
        self._failure = None
        self._thread = Thread(target=self._run, name="stream-vegetation", daemon=True)
        self._thread.start()

    def update(self, drawn, eye):
        if self._failure is not None:
            raise RuntimeError(f"could not publish streamed vegetation: {self._failure}") from self._failure
        self._request = self._request[0], drawn, tuple(eye)
        self._wake.set()

    def reset(self):
        generation, _, eye = self._request
        self._request = generation + 1, (), eye
        self._wake.set()

    def _run(self):
        generation = 0
        next_summary = 0.0
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                if self._stop:
                    return
                requested, drawn, eye = self._request
                if requested != generation:
                    self._forest.reset()
                    generation = requested
                    next_summary = 0.0
                started = perf_counter()
                self._forest.update(drawn, eye)
                finished = perf_counter()
                if finished >= next_summary:
                    self._result = generation, self._forest.counts(), (finished - started) * 1000
                    next_summary = finished + 0.067
        except Exception as error:
            self._failure = error
        finally:
            self._forest.close()

    @property
    def cost(self):
        return self._result[2]

    def waiting(self):
        generation, counts, _ = self._result
        return counts["waiting"] + (generation != self._request[0])

    def counts(self):
        return self._result[1]

    def close(self):
        self._stop = True
        self._wake.set()
        self._thread.join()
