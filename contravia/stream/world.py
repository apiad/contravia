"""The island the streamer reads: heights from island.ctr, and one mesh per quadtree node.

The quadtree's cut is manifoldx's `QuadStreamer`: it splits a node while the node's error on screen
is over a pixel, with hysteresis and the 2:1 restriction, and asks this module to build the nodes it
draws. The terrain payload lives here: a node at level L is sampled from the level of the pyramid whose
cell is about a sixteenth of the node, so a far node costs a handful of cells and a near node reads the
90 m relief at full detail.

Sampling is bilinear at world positions, and every node's edge samples the same shared positions, so
two nodes of one level meet exactly. A seam between two levels is covered by a narrow apron each node
hangs outside its border, a few metres below it: a heightfield's LOD seam is a vertical gap, and the
apron fills it from underneath.

The mesh is the ground above the sea and nothing under it: each triangle that crosses the water level is
cut exactly where it crosses it, so the shore is the line where the relief meets the water and not a
staircase of whole cells. Each vertex takes the tone of the two cover classes under it, blended by
their shares, shaded by its slope and, near the camera, mottled by the ground material (stream/cover.py);
the classes come from the same level of the pyramid as the heights.
"""

from __future__ import annotations

import math
from functools import cached_property
from pathlib import Path
from threading import Lock, local

import numpy as np
import shapely
from manifoldx.streaming import MeshData

from contravia import coast as coastline
from contravia.rules.cover import shade
from contravia.rules.ground import GROUND, SEA
from contravia.stream.cover import blend_table, close_tone
from contravia.stream.ctr import Store
from contravia.stream.shore import STEP as SHORE_STEP
from contravia.stream.shore import Coast, band, replace_band_cells, surface

N = 16  # quads across a distant node, plus the apron
NEAR_QUADS = 20  # 10 m per quad at L0, so each contains whole 5 m shore cells
APRON = 32.0  # metres: how far a node's apron reaches outside its border
MIN_DROP, MAX_DROP = 3.0, 40.0  # metres a node's apron hangs below it


class Terrain:
    """The packed island: a height query, the node grid, and the tree the streamer walks."""

    def __init__(self, path, cell: float = 200.0, levels: int = 13, when=None):
        self.store = Store(path)
        self._streets_lock = Lock()
        self.blend = blend_table(when)
        self.cell, self.levels = float(cell), int(levels)
        self.ox, self.oz = self.store.ox, self.store.oz
        self.step = self.store.step
        self.rows, self.cols = self.store.rows, self.store.cols
        self.x1 = self.ox + (self.cols - 1) * self.step
        self.z1 = self.oz + (self.rows - 1) * self.step
        # The tree's origin is in level-0 cells of `cell` metres; the root covers the whole island.
        self.origin = (math.floor(self.ox / self.cell), math.floor(self.oz / self.cell))
        self.centre = self._centre()
        # what the shore is made of, if this build has it; a data folder without shore.src has no band
        self.folder = folder = Path(path).parent
        self.coast = Coast.load(folder / "shore.src")
        shoreline = folder / coastline.NAME
        land = coastline.load(shoreline) if shoreline.is_file() else None
        self._atlas_source = None
        self._atlas_worker = local()
        from contravia.causeway import Causeways
        from contravia.water import Water

        self.water = Water.of(folder)
        self.causeways = Causeways.of(folder)
        if land is not None and not land.is_empty:
            if self.causeways is not None:
                land = land.union(self.causeways.outline())
            self._atlas_source = shapely.to_wkb(land)

    def _coast_for_worker(self):
        """Keep GEOS's lazily prepared indexes private to each mesh builder."""
        land = getattr(self._atlas_worker, "land", None)
        if land is None and self._atlas_source is not None:
            land = shapely.from_wkb(self._atlas_source)
            shapely.prepare(land)
            self._atlas_worker.land = land
        return land

    @cached_property
    def streets(self):
        """Open the optional street graph when a streaming consumer first needs it."""
        from contravia.stream.street_graph import StreetGraph

        # cached_property can enter this getter on several threads before it caches
        # the result. Publish the shared connection while still holding the lock.
        with self._streets_lock:
            if "streets" not in self.__dict__:
                self.streets = StreetGraph.discover(self.folder)
            return self.streets

    def close(self) -> None:
        streets = self.__dict__.get("streets")
        if streets is not None:
            streets.close()
        self.store.close()

    def _centre(self) -> tuple[float, float]:
        """The land centroid, read from the coarsest level so the whole island costs a few blocks."""
        level = self.store.nlevels - 1
        rows, cols = self.store.dims(level)
        heights = self.store.window(level, 0, 0, rows, cols)
        r, c = np.nonzero(heights > 6)
        if not len(r):
            r, c = np.array([rows // 2]), np.array([cols // 2])
        size = self.step * (1 << level)
        return self.ox + float(c.mean()) * size, self.oz + float(r.mean()) * size

    # ------------------------------------------------------------ the ground under the car

    def grip(self, x, z):
        """Everywhere the same grip: slice 0 has no road surface yet."""
        return np.ones(np.shape(x), float)

    def height(self, x, z, near=None):
        """The ground at (x, z) in metres, bilinear from the finest level; 0 outside the island."""
        return self._sample(0, x, z)

    def _sample(self, level: int, x, z, *, resident=None) -> np.ndarray:
        """Bilinear heights at world positions, from one level of the pyramid."""
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        step = self.step * (1 << level)
        u = (x - self.ox) / step
        v = (z - self.oz) / step
        rows, cols = self.store.dims(level)
        inside = (u >= 0) & (u <= cols - 1) & (v >= 0) & (v <= rows - 1)
        u = np.clip(u, 0.0, cols - 1.0)
        v = np.clip(v, 0.0, rows - 1.0)
        if resident is None:
            r0, c0 = math.floor(v.min()), math.floor(u.min())
            r1 = min(rows, math.floor(v.max()) + 2)
            c1 = min(cols, math.floor(u.max()) + 2)
            window = self.store.window(level, r0, c0, r1, c1).astype(np.float32) / 10.0
        else:
            r0, c0, window = resident
        i0 = np.clip(np.floor(v).astype(int) - r0, 0, window.shape[0] - 1)
        j0 = np.clip(np.floor(u).astype(int) - c0, 0, window.shape[1] - 1)
        i1 = np.minimum(i0 + 1, window.shape[0] - 1)
        j1 = np.minimum(j0 + 1, window.shape[1] - 1)
        ti, tj = v - np.floor(v), u - np.floor(u)
        top = window[i0, j0] * (1 - tj) + window[i0, j1] * tj
        bottom = window[i1, j0] * (1 - tj) + window[i1, j1] * tj
        out = top * (1 - ti) + bottom * ti
        return np.where(inside, out, 0.0)

    # ------------------------------------------------------------ the quadtree

    def node_box(self, level: int, a: int, b: int) -> tuple[float, float, float]:
        """(x0, z0, side) of node (level, a, b) in world metres."""
        side = self.cell * (1 << level)
        return (self.origin[0] + a * (1 << level)) * self.cell, \
            (self.origin[1] + b * (1 << level)) * self.cell, side

    def exists(self, level: int, a: int, b: int) -> bool:
        """Whether a node reaches into the packed island at all."""
        x0, z0, side = self.node_box(level, a, b)
        return (x0 <= self.x1 + self.step and x0 + side >= self.ox - self.step
                and z0 <= self.z1 + self.step and z0 + side >= self.oz - self.step)

    def _native_cut_keys(self) -> tuple[np.ndarray, list[int]]:
        """Pack the same rectangles as exists(), clipped to the root, in level order."""
        axes, offsets = [], [0]
        for level in range(self.levels + 1):
            span = 1 << level
            side = self.cell * span
            indices = np.arange(1 << (self.levels - level))
            x0 = (self.origin[0] + indices * span) * self.cell
            z0 = (self.origin[1] + indices * span) * self.cell
            a = indices[(x0 <= self.x1 + self.step) & (x0 + side >= self.ox - self.step)].astype(np.uint64)
            b = indices[(z0 <= self.z1 + self.step) & (z0 + side >= self.oz - self.step)].astype(np.uint64)
            axes.append((a << 32, b))
            offsets.append(offsets[-1] + a.size * b.size)
        keys = np.empty(offsets[-1], np.uint64)
        for level, (a, b) in enumerate(axes):
            nodes = keys[offsets[level]:offsets[level + 1]].reshape(a.size, b.size)
            np.bitwise_or(a[:, None], b, out=nodes)
        return keys, offsets

    def _classes(self, x, z):
        """The class and minority byte of the level-0 cell nearest each point."""
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        u = (x - self.ox) / self.step
        v = (z - self.oz) / self.step
        rows, cols = self.store.dims(0)
        r0 = max(0, math.floor(v.min()) - 1)
        c0 = max(0, math.floor(u.min()) - 1)
        r1 = min(rows, math.ceil(v.max()) + 2)
        c1 = min(cols, math.ceil(u.max()) + 2)
        cls = self.store.classes(0, r0, c0, r1, c1)
        minor = self.store.minority(0, r0, c0, r1, c1)
        i = np.clip(np.rint(v).astype(np.int64) - r0, 0, cls.shape[0] - 1)
        j = np.clip(np.rint(u).astype(np.int64) - c0, 0, cls.shape[1] - 1)
        return cls[i, j], minor[i, j]

    def codes(self, x, z) -> np.ndarray:
        """The class the ground carries at points (x, z), for the shore's mangroves and its base colour."""
        return self._classes(x, z)[0]

    def colour(self, x, z) -> np.ndarray:
        """The streaming ground's blended tone at points (x, z)."""
        codes, minors = self._classes(x, z)
        return self.blend[codes, minors]

    def error(self, level: int) -> float:
        """The node's geometric error in metres, for the cut's screen-space test.

        Two terms: one sample of the node's own mesh in eight, which keeps the near ground dense enough
        that a quad never spans the screen, and what its mip loses against the finest grid, which is the
        silhouette's error and grows only once the mip gets coarser than the packed step. Both double a
        level, so a parent's error is at least twice its child's and the cut has a fixed point.
        """
        sample = self.cell * (1 << level) / N
        lost = 0.5 * max(0.0, sample - self.step)
        return max(1.0, sample / 8.0, lost)

    def mip(self, side: float) -> int:
        """The level of the pyramid a node of this side samples: the finest whose cell is a sample."""
        sample = max(side / N, self.step)
        return min(self.store.nlevels - 1, max(0, math.floor(math.log2(sample / self.step) + 1e-9)))

    def node_height(self, node, x, z):
        """The ground triangles inside a node, evaluated at points owned by that node."""
        x0, z0, side = self.node_box(*node)
        step = side / N
        u, v = (np.asarray(x) - x0) / step, (np.asarray(z) - z0) / step
        i, j = np.floor(u), np.floor(v)
        tx, tz = u - i, v - j
        gx, gz = x0 + i * step, z0 + j * step
        level = self.mip(side)
        y00 = self._sample(level, gx, gz)
        y01 = self._sample(level, gx + step, gz)
        y10 = self._sample(level, gx, gz + step)
        y11 = self._sample(level, gx + step, gz + step)
        return np.where(tx + tz <= 1, y00 + tx * (y01 - y00) + tz * (y10 - y00),
                        y11 + (1 - tx) * (y10 - y11) + (1 - tz) * (y01 - y11))

    def mesh(self, level: int, a: int, b: int, cover: bool = True, *, nature: bool = False,
             scatter_clear=None, structures=None, block_floor=None, floor_color=None,
             floor_surface: int = 0) -> MeshData | None:
        """The node's mesh relative to its corner: a bilinear grid, its normals, and a dropped apron.

        With cover off the ground is the game's flat grey, same heights, the way the layer switch promises;
        with it on each vertex carries its two classes' blended tone and the surface its material needs.
        None when every triangle of it is under the sea: the streamer keeps the square as an empty cell."""
        x0, z0, side = self.node_box(level, a, b)
        water = None
        land = self._coast_for_worker() if level >= 2 else None
        if land is not None:
            edge = APRON + 0.001
            extent = shapely.box(x0 - edge, z0 - edge, x0 + side + edge, z0 + side + edge)
            if not land.intersects(extent):
                return None
            if not land.covers(extent):
                water = shapely.transform(extent.difference(land), lambda xy: xy - [x0, z0])
        detail = structures is not None and structures.portal_fallback(level, a, b) is not None
        mesh_level = 1 if detail else level
        detail_scale = min(4, 1 << (level - mesh_level))
        level_of_mip = self.mip(side / detail_scale)
        step = self.step * (1 << level_of_mip)
        rows, cols = self.store.dims(level_of_mip)
        quads = NEAR_QUADS if mesh_level <= 1 and self.cell == 200 else N
        quads *= detail_scale
        q = side / quads
        # The samples, in the mip's cell coordinates, with one cell of margin: the apron reuses the border.
        extend = np.arange(-1, quads + 2)
        gx = x0 + extend * q
        gz = z0 + extend * q
        # The apron is a narrow lip, not a sample wide: at a coarse node a sample is kilometres.
        width = min(q, APRON)
        gx[0], gx[-1] = x0 - width, x0 + side + width
        gz[0], gz[-1] = z0 - width, z0 + side + width
        u = (gx - self.ox) / step
        v = (gz - self.oz) / step
        r0 = max(0, math.floor(v.min()))
        c0 = max(0, math.floor(u.min()))
        r1 = min(rows, math.ceil(v.max()) + 1)
        c1 = min(cols, math.ceil(u.max()) + 1)
        if r1 <= r0 or c1 <= c0:
            heights = np.zeros((quads + 3, quads + 3), np.float32)
            codes = np.zeros((quads + 3, quads + 3), np.uint8)
            minors = np.zeros((quads + 3, quads + 3), np.uint8)
        else:
            window = self.store.window(level_of_mip, r0, c0, r1, c1).astype(np.float32) / 10.0
            heights = _bilinear(window, v - r0, u - c0)
            classes = self.store.classes(level_of_mip, r0, c0, r1, c1)
            codes = _nearest(classes, v - r0, u - c0)
            minors = _nearest(self.store.minority(level_of_mip, r0, c0, r1, c1), v - r0, u - c0)
        if land is not None and mesh_level >= 2:
            # The polygon supplies the coastline. Coarse height averages can put low banks below sea level.
            np.maximum(heights, SEA + 0.05, out=heights)
        # The apron: the outer ring drops, so a level's seam has no vertical gap to see through.
        drop = min(MAX_DROP, max(MIN_DROP, self.error(level)))
        heights[0, :] -= drop
        heights[-1, :] -= drop
        heights[:, 0] -= drop
        heights[:, -1] -= drop
        ys = heights
        xx, zz = np.meshgrid(gx - x0, gz - z0)  # MeshData is relative to the node's corner
        positions = np.stack([xx.ravel(), ys.ravel(), zz.ravel()], axis=1).astype(np.float32)
        # The normals come from the node's own surface: over the dropped apron a border sample would tilt
        # them, and every node would show a shaded edge next to its neighbours.
        dy_dz, dy_dx = np.gradient(ys[1:-1, 1:-1], gz[1:-1] - z0, gx[1:-1] - x0)
        normals = np.stack([-np.pad(dy_dx, 1, mode="edge"), np.ones_like(ys),
                            -np.pad(dy_dz, 1, mode="edge")], axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        normals = normals.reshape(-1, 3).astype(np.float32)
        if cover:
            colors = self.blend[codes, minors].reshape(-1, 3).astype(np.float32)
            if mesh_level <= 1:  # near the camera the ground takes the game's own grass tone, not just its class's
                slope = np.pad(np.hypot(dy_dx, dy_dz), 1, mode="edge").reshape(-1)
                xx, zz = np.meshgrid(gx, gz)
                colors = close_tone(colors, codes.reshape(-1), minors.reshape(-1), xx.reshape(-1),
                                    zz.reshape(-1), slope)
            colors = shade(colors, normals, level)
        else:
            colors = np.tile(np.asarray(GROUND, np.float32), (len(positions), 1))
            colors = shade(colors, normals, level)
        k = quads + 2
        a0 = (np.arange(k)[:, None] * (k + 1) + np.arange(k)[None, :]).ravel()
        b0 = a0 + 1
        c0i = a0 + (k + 1)
        d0 = c0i + 1
        faces = np.concatenate([np.stack([a0, c0i, b0], 1), np.stack([b0, c0i, d0], 1)]).astype(np.uint32)
        field = fine = None
        if mesh_level <= 1 and (nature or (cover and (self.coast is not None or self.water is not None))):
            shore_step = q / max(1, round(q / SHORE_STEP))
            field = surface(self, x0, z0, side, step=shore_step, band_colors_only=detail)
            if cover and field is not None:
                shore_step = field[0].step
                fine = band(self, x0, z0, side, field=field)
        if fine is not None:
            positions, normals, colors, faces = replace_band_cells(
                fine, positions, normals, colors, faces, quads, side, step=shore_step)
        if positions[:, 1].min() < SEA:  # the sea only cuts what reaches it: the island's inland nodes are left whole
            at, faces = clip({"positions": positions, "normals": normals, "colors": colors}, faces, SEA)
            positions, normals, colors = at["positions"], at["normals"], at["colors"]
        if fine is not None:
            base = len(positions)
            positions = np.concatenate([positions, np.asarray(fine["positions"], np.float32)])
            normals = np.concatenate([normals, np.asarray(fine["normals"], np.float32)])
            colors = np.concatenate([colors, np.asarray(fine["colors"], np.float32)])
            faces = np.concatenate([faces.ravel(), fine["faces"] + base])
            if fine["inland_water"]:
                positions, normals, colors, faces = _river_skirts(positions, normals, colors, faces, side, drop)
        # Surface IDs are categories. Interpolating 0 to 11 across a bank used to draw
        # every intervening pattern (including pavement). Interpolate layer weights instead.
        weights = None
        surf = np.zeros(len(positions), np.int32)
        if cover and mesh_level <= 1:
            from manifoldx.resources import SURFACE_TERRAIN
            from contravia.stream.materials import ground_weights

            col = np.clip(np.rint(positions[:, 0] / q).astype(int) + 1, 0, quads + 2)
            row = np.clip(np.rint(positions[:, 2] / q).astype(int) + 1, 0, quads + 2)
            weights = ground_weights(codes[row, col], None if field is None else field[0],
                                     x0 + positions[:, 0], z0 + positions[:, 2])
            surf.fill(SURFACE_TERRAIN)
            if fine is not None:
                positions, normals, colors, weights, surf, faces = water_faces(
                    field[0], x0, z0, positions, normals, colors, weights, surf, faces)

        if structures is not None and mesh_level <= 1:
            from contravia.stream.structures import cut_ground

            embankment = structures.embankment(level, a, b)
            if embankment is not None:
                mesh = embankment[0]
                positions, normals, faces = mesh.positions, mesh.normals, mesh.indices
                if cover:
                    colors, surf, weights = mesh.colors, mesh.surfaces, mesh.facade
                else:
                    colors = shade(np.tile(np.asarray(GROUND, np.float32), (len(positions), 1)), normals, level)
                    surf, weights = np.zeros(len(positions), np.int32), None
            radius = width + 0.001
            bounds = (x0 - radius, z0 - radius, x0 + side + radius, z0 + side + radius)
            # The physical aperture and its liner use the same source
            # geometry, even when the terrain samples come from a coarser tile.
            opening = structures.opening(bounds, 0)
            roofs = structures.ceiling_faces(bounds, 0)
            if not opening.is_empty or len(roofs):
                channels = dict(positions=positions, normals=normals, colors=colors, surfaces=surf)
                if weights is not None:
                    channels["weights"] = weights
                opening = shapely.transform(opening, lambda xz: xz - [x0, z0])
                channels, faces = cut_ground(opening, channels, faces, roofs=roofs - [x0, 0, z0])
                positions, normals, colors, surf = (channels[k] for k in ("positions", "normals", "colors", "surfaces"))
                weights = channels.get("weights")

        if water is not None:
            from contravia.stream.structures import cut_ground

            channels = {"positions": positions, "normals": normals, "colors": colors, "surfaces": surf}
            if weights is not None:
                channels["weights"] = weights
            channels, faces = cut_ground(water, channels, faces)
            positions, normals, colors, surf = (channels[k] for k in ("positions", "normals", "colors", "surfaces"))
            weights = channels.get("weights")

        if detail and cover:
            structures.remember_portal_rim((level, a, b), (x0, z0, x0 + side, z0 + side), positions, faces)

        if block_floor is not None and not block_floor.is_empty:
            from contravia.stream.street_section import FLOOR
            from contravia.stream.structures import cut_ground

            channels = dict(positions=positions, normals=normals, colors=colors, surfaces=surf)
            if weights is not None:
                channels["weights"] = weights
            channels, faces = cut_ground(block_floor, channels, faces,
                                         floor_color=FLOOR if floor_color is None else floor_color,
                                         floor_surface=floor_surface)
            positions, normals, colors, surf = (channels[k] for k in ("positions", "normals", "colors", "surfaces"))
            weights = channels.get("weights")

        if nature and field is not None:
            from contravia.mesh import MeshBuilder
            from contravia.rules import shore as rules

            builder = MeshBuilder()
            rules.dress(builder, field[0], scatter_clear=scatter_clear)
            rocks = builder.to_meshdata(x0, z0)
            base = len(positions)
            positions = np.concatenate([positions, rocks.positions])
            normals = np.concatenate([normals, rocks.normals])
            colors = np.concatenate([colors, rocks.colors])
            surf = np.concatenate([surf, np.zeros(len(rocks.positions), np.int32)])
            if weights is not None and len(rocks.positions):
                weights = np.pad(weights, ((0, len(rocks.positions)), (0, 0)))
            faces = np.concatenate([faces.ravel(), rocks.indices + base])
        if not len(faces):
            return None  # open sea: the water plane draws it, and the streamer keeps an empty cell
        # MeshData.indices is the flat list of indices, as manifoldx's streamer packs it (a third of a
        # 2-D triangle list would be drawn if it were not).
        return MeshData(positions=positions, normals=normals, colors=colors,
                        indices=np.asarray(faces, np.uint32).ravel(), surfaces=surf, facade=weights)


def water_faces(field, x0, z0, positions, normals, colors, weights, surfaces, faces):
    """Split at the shoreline. A wet face uses the water shader instead of overlapping the ground."""
    from manifoldx.resources import SURFACE_WATER
    from contravia.rules import shore

    x, z = x0 + positions[:, 0], z0 + positions[:, 2]
    distance = field.sample(field.d, x, z)
    triangles = faces.reshape(-1, 3)
    touches = (distance[triangles] < 0).any(axis=1)
    if not touches.any():
        return positions, normals, colors, weights, surfaces, faces
    used, remap = np.unique(triangles[touches], return_inverse=True)
    near = remap.reshape(-1, 3)
    d = distance[used]
    base = {"positions": positions[used], "normals": normals[used], "colors": colors[used], "weights": weights[used]}
    dry, dry_faces = clip(base, near, 0, values=d)

    marine = 1 - field.sample(field.w[..., shore.BANK], x[used], z[used])
    wind = np.array([0.8, 0.6])
    current = wind if field.flow is None else field.sample(field.flow, x[used], z[used])
    flow = np.column_stack((current*(1-marine[:, None]) + wind*marine[:, None], -d, marine))
    wet, wet_faces = clip(dict(base, weights=flow), near, 0, values=-d)
    # Interpolate both sides first. Exactly on the shared edge, sediment is zero
    # and the dry and wet vertices therefore keep exactly the same base colour.
    salinity = wet["weights"][:, 3:4]
    bed = np.asarray(shore.MUD) + salinity * (np.asarray(shore.WET_SAND) - shore.MUD)
    sediment = shore.smooth(0.0, 3.0, wet["weights"][:, 2:3])
    wet["colors"] = wet["colors"] * (1-sediment) + bed * sediment
    # Compact both lists: clip retains the input vertices even when every face on one side was cut away.
    outside, mapped = np.unique(triangles[~touches], return_inverse=True)
    channels = {"positions": positions, "normals": normals, "colors": colors, "weights": weights}
    pieces = {key: [array[outside]] for key, array in channels.items()}
    materials = [surfaces[outside]]
    indices = [mapped.ravel().astype(np.uint32)]
    offset = len(outside)
    dry_material = surfaces[used[0]]
    for result, group, surface_id in ((dry, dry_faces, dry_material), (wet, wet_faces, SURFACE_WATER)):
        ids, mapped = np.unique(group, return_inverse=True)
        for key in channels:
            pieces[key].append(result[key][ids].astype(np.float32))
        materials.append(np.full(len(ids), surface_id, np.int32))
        indices.append((mapped.ravel() + offset).astype(np.uint32))
        offset += len(ids)
    return (np.concatenate(pieces["positions"]), np.concatenate(pieces["normals"]),
            np.concatenate(pieces["colors"]), np.concatenate(pieces["weights"]),
            np.concatenate(materials), np.concatenate(indices))


def _river_skirts(positions, normals, colors, faces, side, drop):
    """Hang the seam vertically from the finished bank and water elevations."""
    triangles = faces.reshape(-1, 3)
    x, z = positions[:, 0], positions[:, 2]
    edges = []
    for boundary in (x == 0, x == side, z == 0, z == side):
        mask = boundary[triangles]
        row, corner = np.nonzero(mask & np.roll(mask, -1, axis=1))
        edges.append(np.stack((triangles[row, corner], triangles[row, (corner + 1) % 3]), axis=1))
    edges = np.concatenate(edges)
    vertices, remap = np.unique(edges, return_inverse=True)
    lower = positions[vertices].copy()
    lower[:, 1] -= drop
    a, b = edges.T
    c, d = (remap.reshape(-1, 2) + len(positions)).T
    walls = np.stack((b, a, c, b, c, d), axis=1).astype(np.uint32)
    return (np.concatenate((positions, lower)), np.concatenate((normals, normals[vertices])),
            np.concatenate((colors, colors[vertices])),
            np.concatenate((faces.ravel(), walls.ravel())))


def _bilinear(a: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Sample a grid at fractional row v and column u, clamped to its cells."""
    rows, cols = a.shape
    v = np.clip(v, 0.0, rows - 1.0)
    u = np.clip(u, 0.0, cols - 1.0)
    i0 = np.floor(v).astype(np.int32)
    j0 = np.floor(u).astype(np.int32)
    i1 = np.minimum(i0 + 1, rows - 1)
    j1 = np.minimum(j0 + 1, cols - 1)
    ti = (v - i0)[:, None]
    tj = (u - j0)[None, :]
    top = a[i0][:, j0] * (1 - tj) + a[i0][:, j1] * tj
    bottom = a[i1][:, j0] * (1 - tj) + a[i1][:, j1] * tj
    return top * (1 - ti) + bottom * ti


def clip(at: dict[str, np.ndarray], faces: np.ndarray, level: float, *, values=None) -> tuple[dict, np.ndarray]:
    """The triangles that stand at or above `level`, cut exactly where their edges cross it.

    `at` maps a vertex attribute to an (n, k) array; a vertex on the cut interpolates every attribute
    along its edge. With values, cut on that vertex scalar instead of the vertex height. Triangles wholly under
    the level go, and the rest keep their winding."""
    pos = at["positions"]
    heights = pos[:, 1] if values is None else values
    above = heights[faces] >= level
    count = above.sum(axis=1)
    solid = faces[count == 3]
    cut = np.flatnonzero((count > 0) & (count < 3))
    if not len(cut):
        return at, solid
    sub = faces[cut]
    inside = above[cut]
    nxt = np.array([1, 2, 0])
    v = {k: a[sub] for k, a in at.items()}
    y = heights[sub]
    dy = y[:, nxt] - y
    t = np.divide(level - y, dy, out=np.zeros_like(dy), where=np.abs(dy) > 1e-12)
    cross = inside != inside[:, nxt]
    cand = {}
    for k, a in v.items():
        edge = a + (a[:, nxt] - a) * t[..., None]
        cand[k] = np.stack([a[:, 0], edge[:, 0], a[:, 1], edge[:, 1], a[:, 2], edge[:, 2]], axis=1)
    keep = np.stack([inside[:, 0], cross[:, 0], inside[:, 1], cross[:, 1],
                     inside[:, 2], cross[:, 2]], axis=1)
    order = np.argsort(~keep, axis=1, kind="stable")
    size = keep.sum(axis=1)
    start = len(pos)
    big = {k: np.concatenate([a, np.take_along_axis(
        cand[k], order[:, :4, None], axis=1).reshape(-1, a.shape[1])]) for k, a in at.items()}
    norm = np.linalg.norm(big["normals"][start:], axis=1, keepdims=True)
    big["normals"][start:] /= np.maximum(norm, 1e-9)
    base = start + 4 * np.arange(len(cut))
    three = np.stack([base, base + 1, base + 2], axis=1)
    four = size == 4
    more = np.stack([base[four], base[four] + 2, base[four] + 3], axis=1)
    return big, np.concatenate([solid, three, more]).astype(np.uint32)


def _nearest(a: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The nearest sample of a grid at fractional row v and column u (a categorical field stays whole)."""
    rows, cols = a.shape
    i = np.clip(np.rint(np.atleast_1d(v)).astype(np.int32), 0, rows - 1)
    j = np.clip(np.rint(np.atleast_1d(u)).astype(np.int32), 0, cols - 1)
    return a[np.ix_(i, j)]
