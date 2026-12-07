"""The shore band of a streaming node: sand, rock, cliff and mangrove where the ground meets the water.

Slice 1 cut the ground exactly at the waterline, but a 200 m node with 17 samples cannot hold a beach.
This module draws a fine grid (5 m) over the band the game calls the shore, `rules.shore.REACH` metres
either side of the waterline, and lays it over the node's ground: the signed distance to the water, the
six type shares, the profile each type gives the ground, and the colours of sand, wet sand, rock, mud and
the shallows. The rules are the game's own (`rules.shore`); what changes is the grid, one per node instead
of one per 1 km cell, and the colours, which start from the streaming ground's two-class blend.

The band is only built for a node that has water within the reach, at level 1 or finer, and only while the
cover layer is on. Its outer edge blends back to the relief, so it meets the node's own ground without a
step, and it is drawn over that ground rather than replacing it, so a shared edge cannot crack.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from contravia.rules import shore as rules
from contravia.rules.ground import SEA

STEP = 5.0  # metres between the band's nodes: a beach's slope shows, and a node of 400 m is 81 across
MARGIN = 55.0  # metres measured past the node, so every node edge sees the same water as its neighbour


class Coast:
    """What OSM says the shore is made of, in local metres, for the nodes near it."""

    def __init__(self, features: dict | None = None):
        import shapely

        self.features = {k: g for k, g in (features or {}).items() if g is not None and not g.is_empty}
        self.trees = {k: shapely.STRtree(shapely.get_parts(g)) for k, g in self.features.items()}

    @classmethod
    def load(cls, path: str | Path) -> Coast | None:
        """The features in shore.src, or None when the built island has no shore."""
        path = Path(path)
        if not path.exists():
            return None
        from contravia import shore

        return cls(shore.load(path))

    def near(self, kind: str, box):
        """The parts of OSM's kind of feature within box, as one geometry or None."""
        import shapely

        tree = self.trees.get(kind)
        if tree is None:
            return None
        hit = tree.query(box)
        return shapely.union_all(tree.geometries.take(hit)) if len(hit) else None


def surface(terrain, x0: float, z0: float, side: float, step: float = STEP, *, band_colors_only=False):
    """The node's shore field and dominant types, or None away from the waterline."""
    import shapely

    from contravia.rules.noise import fbm

    from contravia.geo import CELL

    water = getattr(terrain, "water", None)
    if water is not None:
        near_cell = getattr(water, "near", None)
        if near_cell is None or any(near_cell(i, j)
                                    for i in range(int(np.floor(x0 / CELL)), int(np.ceil((x0 + side) / CELL)))
                                    for j in range(int(np.floor(z0 / CELL)), int(np.ceil((z0 + side) / CELL)))):
            step /= 2

    n = int(round(side / step))
    m = int(np.ceil((rules.REACH + MARGIN) / step))
    t = np.arange(-m, n + m + 1) * step
    x, z = np.meshgrid(x0 + t, z0 + t)
    h = terrain.height(x, z)
    causeways = getattr(terrain, "causeways", None)
    bank = causeways.top(x, z) if causeways is not None else np.full(x.shape, -np.inf)
    sea = np.maximum(h, bank) < SEA
    s = inland = None
    if water is not None:
        wet, level = water.raster(x, z)
        wet = np.asarray(wet, bool) & ~sea & ~np.isfinite(bank)
        if wet.any():
            passes = int(rules.REACH / step) + 2
            s = rules.spread(np.where(wet, np.maximum(level - rules.WATER_Y, 0.0), 0.0), wet | sea, passes)
            inland = rules.spread(wet.astype(float), wet | sea, passes) > 0.5
            sea = sea | wet
    if not sea.any() or (sea.all() and s is None):
        return None
    d = rules.signed(sea, step)
    if s is not None:
        # A blurred distance can erase a one-sample stream. Preserve the surveyed wet side.
        d = np.where(wet, np.minimum(d, -step / 2), d)
    gz, gx = np.gradient(d, step)
    g = np.hypot(gx, gz)
    ux = np.where(g > 1e-6, gx / np.maximum(g, 1e-9), 0.0)
    uz = np.where(g > 1e-6, gz / np.maximum(g, 1e-9), 0.0)
    reach = np.maximum(rules.CLIFF_W - d, 0.0)  # from each node to the point CLIFF_W inland of the water
    top = terrain.height(x + ux * reach, z + uz * reach)
    near = np.abs(d) < rules.REACH
    if s is not None:
        near |= wet
    c = slice(m, m + n + 1)
    if not near[c, c].any():
        return None
    steep = near & (top >= rules.SHALLOW_Y + rules.CLIFF_RISE)
    marks = {k: np.zeros(x.shape, bool) for k in ("cliff", "beach", "mangrove")}
    coast = getattr(terrain, "coast", None)
    if coast is not None:
        box = shapely.box(x.min() - 60, z.min() - 60, x.max() + 60, z.max() + 60)
        pts = None
        for kind, mark in marks.items():
            geom = coast.near(kind, box)
            if geom is None:
                continue
            if pts is None:
                pts = shapely.points(x[near], z[near])
            mark[near] = shapely.distance(geom, pts) <= rules.NEAR[kind]
    codes = terrain.codes(x, z)
    mangrove = np.isin(codes, (90, 95))
    if mangrove.any():
        from scipy.ndimage import distance_transform_edt

        # Cover describes the land canopy. Its footprint must reach the adjacent shallows,
        # where the 90 m elevation grid can put the waterline beyond the last cover pixel.
        marks["mangrove"] |= near & (distance_transform_edt(~mangrove, sampling=step) <= 45.0)
    riprap = rules.blur(np.isfinite(bank).astype(float), max(1, round(rules.BLUR / step / 2))) > 0
    types = rules.kind(marks["cliff"], marks["beach"], marks["mangrove"], steep, riprap, inland)
    w = rules.shares(types)
    top = np.where(marks["cliff"], np.maximum(top, rules.SHALLOW_Y + rules.CLIFF_MIN), top)
    rough = fbm(x.ravel(), z.ravel(), 3.0, seed=11).reshape(x.shape)
    h = np.maximum(h, bank)
    if s is not None:
        h = h - s  # measured from the nearest water, as the profiles are; put back once they are mixed
    if band_colors_only:
        # Coarse portal tiles can span kilometres at the shore's fine step.
        # Profile mixing is pointwise, so bound its scratch arrays by rows.
        y = np.empty_like(d)
        for start in range(0, len(d), 64):
            rows = slice(start, start + 64)
            y[rows] = (rules.profiles(d[rows], h[rows], top[rows], rough[rows]) * w[rows]).sum(axis=-1)
    else:
        y = (rules.profiles(d, h, top, rough) * w).sum(axis=-1)
    out = d < -rules.shallows(w)
    deep = rules.SEA_COLOUR
    if s is not None:
        y, h = y + s, h + s
        out = out & (s <= 0)  # water over the sea has no plane under it: the grid draws it
        fade = rules.smooth(0.0, rules.RIVER_FADE, s)[..., None]
        deep = rules.SEA_COLOUR + np.subtract(rules.RIVER_COLOUR, rules.SEA_COLOUR) * fade
    if band_colors_only:
        from scipy.ndimage import binary_dilation

        # A visible fine face has at least one shore vertex. Its other vertices
        # are at most one grid step away on either axis.
        visible = binary_dilation(near[c, c], structure=np.ones((3, 3), dtype=bool))
        row, col = np.nonzero(visible)
        rgb = np.zeros((n + 1, n + 1, 3))
        at = row + m, col + m
        base = terrain.colour(x[at], z[at])
        water_colour = deep if s is None else deep[at]
        rgb[row, col] = (rules.colours(d[at], base, rough[at], water_colour)
                         * w[at][..., None]).sum(axis=-2)
    else:
        base = terrain.colour(x, z)
        rgb = (rules.colours(d, base, rough, deep) * w[..., None]).sum(axis=-2)
        rgb = rgb[c, c]
    # the node's own window: the margin stays out of the mesh
    sz, sx = np.gradient(y, step)
    nrm = np.stack([-sx, np.ones_like(sx), -sz], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    flow = None
    if s is not None:
        from scipy.ndimage import gaussian_filter

        # Estimate the channel axis on the padded grid so adjacent nodes agree. Doubling
        # the angle makes opposing bank normals reinforce each other at the centreline.
        spread = max(1.0, 3.0 / step)
        angle = 0.5 * np.arctan2(gaussian_filter(-2 * gx * gz, spread),
                                 gaussian_filter(gz * gz - gx * gx, spread))
        tx, tz = np.cos(angle), np.sin(angle)
        sz, sx = np.gradient(s, step)
        sign = np.where(tx*sx + tz*sz > 1e-4, -1.0, 1.0)
        flow = np.stack((tx[c, c] * sign[c, c], tz[c, c] * sign[c, c]), axis=-1).astype(np.float32)
    field = rules.Field(x0, z0, d[c, c], w[c, c], near[c, c].astype(float), y[c, c],
                        nrm[c, c], rgb, out[c, c], None if s is None else s[c, c], step, side, flow)
    return field, types[c, c]


def band(terrain, x0: float, z0: float, side: float, step: float = STEP, *, field=None) -> dict | None:
    """The visible shore triangles relative to the node's corner, or None away from water."""
    result = surface(terrain, x0, z0, side, step) if field is None else field
    if result is None:
        return None
    f, types = result
    step = f.step
    d, y, nrm, rgb, out = f.d, f.y, f.n, f.rgb, f.out
    n = len(d) - 1
    keep = ~out
    inside = f.keep > 0
    k = n + 1
    # Find valid triangles on the grid before allocating their index arrays.
    # Keep the original order, with all lower triangles before the upper ones.
    keep_side = keep[1:, :-1] & keep[:-1, 1:]
    inside_side = inside[1:, :-1] | inside[:-1, 1:]
    row, col = np.nonzero(keep_side & keep[:-1, :-1] & (inside_side | inside[:-1, :-1]))
    lower = row * k + col
    row, col = np.nonzero(keep_side & keep[1:, 1:] & (inside_side | inside[1:, 1:]))
    upper = row * k + col
    faces = np.concatenate((np.stack((lower, lower + k, lower + 1), axis=1),
                            np.stack((upper + 1, upper + k, upper + k + 1), axis=1)))
    if not len(faces):
        return None
    # only the band's own vertices are wanted: drop the rest and renumber
    used = np.unique(faces)
    remap = np.full(k * k, -1, np.int64)
    remap[used] = np.arange(len(used))
    # Carry the dry bank back into the coarse mesh's actual vertex colours and material.
    ground_share = np.zeros(len(used))
    for kind, (start, end) in enumerate(rules.BAND):
        ground_share += f.w.reshape(-1, f.w.shape[-1])[used, kind] * rules.smooth(
            start, end, d.ravel()[used])
    row, col = np.divmod(used, k)
    return {"inland_water": f.s is not None, "ground_share": ground_share, "positions": np.stack([col * step, y.ravel()[used], row * step], axis=1),
            "normals": nrm.reshape(-1, 3)[used], "colors": rgb.reshape(-1, 3)[used].astype(np.float32),
            "faces": remap[faces].ravel().astype(np.uint32), "types": types.ravel()[used],
            "d": d.ravel()[used]}


def replace_band_cells(fine, positions, normals, colors, faces, quads, side, step=STEP):
    """Retile the coarse cells touched by the band, leaving exactly one face per fine triangle."""
    stride = quads + 3  # coarse vertices across the node plus the apron
    n = round(side / step)
    ratio, remainder = divmod(n, quads)
    if remainder or not np.isclose(n * step, side):
        raise ValueError("the fine shore grid must subdivide the coarse terrain grid")
    width = n + 1
    row, col = np.rint(fine["positions"][:, [2, 0]].T / step).astype(np.int32)
    fine_ids = row * width + col
    triangles = fine_ids[fine["faces"].reshape(-1, 3)]
    lower = triangles[:, 0]
    upper = triangles[:, 1] - lower != width
    anchors = lower - upper
    cells = (anchors // width // ratio) * quads + anchors % width // ratio
    cells = np.unique(cells)

    # Replace the whole coarse quad so both triangulations meet on its outer edges.
    coarse_anchors = (cells // quads + 1) * stride + cells % quads + 1
    first = coarse_anchors // stride * (stride - 1) + coarse_anchors % stride
    face_count = (stride - 1) ** 2
    keep = np.ones(len(faces), bool)
    keep[first] = False
    keep[first + face_count] = False
    if fine["inland_water"]:
        # The old apron crosses a carved channel at the original ground height.
        ring = keep.reshape(2, stride - 1, stride - 1)
        ring[:, [0, -1], :] = False
        ring[:, :, [0, -1]] = False
    coarse_faces = faces[keep]

    offsets = (np.arange(ratio)[:, None] * width + np.arange(ratio)).ravel()
    fine_anchors = ((cells // quads * width + cells % quads) * ratio)[:, None] + offsets
    a = fine_anchors.ravel()
    lower = np.stack((a, a + width, a + 1), axis=1)
    upper = np.stack((a + 1, a + width, a + width + 1), axis=1)
    added = np.concatenate((lower, upper))
    keys = np.concatenate((2 * a, 2 * a + 1))
    added = added[~np.isin(keys, 2 * anchors + (triangles[:, 1] - triangles[:, 0] != width))]
    used, remapped = np.unique(added, return_inverse=True)

    # Reuse the exact two coarse triangle planes outside the band.
    def coarse_weights(ids):
        row, col = np.divmod(ids, width)
        i = np.minimum(col // ratio, quads - 1)
        j = np.minimum(row // ratio, quads - 1)
        u, v = col / ratio - i, row / ratio - j
        a = (j + 1) * stride + i + 1
        flip = u + v > 1
        indices = np.stack((a + np.where(flip, stride + 1, 0), a + 1, a + stride), axis=1)
        weights = np.stack((np.abs(1 - u - v), np.where(flip, 1 - v, u), np.where(flip, 1 - u, v)), axis=1)
        return indices, weights

    def interpolate(values, indices, weights):
        return np.sum(values[indices] * weights[..., None], axis=1).astype(values.dtype)

    indices, weights = coarse_weights(used)
    verts = interpolate(positions, indices, weights)
    source, mix = coarse_weights(fine_ids)
    share = fine["ground_share"][:, None]
    ground = interpolate(colors, source, mix)
    fine["colors"] = fine["colors"] * (1 - share) + ground * share
    # Both sides of the band edge share its heights, including where it enters the water.
    _, fill_idx, band_idx = np.intersect1d(used, fine_ids, return_indices=True)
    verts[fill_idx, 1] = fine["positions"][band_idx, 1]
    return (np.concatenate((positions, verts)),
            np.concatenate((normals, interpolate(normals, indices, weights))),
            np.concatenate((colors, interpolate(colors, indices, weights))),
            np.concatenate((coarse_faces, remapped.reshape(-1, 3) + len(positions))).astype(np.uint32))
