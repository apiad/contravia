"""Generate carriageway ribbons for the far terrain nodes from physical street axes."""

from functools import lru_cache
from itertools import batched, chain, groupby, pairwise
from math import ceil, floor, hypot, log2

import numpy as np
import shapely
from manifoldx.streaming import MeshData
from PIL import Image, ImageDraw

from contravia.rules.ground import WATER_Y
from contravia.stream.street_section import ASPHALT, GRAVEL, REACH
from contravia.stream.streets import GRADE_STEP
from contravia.stream.world import APRON, N, _bilinear

MIN_LEVEL = 2
COUNTRY_LEVEL = 9  # Graph prominence query, independent of the drawn terrain level.
COUNTRY_SCALE = 128  # metres per pixel
STYLE_START = 4
# Same mustard and paper pigments as the atlas, in linear RGB.
ATLAS_MAIN = tuple((channel / 255) ** 2.2 for channel in (242, 193, 78))
ATLAS_STREETS = tuple((channel / 255) ** 2.2 for channel in (228, 218, 196))
MAIN_WIDTH = 8.0
CLEARANCE = 0.10
STRUCTURE_HEIGHT = 5.0
UNPAVED = {"dirt", "earth", "gravel", "unpaved", "ground", "sand"}


def map_style(metres_per_pixel):
    """Return a stable width band for the map camera, or 0 for physical width."""
    if metres_per_pixel < STYLE_START:
        return 0
    return 1 << floor(log2(metres_per_pixel) + 0.5)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _layer(profile):
    if profile["structure"] == "bridge":
        return max(1, profile["layer"])
    if profile["structure"] == "tunnel":
        return min(-1, profile["layer"])
    return 0


@lru_cache(maxsize=1)
def _plane_grid():
    """Build the same diagonals as the interior of Terrain.mesh in grid units."""
    z, x = np.indices((N, N))
    a = np.column_stack((x.ravel(), z.ravel()))
    b, c, d = a + (1, 0), a + (0, 1), a + (1, 1)
    triangles = np.stack((np.stack((a, c, b), axis=1), np.stack((d, b, c), axis=1)), axis=1)
    polygons = shapely.polygons(triangles.reshape(-1, 3, 2))
    return shapely.STRtree(polygons)


def _drape(triangles, heights):
    """Split only the faces spanning terrain planes; return triangles and source rows."""
    flat = np.all(heights == heights[0, 0])
    x, z = np.moveaxis(triangles, -1, 0)
    inside = ((x >= 0) & (x <= N) & (z >= 0) & (z <= N)).all(axis=1)
    if flat:
        direct = inside
        planes = np.zeros(len(triangles), dtype=int)
        tree = None
    else:
        grid = _plane_grid()
        centre = triangles.mean(axis=1)
        ix, iz = np.clip(np.floor(centre).astype(int), 0, N - 1).T
        u, v = x - ix[:, None], z - iz[:, None]
        upper = centre[:, 0] - ix + centre[:, 1] - iz > 1
        direct = (inside & ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).all(axis=1)
                  & np.where(upper[:, None], u + v >= 1, u + v <= 1).all(axis=1))
        planes = 2 * (iz * N + ix) + upper
        tree = grid

    result = triangles[direct]
    rows = np.flatnonzero(direct)
    plane_ids = planes[direct]
    remaining = np.flatnonzero(~direct)
    if len(remaining):
        parts = shapely.polygons(triangles[remaining])
        if tree is None:
            sources = np.arange(len(parts))
            targets = np.zeros(len(parts), dtype=int)
            cutters = shapely.box(0, 0, N, N)
        else:
            sources, targets = tree.query(parts)
            cutters = tree.geometries[targets]
        pieces = shapely.intersection(parts[sources], cutters)
        keep = (shapely.get_type_id(pieces) == shapely.GeometryType.POLYGON) & ~shapely.is_empty(pieces)
        pieces, sources, targets = pieces[keep], sources[keep], targets[keep]
        coordinates = shapely.get_coordinates(pieces)
        sizes = shapely.get_num_coordinates(pieces)
        # Triangle/triangle and triangle/rectangle intersections are convex.
        # Fan each ring from its first point, dropping the repeated closing point.
        starts = np.cumsum(sizes) - sizes
        owner = np.repeat(np.arange(len(sizes)), sizes - 3)
        corners = np.arange(len(owner)) + np.repeat(1 + 3 * np.arange(len(sizes)), sizes - 3)
        fans = np.stack((coordinates[starts[owner]], coordinates[corners], coordinates[corners + 1]), axis=1)
        result = np.concatenate((result, fans))
        rows = np.concatenate((rows, remaining[sources[owner]]))
        plane_ids = np.concatenate((plane_ids, targets[owner]))

    if flat:
        return result, np.full(result.shape[:2], heights[0, 0]), rows
    return result, _plane_y(result, heights, plane_ids), rows


def _plane_y(xz, heights, plane_ids):
    iz, ix = np.divmod(plane_ids // 2, N)
    u, v = (xz - np.column_stack((ix, iz))[:, None]).transpose(2, 0, 1)
    a, b = heights[iz, ix, None], heights[iz, ix + 1, None]
    c, d = heights[iz + 1, ix, None], heights[iz + 1, ix + 1, None]
    return np.where((plane_ids % 2)[:, None], d + (1 - u) * (c - d) + (1 - v) * (b - d),
                    a + u * (b - a) + v * (c - a))


def _atlas_resolution(side, style):
    # At gameplay map cuts, a sample is at most a quarter screen pixel.
    # A fallback covering the island has a fixed memory ceiling.
    limit = 1024
    detail = max(0, ceil(log2(side / (N * style / 4))))
    return min(limit, N << detail)


def _paint_atlas(edges, resolution, x, z, side, style):
    """Paint the projected axes at a fixed screen-scale width by grade."""
    scale = resolution / side
    masks, painters = {}, {}
    for _, points, width, _, layer, joins_start, joins_end in edges:
        stroke = max(1, round(max(width, 1.4 * style) * scale))
        pixels = [(floor((u - x) * scale), floor((v - z) * scale)) for u, v in points]
        if not pixels:
            continue
        if layer not in masks:
            masks[layer] = Image.new("L", (resolution, resolution))
            painters[layer] = ImageDraw.Draw(masks[layer])
        draw = painters[layer]
        # All rays at a linked mouth share the same pixel centre, even for
        # bridges and narrow roundabouts that are smaller than one sample.
        draw.line(pixels, fill=1, width=stroke, joint="curve")
        if stroke > 1:
            radius = (stroke - 1) / 2
            for (u, v), joined in zip((pixels[0], pixels[-1]), (joins_start, joins_end)):
                if joined:
                    draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=1)
    return masks


def _atlas_rectangles(mask):
    """Cover painted samples with disjoint rectangles, merging identical rows."""
    edges = np.diff(np.asarray(mask, dtype=np.int8), axis=1, prepend=0, append=0)
    active, rectangles = {}, []
    for z, row in enumerate(edges):
        spans = set(zip(np.flatnonzero(row > 0), np.flatnonzero(row < 0)))
        for x0, x1 in active.keys() - spans:
            rectangles.append((x0, active.pop((x0, x1)), x1, z))
        for span in spans - active.keys():
            active[span] = z
    rectangles.extend((x0, z0, x1, len(edges)) for (x0, x1), z0 in active.items())
    return np.asarray(rectangles).reshape(-1, 4)


def _drape_atlas(masks, heights, resolution):
    """Turn the painted union of each grade into terrain triangles."""
    chunks, all_y = [], []
    for layer, mask in masks.items():
        grade = layer * STRUCTURE_HEIGHT + CLEARANCE
        x0, z0, x1, z1 = _atlas_rectangles(mask).T
        if not len(x0):
            continue
        a, b = np.column_stack((x0, z0)), np.column_stack((x1, z0))
        c, d = np.column_stack((x0, z1)), np.column_stack((x1, z1))
        faces = np.stack((a, c, b, b, c, d), axis=1).reshape(-1, 3, 2)
        xz, y, _ = _drape(faces * (N / resolution), heights)
        y += grade
        if grade >= CLEARANCE:
            y = np.maximum(y, WATER_Y + CLEARANCE)
        chunks.append(xz)
        all_y.append(y)
    if not chunks:
        return np.empty((0, 3, 2)), np.empty((0, 3))
    return np.concatenate(chunks), np.concatenate(all_y)


def _near_rim(xz, y, owners, origin, step, terrain):
    """Match the detailed grade field along physical L2 rims."""
    side = N * step
    points = xz * step
    on_rim = (points == 0) | (points == side)
    parts, heights, source = [], [], []
    for row in np.flatnonzero(on_rim.any(axis=(1, 2))):
        polygon, labels = [], []
        ring = points[row]
        for i in range(3):
            j = (i + 1) % 3
            a, b = ring[i], ring[j]
            polygon.append(a)
            labels.append(y[row, i])
            common = np.flatnonzero(on_rim[row, i] & on_rim[row, j] & (a == b))
            if len(common):
                axis = 1 - common[0]
                u, v = a[axis] + origin[axis], b[axis] + origin[axis]
                breaks = np.arange(floor(min(u, v) / GRADE_STEP) + 1, ceil(max(u, v) / GRADE_STEP))
                if u > v:
                    breaks = breaks[::-1]
                for position in breaks * GRADE_STEP:
                    t = (position - u) / (v - u)
                    polygon.append((1 - t) * a + t * b)
                    labels.append((1 - t) * y[row, i] + t * y[row, j])
        if len(polygon) == 3:
            parts.append(polygon)
            heights.append(labels)
            source.append(owners[row])
            continue
        centre = ring.mean(axis=0)
        centre_y = y[row].mean()
        for i, point in enumerate(polygon):
            j = (i + 1) % len(polygon)
            parts.append((centre, point, polygon[j]))
            heights.append((centre_y, labels[i], labels[j]))
            source.append(owners[row])
    if not parts:
        return xz, y, owners
    local, rim_y = np.asarray(parts), np.asarray(heights)
    for axis in (0, 1):
        for fixed in (0, side):
            on_side = np.isclose(local[..., axis], fixed, atol=1e-8, rtol=0)
            if not on_side.any():
                continue
            local[..., axis][on_side] = fixed
            along = local[..., 1 - axis][on_side] + origin[1 - axis]
            a = np.floor(along / GRADE_STEP) * GRADE_STEP
            fixed_world = fixed + origin[axis]
            ends = np.stack((a, a + GRADE_STEP))
            y0, y1 = terrain.height(fixed_world, ends) if axis == 0 else terrain.height(ends, fixed_world)
            rim_y[on_side] = y0 + (along - a) / GRADE_STEP * (y1 - y0)
    interior = ~on_rim.any(axis=(1, 2))
    return (np.concatenate((xz[interior], local / step)), np.concatenate((y[interior], rim_y)),
            np.concatenate((owners[interior], source)))


def _strip(points, half, tolerance, joins_start, joins_end, ramps):
    """Sweep a bounded miter strip along a simplified world-space axis."""
    points = [p for p, _ in groupby(map(tuple, points))]
    if len(points) < 2:
        return (), ()
    if len(points) > 2:
        line = shapely.LineString(points)
        closed = points[0] == points[-1]
        simplified = line.simplify(tolerance, preserve_topology=closed)
        reduced = [p for p, _ in groupby(map(tuple, shapely.get_coordinates(simplified)))]
        if len(reduced) >= 2:
            points = reduced
    directions = []
    stations = [0.0]
    for (x, z), (u, v) in pairwise(points):
        dx, dz = u - x, v - z
        length = hypot(dx, dz)
        directions.append((dx / length, dz / length))
        stations.append(stations[-1] + length)
    normals = [(-z, x) for x, z in directions]
    offsets = [normals[0]]
    for (x, z), (u, v) in pairwise(normals):
        scale = max(1 + x * u + z * v, 0.5)
        offsets.append(((x + u) / scale, (z + v) / scale))
    offsets.append(normals[-1])
    # Underlap at connected mouths to fill wedges where headings differ.
    if joins_start:
        points[0] = tuple(p - d * half for p, d in zip(points[0], directions[0]))
    if joins_end:
        points[-1] = tuple(p + d * half for p, d in zip(points[-1], directions[-1]))
    sides = [((x + u * half, z + v * half), (x - u * half, z - v * half))
             for (x, z), (u, v) in zip(points, offsets)]
    if ramps:
        # Keep the approach breaks on a straight road as well as a curve.
        length = stations[-1]
        cut = min(45.0, length / 2)
        split = sorted({*stations, cut, length - cut})
        if len(split) != len(stations):
            sides = np.asarray(sides)
            sides = np.stack([np.interp(split, stations, side) for side in sides.reshape(-1, 4).T],
                             axis=1).reshape(-1, 2, 2).tolist()
            stations = split
    faces, distances = [], []
    for ((left, right), (next_left, next_right)), (a, b) in zip(pairwise(sides), pairwise(stations)):
        faces.extend(((left, right, next_left), (right, next_right, next_left)))
        distances.extend(((a, a, b), (a, b, b)))
    return faces, distances


def _mesh_arrays(xz, y, step, style, secondary=None):
    # MeshData is float32. Reject zero-area slivers in that representation.
    local = (xz * step).astype(np.float32)
    signed = _cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    valid = signed != 0
    if not valid.any():
        return None
    local, y = local[valid], y[valid]
    positions = np.stack((local[..., 0], y, local[..., 1]), axis=-1).astype(np.float32)
    flip = signed[valid] > 0
    positions[flip] = positions[flip][:, [0, 2, 1]]
    norm = np.cross(positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0])
    norm /= np.linalg.norm(norm, axis=1)[:, None]
    if style:
        if secondary is None:
            colors = np.broadcast_to(np.float32(ATLAS_MAIN), (len(positions), 3))
        else:
            colors = np.where(secondary[valid, None], ATLAS_STREETS, ATLAS_MAIN).astype(np.float32)
    else:
        colors = np.where(secondary[valid, None], GRAVEL, ASPHALT).astype(np.float32)
    return positions.reshape(-1, 3), np.repeat(norm, 3, axis=0), np.repeat(colors, 3, axis=0)

class StreetMap:
    """Supply node-local x/z and absolute y for terrain levels MIN_LEVEL and up.

    Pass StreetSurface.grade_offset to extend its approach grades into L2.
    At broader levels the signed grade is read directly from the packed edge.
    """

    def __init__(self, terrain, graph, *, grade_offset=None):
        self.terrain = terrain
        self.graph = graph
        self.grade_offset = grade_offset
        self._profile = lru_cache(maxsize=256)(self._get_profile)
        self._node = lru_cache(maxsize=8192)(self._get_node)
        # Leave finished node meshes to the streamer's own residency budget.
        # Do not keep giant edges or an island-wide cache of projected ribbons.
        self._small_strip = lru_cache(maxsize=2048)(self._build_small_strip)

    def _get_profile(self, i):
        profile = self.graph.profiles[i]
        return profile["width_m"], profile["osm"].get("surface"), _layer(profile)

    def _get_node(self, key):
        node = self.graph.nodes[key]
        return tuple(node["xz"]), len(node["mouths"]) > 1

    def _legacy_edges(self, bounds, level):
        for ref in self.graph.query(bounds, level):
            edge = self.graph.edge(ref)
            width, surface, layer = self._profile(edge["profile"])
            start, joins_start = self._node(edge["a"])
            end, joins_end = self._node(edge["b"])
            yield ref, (start, *edge["knots"], end), width, surface, layer, joins_start, joins_end

    @staticmethod
    def _build_small_strip(points, *args):
        return _strip(points, *args)

    def _ribbons(self, edges, origin, step, style, ramps, near_rim):
        strips, grades, surfaces = [], [], []
        for ref, points, width, surface, layer, joins_start, joins_end in edges:
            minor = width < MAIN_WIDTH
            visual_width = (0.9 if minor else 1.7) * style
            half = max(width, visual_width) / 2
            tolerance = half / 4 if visual_width else min(2.0, half / 4)
            args = (half, tolerance, joins_start, joins_end, ramps)
            if len(points) <= 8 and not visual_width:
                knots = tuple(map(tuple, points))
                faces, stations = self._small_strip(knots, *args)
            else:
                faces, stations = _strip(points, *args)
            if not faces:
                continue
            gravel = not visual_width and surface in UNPAVED
            bias = CLEARANCE - (0.002 if gravel and not near_rim else 0)
            if ramps:
                offsets = self.grade_offset(ref, np.asarray(stations), stations[-1][-1])
                grades.extend(offsets + bias)
            else:
                grade = layer * STRUCTURE_HEIGHT + bias
                grades.extend([(grade, grade, grade)] * len(faces))
            strips.extend(faces)
            surfaces.extend([minor if style else gravel] * len(faces))
        if not strips:
            return None
        triangles = (np.asarray(strips) - origin) / step
        keep = ((triangles.max(axis=1) > 0) & (triangles.min(axis=1) < N)).all(axis=1)
        if not keep.any():
            return None
        triangles = triangles[keep]
        # An alignment can double back. Remove collapsed triangles before GEOS.
        keep_area = _cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) != 0
        return triangles[keep_area], np.asarray(grades)[keep][keep_area], np.asarray(surfaces)[keep][keep_area]

    def _node_triangles(self, ribbons, origin, step, heights, style, near_rim):
        triangles, grade, secondary = ribbons
        xz, y, rows = _drape(triangles, heights)
        if near_rim:
            xz, y, rows = _near_rim(xz, y, rows, origin, step, self.terrain)
        grade = grade[rows]
        y += grade[:, :1]
        varying = np.ptp(grade, axis=1) > 0
        if varying.any():
            a, b, c = np.moveaxis(triangles[rows[varying]], 1, 0)
            delta = xz[varying] - a[:, None]
            den = _cross(b - a, c - a)[:, None]
            u = _cross(delta, (c - a)[:, None]) / den
            v = _cross((b - a)[:, None], delta) / den
            ga, gb, gc = grade[varying].T
            y[varying] += u * (gb - ga)[:, None] + v * (gc - ga)[:, None]
        if style:
            y = np.where(grade[:, :1] >= CLEARANCE, np.maximum(y, WATER_Y + CLEARANCE), y)
        return _mesh_arrays(xz, y, step, style, secondary[rows])

    def mesh(self, level, a, b, *, style=0):
        """Return the carriageways in this terrain square, or None for an empty square."""
        if level < MIN_LEVEL:
            raise ValueError(f"StreetMap starts at terrain level {MIN_LEVEL}")
        x, z, side = self.terrain.node_box(level, a, b)
        origin = np.array([x, z])
        halo = max(2 * REACH, 2.8 * style)
        near_rim = level == MIN_LEVEL and style == 0
        ramps = self.grade_offset is not None and near_rim
        bounds = (x - halo, z - halo, x + side + halo, z + side + halo)
        query_level = max(level, COUNTRY_LEVEL) if style >= COUNTRY_SCALE else level
        edges = getattr(self.graph, "map_edges", self._legacy_edges)(bounds, query_level)
        step = side / N
        chunks = iter(batched(edges, 256))
        first = next(chunks, ())
        if not first:
            return None
        heights = self._ground_grid(x, z, side)
        parts = []
        batches = chain((first,), chunks)
        if style >= COUNTRY_SCALE:
            resolution = _atlas_resolution(side, style)
            masks = _paint_atlas(chain.from_iterable(batches), resolution, x, z, side, style)
            xz, y = _drape_atlas(masks, heights, resolution)
            part = _mesh_arrays(xz, y, step, style)
            if part is not None:
                parts.append(part)
        else:
            for batch in batches:
                ribbons = self._ribbons(batch, origin, step, style, ramps, near_rim)
                if ribbons is None:
                    continue
                part = self._node_triangles(ribbons, origin, step, heights, style, near_rim)
                if part is not None:
                    parts.append(part)
        if not parts:
            return None
        positions, normals, colors = (np.concatenate(arrays) for arrays in zip(*parts))
        return MeshData(positions, normals, colors, np.arange(len(positions), dtype=np.uint32))

    def _ground_grid(self, x, z, side):
        # Terrain.mesh clamps its interior grid to the pack's selected window
        # at the outer rim. Its public height query returns zero outside instead.
        terrain = self.terrain
        mip = terrain.mip(side)
        pitch = terrain.step * (1 << mip)
        axis = np.arange(N + 1) * (side / N)
        u, v = (x + axis - terrain.ox) / pitch, (z + axis - terrain.oz) / pitch
        margin = min(side / N, APRON) / pitch
        rows, cols = terrain.store.dims(mip)
        r0, c0 = max(0, floor(v[0] - margin)), max(0, floor(u[0] - margin))
        r1, c1 = min(rows, ceil(v[-1] + margin) + 1), min(cols, ceil(u[-1] + margin) + 1)
        if r1 <= r0 or c1 <= c0:
            return np.zeros((N + 1, N + 1))
        window = terrain.store.window(mip, r0, c0, r1, c1).astype(np.float32) / 10.0
        return _bilinear(window, v - r0, u - c0)
