"""Generate the streamed road top from the physical axes and shared street profiles."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from math import atan2, ceil, floor, pi, tan

import numpy as np
import shapely
from manifoldx.streaming import MeshData

from contravia.stream.street_section import REACH, Band, section

STEP = 4.0
GRADE_STEP = 20.0
CLEARANCE = 0.10
STRUCTURE_HEIGHT = 5.0
HEIGHT_TILE = 25.0
EPS = 1e-8


def _expand(bounds, distance):
    x, z, u, v = bounds
    return x - distance, z - distance, u + distance, v + distance


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _raised_pieces(triangles, heights, color, layer):
    """Attach the affine height correction to each nondegenerate footprint."""
    if not np.any(heights):
        return [(poly, color, layer, None) for poly in shapely.polygons(triangles)]
    delta = triangles[:, 1:] - triangles[:, :1]
    valid = abs(_cross(delta[:, 0], delta[:, 1])) > EPS
    dz = heights[valid, 1:] - heights[valid, :1]
    gradient = np.linalg.solve(delta[valid], dz[..., None])[..., 0]
    base = heights[valid, 0] - np.sum(gradient * triangles[valid, 0], axis=1)
    return [(poly, color, layer, (g, h))
            for poly, g, h in zip(shapely.polygons(triangles[valid]), gradient, base)]


class StreetSurface:
    """Supply node-local meshes and heights from one world-space road surface."""

    def __init__(self, terrain, graph):
        self.terrain = terrain
        self.graph = graph
        # The caches hold immutable results. functools serializes cache access, and
        # a concurrent miss can safely compute the same result twice.
        self._alignment = lru_cache(maxsize=1024)(graph.alignment)
        self._section = lru_cache(maxsize=1024)(lambda ref: section(graph.profile(ref)))
        self._node_layer = lru_cache(maxsize=1024)(self._make_node_layer)
        self._junction = lru_cache(maxsize=512)(self._make_junction)
        self._height_tile = lru_cache(maxsize=64)(self._build_height_tile)

    def _layer(self, ref):
        profile = self.graph.profile(ref)
        structure = profile["structure"]
        if structure == "none":
            return 0
        layer = profile["layer"]
        return max(1, layer) if structure == "bridge" else min(-1, layer)

    def _make_node_layer(self, node):
        layers = {self._layer(ref) for ref in self.graph.nodes[node]["mouths"]} - {0}
        # Carry the deck height to the tagged abutment. An underpass can cross
        # only a few metres past it, so the adjacent approach carries the ramp.
        return next(iter(layers)) if len(layers) == 1 else 0

    def _grade_ramp(self, ref, length):
        edge = self.graph.edge(ref)
        layer = self._layer(ref)
        start = (self._node_layer(edge["a"]) - layer) * STRUCTURE_HEIGHT
        end = (self._node_layer(edge["b"]) - layer) * STRUCTURE_HEIGHT
        ramp = min(length / 2 if start and end else length, 45.0)
        return start, end, ramp

    @staticmethod
    def _ramp_at(stations, length, grade):
        start, end, ramp = grade
        if start * end > 0 and length <= 2 * ramp:
            return start + stations / length * (end - start)
        return (start * np.maximum(0, 1 - stations / ramp)
                + end * np.maximum(0, 1 - (length - stations) / ramp))

    def _cut(self, ref):
        edge = self.graph.edge(ref)
        return self._junction(edge["a" if ref > 0 else "b"])[0].get(ref, 0.0)

    def _make_junction(self, node_id):
        """Allocate trim per mouth and join roads that share the same graph node."""
        node = self.graph.nodes[node_id]
        center = np.asarray(node["xz"])
        mouths = []
        for ref in node["mouths"]:
            curve = self._alignment(abs(ref))
            if curve.length <= EPS:
                continue
            _, tangent = curve.sample([0 if ref > 0 else curve.length])
            outward = tangent[0] if ref > 0 else -tangent[0]
            bands, color = self._section(abs(ref))
            mouths.append((atan2(outward[1], outward[0]), ref, bands, color))
        cuts, patches = {}, []
        if len(mouths) < 2:
            return cuts, tuple(patches)
        mouths.sort(key=lambda mouth: mouth[:2])
        layer = self._node_layer(node_id)
        ends = []
        for i, (angle, ref, bands, color) in enumerate(mouths):
            before = (angle - mouths[i - 1][0]) % (2 * pi)
            after = (mouths[(i + 1) % len(mouths)][0] - angle) % (2 * pi)
            curve = self._alignment(abs(ref))
            width = max(abs(bands[0].left), bands[-1].right)
            gap = max(0.35, min(pi / 2, before, after))
            # Both ends together may consume at most 60% of a physical link.
            cut = min(curve.length * 0.30, REACH, width / tan(gap / 2))
            cuts[ref] = cut
            edge_end = cut if ref > 0 else curve.length - cut
            position, tangent = curve.sample([edge_end])
            normal = np.array([-tangent[0, 1], tangent[0, 0]])
            left = position[0] + normal * bands[0].left
            right = position[0] + normal * bands[-1].right
            if ref < 0:
                left, right = right, left
            grade = self._grade_ramp(ref, curve.length)
            rise = (self._layer(ref) - layer) * STRUCTURE_HEIGHT + self._ramp_at(edge_end, curve.length, grade)
            points = np.array([[center, left, right]])
            patches.extend(_raised_pieces(points, np.array([[0, rise, rise]]), color, layer))
            ends.append((angle, left, right, color, rise))
        for previous, following in pairwise(ends + ends[:1]):
            angle, _, right, color, rise = previous
            next_angle, left, _, _, next_rise = following
            gap = (next_angle - angle) % (2 * pi)
            # Keep both sides of a through road when its mouths are slightly
            # off-axis. A strict half-turn would pinch the side opposite a tee.
            if EPS < gap and (len(ends) == 2 or gap <= 1.25 * pi):
                points = np.array([[center, right, left]])
                patches.extend(_raised_pieces(points, np.array([[0, rise, next_rise]]), color, layer))
        return cuts, tuple(patches)

    def _ribbon(self, ref, bounds, detailed):
        """Sweep full station intervals before clipping, including the outermost bands."""
        curve = self._alignment(ref)
        if curve.length <= EPS:
            return []
        bands, road = self._section(ref)
        start, end = self._cut(ref), curve.length - self._cut(-ref)
        reach = max(abs(bands[0].left), bands[-1].right)
        steps = []
        for a, b in curve.spans(_expand(bounds, reach + STEP)):
            a = max(start, floor(a / STEP) * STEP)
            b = min(end, ceil(b / STEP) * STEP)
            if a < b:
                if steps and steps[-1][1] >= a:
                    steps[-1] = (steps[-1][0], max(steps[-1][1], b))
                else:
                    steps.append((a, b))
        layer = self._layer(ref)
        result = []
        grade = self._grade_ramp(ref, curve.length)
        for a, b in steps:
            regular = curve.stations(STEP, a, b)
            anchors = (grade[2], curve.length - grade[2]) if grade[0] or grade[1] else ()
            stations = np.asarray(sorted(set(regular).union(s for s in anchors if a < s < b)))
            deck_rise = self._ramp_at(stations, curve.length, grade)
            points, tangents = curve.sample(stations)
            normal = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
            if not detailed:
                reduced = []
                for band in bands:
                    if not any(band.rise) and reduced and not any(reduced[-1].rise):
                        reduced[-1] = Band(reduced[-1].left, band.right, road)
                    else:
                        reduced.append(Band(band.left, band.right, road, band.rise))
                draw_bands = reduced
            else:
                draw_bands = bands
            faded = np.clip(np.minimum(stations - start, end - stations) / STEP, 0, 1)
            rows = np.arange(len(points) - 1)[:, None] + [0, 1, 1, 0]
            for band in draw_bands:
                sides = points[:, None] + normal[:, None] * np.asarray([band.left, band.right])[None, :, None]
                quads = sides[rows, [0, 0, 1, 1]]
                if not any(band.rise) and not np.any(deck_rise):
                    for i, quad in enumerate(shapely.polygons(quads)):
                        color = band.color
                        if band.marking and (stations[i] < start + STEP or stations[i + 1] > end - STEP
                                             or floor(stations[i] / STEP) % 2):
                            color = road
                        result.append((quad, color, layer, None))
                    continue
                # A nonplanar sweep has two affine patches. Keep their common
                # station edge at one height even as the tangent rotates.
                heights = deck_rise[rows] + faded[rows] * np.asarray(band.rise)[[0, 0, 1, 1]]
                for corners in ([0, 1, 2], [0, 2, 3]):
                    result.extend(_raised_pieces(quads[:, corners], heights[:, corners], band.color, layer))
        return result

    def _pieces(self, bounds, level, *, detailed=True):
        refs = self.graph.query(_expand(bounds, REACH * 2), level)
        patches = []
        nodes = set()
        for ref in refs:
            edge = self.graph.edge(ref)
            nodes.update((edge["a"], edge["b"]))
            patches.extend(self._ribbon(ref, bounds, detailed=detailed and level == 0))
        for node in sorted(nodes):
            x, z = self.graph.nodes[node]["xz"]
            x0, z0, x1, z1 = _expand(bounds, REACH * 2)
            if x0 <= x <= x1 and z0 <= z <= z1:
                patches.extend(self._junction(node)[1])
        return patches

    def scatter_clear(self, xz, y, radius, height):
        """Return the placements whose footprint and low profile clear the local streets."""
        keep = np.ones(len(xz), dtype=bool)
        if not len(xz):
            return keep
        bounds = (*xz.min(axis=0), *xz.max(axis=0))
        pieces = self._pieces(_expand(bounds, np.max(radius)), level=0, detailed=False)
        if not pieces:
            return keep
        shapes = shapely.make_valid(np.asarray([piece[0] for piece in pieces]))
        points = shapely.points(xz)
        plant, patch = shapely.STRtree(shapes).query(points, predicate="dwithin", distance=radius)
        if not len(plant):
            return keep

        # On the verge, sample at the road edge reached by the footprint.
        lines = shapely.shortest_line(points[plant], shapes[patch])
        contact = shapely.get_coordinates(shapely.get_point(lines, 1))
        cells = np.floor(contact / GRADE_STEP).astype(int)
        road_y = self._grade(contact[:, None], cells)[:, 0]
        offsets = np.asarray([
            (*rise[0], rise[1] + layer * STRUCTURE_HEIGHT) if rise is not None
            else (0, 0, layer * STRUCTURE_HEIGHT)
            for _, _, layer, rise in pieces
        ])[patch]
        road_y += np.sum(contact * offsets[:, :2], axis=1) + offsets[:, 2]
        hit = (road_y >= y[plant] - 0.30) & (road_y <= y[plant] + np.broadcast_to(height, y.shape)[plant])
        keep[plant[hit]] = False
        return keep

    def _triangles(self, bounds, level):
        """Assign same-grade overlaps once, then cut on the shared terrain planes."""
        pieces = self._pieces(bounds, level)
        if not pieces:
            return np.empty((0, 3, 3)), np.empty((0, 3))
        geometries = np.asarray([piece[0] for piece in pieces])
        geometries = shapely.make_valid(geometries)
        geometries = shapely.intersection(geometries, shapely.box(*bounds))
        layers = np.asarray([piece[2] for piece in pieces])
        left, right = shapely.STRtree(geometries).query(geometries, predicate="intersects")
        keep = (left > right) & (layers[left] == layers[right])
        left, right = left[keep], right[keep]
        # Adjacent strips share their exact boundary. Only subtract intersections
        # of interiors, including a tight inner bend folded over itself.
        meet = shapely.relate_pattern(geometries[left], geometries[right], "2********")
        overlaps = defaultdict(list)
        for i, j in zip(left[meet], right[meet]):
            overlaps[i].append(j)
        for i, previous in overlaps.items():
            geometries[i] = geometries[i].difference(shapely.union_all(geometries[previous]))

        geometries, owners = _parts(geometries, np.arange(len(geometries)))
        if not len(geometries):
            return np.empty((0, 3, 3)), np.empty((0, 3))
        geometries, cells, owners = _grade_parts(geometries, owners)
        parts, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(geometries), return_index=True)
        if not len(parts):
            return np.empty((0, 3, 3)), np.empty((0, 3))
        xz = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3]
        valid = abs(_cross(xz[:, 1] - xz[:, 0], xz[:, 2] - xz[:, 0])) > EPS
        xz, parents = xz[valid], parents[valid]
        if not len(xz):
            return np.empty((0, 3, 3)), np.empty((0, 3))
        owners = owners[parents]
        y = self._grade(xz, cells[parents]) + layers[owners, None] * STRUCTURE_HEIGHT
        rises = np.asarray([(*piece[3][0], piece[3][1]) if piece[3] is not None else (0, 0, 0) for piece in pieces])
        y += np.sum(xz * rises[owners, None, :2], axis=-1) + rises[owners, None, 2]
        colors = np.asarray([piece[1] for piece in pieces])
        return np.stack((xz[..., 0], y, xz[..., 1]), axis=-1), colors[owners]

    def _grade(self, xz, cells):
        # Split the grid on u+v=1. Each generated triangle stays on one plane of
        # this common field, including triangles clipped at a cell/LOD boundary.
        offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        unique, index = np.unique((cells[:, None] + offsets).reshape(-1, 2), axis=0, return_inverse=True)
        samples = np.empty(len(unique))
        # Sample in compact windows even when a coarse LOD cell spans a province.
        groups = np.floor_divide(unique, 32)
        order = np.lexsort((groups[:, 1], groups[:, 0]))
        boundaries = np.flatnonzero(np.any(np.diff(groups[order], axis=0), axis=1)) + 1
        for group in np.split(order, boundaries):
            points = unique[group] * GRADE_STEP
            samples[group] = self.terrain.height(points[:, 0], points[:, 1])
        a, b, c, d = samples[index].reshape(-1, 4).T[:, :, None]
        u, v = np.moveaxis(xz / GRADE_STEP - cells[:, None], -1, 0)
        return np.where(u + v <= 1, a + u * (b - a) + v * (c - a),
                        d + (1 - u) * (c - d) + (1 - v) * (b - d)) + CLEARANCE

    def mesh(self, level, a, b):
        """Return triangles with node-local x/z and absolute y."""
        x, z, side = self.terrain.node_box(level, a, b)
        triangles, colors = self._triangles((x, z, x + side, z + side), level)
        if not len(triangles):
            return None
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        flip = normals[:, 1] < 0
        triangles[flip] = triangles[flip][:, [0, 2, 1]]
        normals[flip] *= -1
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        positions = (triangles - [x, 0, z]).reshape(-1, 3).astype(np.float32)
        return MeshData(positions, np.repeat(normals, 3, axis=0).astype(np.float32),
                        np.repeat(colors, 3, axis=0).astype(np.float32),
                        np.arange(len(positions), dtype=np.uint32))

    def grade_offset(self, ref, stations, length):
        """Return the edge's vertical offset at original-direction stations.

        The caller supplies the alignment length. Only local graph metadata is
        needed, so this also works with a different terrain sampling level.
        """
        stations = np.asarray(stations, dtype=float)
        if length <= EPS:
            layer = self._node_layer(self.graph.edge(ref)["a"])
            return np.full(stations.shape, layer * STRUCTURE_HEIGHT)
        grade = self._grade_ramp(ref, length)
        return self._layer(ref) * STRUCTURE_HEIGHT + self._ramp_at(stations, length, grade)

    def route_height(self, ref, stations, positions):
        """Return the centreline grade at original-direction stations and world x/z.

        This samples the edge's grade and shared approach ramp directly. Route
        lines need no kerb, median, or crossing-polygon height corrections.
        """
        stations = np.asarray(stations, dtype=float)
        positions = np.asarray(positions, dtype=float)
        if not len(stations):
            return np.empty(0)
        cells = np.floor(positions / GRADE_STEP).astype(int)
        y = self._grade(positions[:, None, :], cells)[:, 0]
        return y + self.grade_offset(ref, stations, self._alignment(abs(ref)).length)

    def _build_height_tile(self, a, b):
        x, z = a * HEIGHT_TILE, b * HEIGHT_TILE
        return self._triangles((x, z, x + HEIGHT_TILE, z + HEIGHT_TILE), 0)[0]

    def height(self, x, z, near=None):
        """Sample the rendered top, preferring the closest deck to a vertical hint."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
        hints = None if near is None else np.broadcast_to(near, x.shape)
        result = np.empty(x.shape, dtype=float)
        misses = np.ones(x.shape, dtype=bool)
        for i in np.ndindex(x.shape):
            p = np.array([x[i], z[i]])
            if not np.all(np.isfinite(p)):
                continue
            a, b = np.floor(p / HEIGHT_TILE).astype(int)
            heights = _hits(self._height_tile(a, b), p)
            # At a tile edge, an outer road boundary can belong only to the
            # preceding tile. Check it if the primary tile has no triangle.
            if not len(heights):
                xs = (a, a - 1) if p[0] == a * HEIGHT_TILE else (a,)
                zs = (b, b - 1) if p[1] == b * HEIGHT_TILE else (b,)
                heights = np.concatenate([_hits(self._height_tile(u, v), p) for u in xs for v in zs])
            if len(heights):
                hint = hints[i] if hints is not None else np.inf
                result[i] = heights[np.argmin(np.abs(heights - hint))] if np.isfinite(hint) else max(heights)
                misses[i] = False
        if np.any(misses):
            hint = None if hints is None else hints[misses]
            result[misses] = self.terrain.height(x[misses], z[misses], near=hint)
        return result.item() if result.ndim == 0 else result



def _parts(geometries, owners):
    # A repaired or clipped polygon can split or have line-only contacts.
    for _ in range(2):
        geometries, indexes = shapely.get_parts(geometries, return_index=True)
        owners = owners[indexes]
    keep = (shapely.get_type_id(geometries) == shapely.GeometryType.POLYGON) & (shapely.area(geometries) > EPS)
    return geometries[keep], owners[keep]


def _grade_parts(polygons, owners):
    grid = GRADE_STEP
    bounds = shapely.bounds(polygons) / grid
    lower = np.floor(bounds[:, :2]).astype(int)
    upper = np.ceil(bounds[:, 2:]).astype(int)
    cells, indexes = [], []
    for i, ((a, b), (u, v)) in enumerate(zip(lower, upper)):
        for x in range(a, u):
            for z in range(b, v):
                cells.append((x, z))
                indexes.append(i)
    cells, indexes = np.asarray(cells), np.asarray(indexes)
    corners = np.array([[[1, 0], [0, 1], [0, 0]], [[1, 0], [0, 1], [1, 1]]])
    planes = shapely.polygons(((cells[:, None, None] + corners) * grid).reshape(-1, 3, 2))
    parts = shapely.intersection(polygons[np.repeat(indexes, 2)], planes)
    parts, fragments = _parts(parts, np.arange(len(parts)))
    return parts, cells[fragments // 2], owners[indexes[fragments // 2]]


def _hits(triangles, point):
    if not len(triangles):
        return np.empty(0)
    xz = triangles[..., [0, 2]]
    p, q, r = np.moveaxis(xz, 1, 0)
    area = _cross(q - p, r - p)
    u = _cross(point - p, r - p) / area
    v = _cross(q - p, point - p) / area
    inside = (u >= -EPS) & (v >= -EPS) & (u + v <= 1 + EPS)
    a, b, c = triangles[inside, :, 1].T
    return a + u[inside] * (b - a) + v[inside] * (c - a)
