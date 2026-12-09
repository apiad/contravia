"""Generate the streamed road top from the physical axes and shared street profiles."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from math import atan2, ceil, floor, isfinite, pi, tan
from threading import Event, Lock, Thread

import numpy as np
import shapely
from manifoldx.resources import DETAIL_ASPHALT
from manifoldx.streaming import MeshData

from contravia.stream import sidewalk_profile, sidewalks
from contravia.stream.blocks import BlockFaces
from contravia.stream.street_section import (
    ASPHALT,
    FLOOR,
    KERB,
    MEDIAN,
    PAVEMENT,
    REACH,
    Band,
    packed_section,
    section,
)
from contravia.stream.street_section import SURFACE_STEP as STEP
from contravia.stream.structures import Structures, clip_sections

GRADE_STEP = 20.0
CLEARANCE = 0.10
# The engine's surface patterns: asphalt wears its detail shader, and a pavement
# takes the worn slab pattern the old city draws (contravia.rules.roads.WALK_PATTERN).
PAVEMENT_SURFACE = 9
STRUCTURE_HEIGHT = 5.0
TUNNEL_DEPTH = 8.5
HEIGHT_TILE = 25.0
EPS = 1e-8


def _layer_height(layer):
    return np.where(np.asarray(layer) < 0, np.asarray(layer) * TUNNEL_DEPTH,
                    np.asarray(layer) * STRUCTURE_HEIGHT)


def _expand(bounds, distance):
    x, z, u, v = bounds
    return x - distance, z - distance, u + distance, v + distance


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def surface_ids(colors):
    """Return the engine surface pattern of each triangle from its cross-section colour."""
    colors = np.asarray(colors)
    ids = np.zeros(len(colors), np.int32)
    ids[np.all(colors == np.asarray(ASPHALT), axis=1)] = DETAIL_ASPHALT
    ids[np.all(colors == np.asarray(PAVEMENT), axis=1)] = PAVEMENT_SURFACE
    return ids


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


class NearbyWarmup:
    """Prepare nearby cached tiles with at most one outstanding build."""

    def __init__(self, tile, size, name):
        self._tile = tile
        self._size = size
        self._requested = None
        self._ready = None
        self._stop = Event()
        self._worker = Thread(target=self._run, name=name, daemon=True)
        self._worker.start()

    def _run(self):
        previous = None
        while not self._stop.is_set():
            key = self._requested
            if key is None or key == previous:
                self._stop.wait(0.005)
                continue
            try:
                result = self._tile(*key)
            except Exception as exc:
                result = exc
            self._ready = key, result
            previous = key

    def focus(self, x, z):
        key = floor(x / self._size), floor(z / self._size)
        self._requested = key
        ready = self._ready
        if ready is not None and ready[0] == key:
            if isinstance(ready[1], Exception):
                raise ready[1]
            return ready[1]
        return None

    def close(self):
        """Join any active build before the terrain and graph are unmapped."""
        self._stop.set()
        self._worker.join()


class StreetContact:
    """Resolve contact using the supplied triangle and terrain lookups."""

    def _road_height(self, x, z, hint):
        if not (isfinite(x) and isfinite(z)):
            return None
        a, b = floor(x / HEIGHT_TILE), floor(z / HEIGHT_TILE)
        point = (x, z)
        heights = self._height_tile(a, b).hits(point)
        # A road boundary at a tile edge can belong only to the preceding tile.
        on_x = x == a * HEIGHT_TILE
        on_z = z == b * HEIGHT_TILE
        if not len(heights) and (on_x or on_z):
            xs = (a, a - 1) if on_x else (a,)
            zs = (b, b - 1) if on_z else (b,)
            heights = np.concatenate([self._height_tile(u, v).hits(point)
                                      for u in xs for v in zs if (u, v) != (a, b)])
        if not len(heights):
            return None
        if hint is not None and isfinite(hint):
            return heights[np.argmin(np.abs(heights - hint))]
        return heights.max()

    def _contact_height(self, x, z, hint):
        y = self._road_height(x, z, hint)
        if y is None or hint is None or not isfinite(hint) or hint - y <= 0.5:
            return y
        # A wheel on the bank can extend over a cut several metres below it.
        # Keep an upper wheel on the bank only while its hint is at bank
        # height. A body corner inside the opening can be nearer the upper
        # terrain even while it is completely below it.
        ground = np.asarray(self.terrain.height(np.array([x]), np.array([z]))).item()
        if ground - y > 1.0 and hint >= ground - CLEARANCE:
            return ground
        return y

    def height(self, x, z, near=None):
        """Sample the rendered top, preferring the closest deck to a vertical hint."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
        hints = None if near is None else np.broadcast_to(near, x.shape)
        if not x.ndim:
            y = self._contact_height(x.item(), z.item(), None if hints is None else hints.item())
            if y is not None:
                return float(y)
            fallback = self.terrain.height(x.reshape(1), z.reshape(1),
                                           near=None if hints is None else hints.reshape(1))
            return np.asarray(fallback).item()
        shape = x.shape
        x, z = x.ravel(), z.ravel()
        hints = np.full(len(x), np.nan) if hints is None else hints.ravel()
        result = np.full(len(x), np.nan)
        tiles = defaultdict(list)
        for i, (px, pz) in enumerate(zip(x, z)):
            if isfinite(px) and isfinite(pz):
                tiles[floor(px / HEIGHT_TILE), floor(pz / HEIGHT_TILE)].append(i)
        for (a, b), indices in tiles.items():
            tile = self._height_tile(a, b)
            for start in range(0, len(indices), 128):
                batch = indices[start:start + 128]
                points = np.column_stack((x[batch], z[batch]))
                result[batch] = tile.closest(points, hints[batch])

        misses = np.isnan(result)
        seams = (i for i in np.flatnonzero(misses) if x[i] % HEIGHT_TILE == 0 or z[i] % HEIGHT_TILE == 0)
        for i in seams:
            sample = self._road_height(x[i], z[i], hints[i])
            if sample is not None:
                result[i] = sample
                misses[i] = False
        upper = np.isfinite(hints) & (hints - result > 0.5)
        if np.any(upper):
            indices = np.flatnonzero(upper)
            ground = self.terrain.height(x[indices], z[indices])
            keep = (ground - result[indices] > 1.0) & (hints[indices] >= ground - CLEARANCE)
            result[indices[keep]] = ground[keep]
        if np.any(misses):
            hint = None if near is None else hints[misses]
            result[misses] = self.terrain.height(x[misses], z[misses], near=hint)
        return result.reshape(shape)


class StreetSurface(StreetContact):
    """Supply node-local meshes and heights from one world-space road surface."""

    def __init__(self, terrain, graph):
        self.terrain = terrain
        self.graph = graph
        # The caches hold immutable results. functools serializes cache access, and
        # a concurrent miss can safely compute the same result twice.
        self._edge = lru_cache(maxsize=1024)(graph.edge)
        self._layer = lru_cache(maxsize=1024)(self._layer)
        self._grade_ramp = lru_cache(maxsize=1024)(self._grade_ramp)
        self._alignment = lru_cache(maxsize=1024)(graph.alignment)
        self._packed = bool(getattr(graph, "road_rules", 0))
        read_section = packed_section if self._packed else section
        self._section = lru_cache(maxsize=1024)(lambda ref: read_section(graph.profile(ref)))
        self._node_layer = lru_cache(maxsize=1024)(self._make_node_layer)
        self._junction = lru_cache(maxsize=512)(self._make_junction)
        self._height_tile = lru_cache(maxsize=64)(self._build_height_tile)
        self._walk_profiles = graph.sidewalk_profiles() if self._packed else b""
        self._cached_top = lru_cache(maxsize=64)(self._build_top)
        self._top_locks = tuple(Lock() for _ in range(32))
        self._blocks = BlockFaces(self)
        self.block_floor = lru_cache(maxsize=128)(self.block_floor)
        self.floor_style = lru_cache(maxsize=128)(self.floor_style)
        self.structures = Structures(self)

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
        edge = self._edge(abs(ref))
        layer = self._layer(ref)
        start = _layer_height(self._node_layer(edge["a"])) - _layer_height(layer)
        end = _layer_height(self._node_layer(edge["b"])) - _layer_height(layer)
        ramp = min(length / 2 if start and end else length, 60.0 if layer == 0 and min(start, end) < 0 else 45.0)
        return start, end, ramp

    @staticmethod
    def _ramp_anchors(length, grade):
        start, end, ramp = grade
        throat = min(8.0, ramp * 0.25)
        return (throat if start < 0 else 0.0, ramp, length - ramp,
                length - throat if end < 0 else length)

    @staticmethod
    def _ramp_at(stations, length, grade):
        start, end, ramp = grade
        if start * end > 0 and length <= 2 * ramp:
            return start + stations / length * (end - start)
        a, _, _, b = StreetSurface._ramp_anchors(length, grade)
        return (start * np.clip((ramp - stations) / (ramp - a), 0, 1)
                + end * np.clip((stations - (length - ramp)) / (ramp - length + b), 0, 1))

    def _cut(self, ref):
        edge = self._edge(abs(ref))
        return self._junction(edge["a" if ref > 0 else "b"])[0].get(ref, 0.0)

    def _packed_junction(self, node_id, junction):
        if junction is None:
            return {}, ()
        layer = self._node_layer(node_id)
        cuts, rises = {}, {0: 0.0}
        for ref, cut, station, length, _, _ in junction["mouths"]:
            cuts[ref] = cut
            grade = self._grade_ramp(ref, length)
            rises[ref] = (_layer_height(self._layer(ref)) - _layer_height(layer)
                          + self._ramp_at(station, length, grade))
        patches = []
        for ref, corners in junction["triangles"]:
            points, mouths = zip(*corners)
            _, color = self._section(abs(ref))
            patches.extend(_raised_pieces(np.asarray([points]),
                                          np.asarray([[rises[mouth] for mouth in mouths]]), color, layer))
        return cuts, tuple(patches)

    def _make_junction(self, node_id):
        """Allocate trim per mouth and join roads that share the same graph node."""
        node = self.graph.nodes[node_id]
        if self._packed:
            return self._packed_junction(node_id, node.get("junction"))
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
            rise = (_layer_height(self._layer(ref)) - _layer_height(layer)) + self._ramp_at(edge_end, curve.length, grade)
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

    def _sidewalk_sides(self, ref):
        edge = self._edge(ref)
        profile = self.graph.profile(ref)
        if (self._layer(ref) or profile.get("layer", 0)
                or self._node_layer(edge["a"]) or self._node_layer(edge["b"])):
            return False, False
        selection = self._walk_profiles[ref - 1]
        return bool(selection & sidewalk_profile.LEFT and selection & sidewalk_profile.URBAN), bool(
            selection & sidewalk_profile.RIGHT and selection & sidewalk_profile.URBAN)

    def _sidewalk_corners(self, nodes):
        """Join eligible mouth endpoints along the normalized exterior ring."""
        owners = {self.graph.nodes[node].get("compound_owner", node) for node in nodes}
        for node in sorted(owners):
            record = self.graph.nodes[node]
            compound = record.get("compound")
            if compound:
                mouths = [(self.graph.nodes[ident], ref) for ident, ref in compound["external_mouths"]]
                rings = compound["boundaries"]
            else:
                junction = record.get("junction")
                if not junction or "compound_owner" in record:
                    continue
                mouths = [(record, ref) for ref in record["mouths"]]
                rings = junction["boundaries"]
            if any(self._layer(ref) for _, ref in mouths):
                continue
            endpoints = []
            for mouth, ref in mouths:
                left, right = self._sidewalk_sides(abs(ref))
                if ref < 0:
                    left, right = right, left
                for row in mouth["junction"]["mouths"]:
                    if row[0] == ref:
                        endpoints.extend([(ref, row[4], left), (ref, row[5], right)])
            for exterior, *_ in rings:
                yield from sidewalks.corner_arcs(exterior, endpoints)

    def _ribbon(self, ref, bounds, detailed, *, ramp_shoulders=None, sidewalk_edges=None):
        """Sweep full station intervals before clipping, including the outermost bands."""
        curve = self._alignment(ref)
        if curve.length <= EPS:
            return []
        bands, road = self._section(ref)
        reach = max(abs(bands[0].left), bands[-1].right)
        spans = curve.spans(_expand(bounds, reach + STEP))
        if not spans:
            return []
        start, end = self._cut(ref), curve.length - self._cut(-ref)
        steps = []
        for a, b in spans:
            a = max(start, floor(a / STEP) * STEP)
            b = min(end, ceil(b / STEP) * STEP)
            if a < b:
                if steps and steps[-1][1] >= a:
                    steps[-1] = (steps[-1][0], max(steps[-1][1], b))
                else:
                    steps.append((a, b))
        layer = self._layer(ref)
        result = []
        walk_sides = self._sidewalk_sides(abs(ref)) if sidewalk_edges is not None else (False, False)
        profile = self.structures.profile(ref) if layer else None
        grade = self._grade_ramp(ref, curve.length)
        # Decks and their ramps keep the detailed section's boundary vertices
        # at every LOD so that a neighbor can share each edge.
        merge_bands = not layer and not any(grade[:2])
        split_shoulders = ramp_shoulders is not None and (grade[0] or grade[1])
        half_width = self.graph.profile(ref)["width_m"] / 2 if split_shoulders else 0

        def shoulder(band):
            return split_shoulders and (band.right <= -half_width + EPS or band.left >= half_width - EPS)

        for a, b in steps:
            regular = curve.stations(STEP, a, b)
            anchors = self._ramp_anchors(curve.length, grade) if grade[0] or grade[1] else ()
            stations = np.asarray(sorted(set(regular).union(s for s in anchors if a < s < b)))
            deck_rise = self._ramp_at(stations, curve.length, grade)
            if profile is not None:
                deck_rise += np.interp(stations, profile.stations, profile.correction)
            points, tangents = curve.sample(stations)
            normal = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
            for eligible, offset in zip(walk_sides, (bands[0].left, bands[-1].right)):
                if eligible:
                    sidewalk_edges.append(shapely.LineString(points + offset * normal))
            if not detailed:
                reduced = []
                for band in bands:
                    if (merge_bands and not any(band.rise) and reduced and not any(reduced[-1].rise)
                            and shoulder(reduced[-1]) == shoulder(band)):
                        reduced[-1] = Band(reduced[-1].left, band.right, road)
                    else:
                        reduced.append(Band(band.left, band.right, road, band.rise))
                draw_bands = reduced
            else:
                draw_bands = bands
            faded = np.clip(np.minimum(stations - start, end - stations) / STEP, 0, 1)
            rows = np.arange(len(points) - 1)[:, None] + [0, 1, 1, 0]
            for band in draw_bands:
                patches = ramp_shoulders if shoulder(band) else result
                sides = points[:, None] + normal[:, None] * np.asarray([band.left, band.right])[None, :, None]
                quads = sides[rows, [0, 0, 1, 1]]
                if not any(band.rise) and not np.any(deck_rise):
                    for i, quad in enumerate(shapely.polygons(quads)):
                        color = band.color
                        if band.marking and (stations[i] < start + STEP or stations[i + 1] > end - STEP
                                             or floor(stations[i] / STEP) % 2):
                            color = road
                        patches.append((quad, color, layer, None))
                    continue
                # A nonplanar sweep has two affine patches. Keep their common
                # station edge at one height even as the tangent rotates.
                heights = deck_rise[rows] + faded[rows] * np.asarray(band.rise)[[0, 0, 1, 1]]
                for corners in ([0, 1, 2], [0, 2, 3]):
                    patches.extend(_raised_pieces(quads[:, corners], heights[:, corners], band.color, layer))
        return result

    def _pieces(self, bounds, level, *, detailed=True, sidewalk_edges=None, sidewalk_nodes=None,
                fill_pieces=None):
        refs = self.graph.query(_expand(bounds, REACH * 2), level)
        patches, ramp_shoulders = [], []
        nodes = set()
        for ref in refs:
            edge = self._edge(abs(ref))
            nodes.update((edge["a"], edge["b"]))
            mark = len(ramp_shoulders)
            ribbon = self._ribbon(ref, bounds, detailed=detailed and level == 0,
                                  ramp_shoulders=ramp_shoulders, sidewalk_edges=sidewalk_edges)
            if fill_pieces is not None and not self._layer(ref):
                fill_pieces.update(id(piece) for piece in ribbon if piece[3] is not None)
                fill_pieces.update(id(piece) for piece in ramp_shoulders[mark:] if piece[3] is not None)
            patches.extend(ribbon)
        for node in sorted(nodes):
            x, z = self.graph.nodes[node]["xz"]
            x0, z0, x1, z1 = _expand(bounds, REACH * 2)
            if x0 <= x <= x1 and z0 <= z <= z1:
                junction = self._junction(node)[1]
                if fill_pieces is not None and self._node_layer(node) > 0 and any(
                    not self._layer(ref) for ref in self.graph.nodes[node]["mouths"]
                ):
                    fill_pieces.update(id(piece) for piece in junction)
                patches.extend(junction)
        # A shoulder can overlap the adjacent bore's driving lane on a
        # skew approach. Let the carriageway retain its own grade.
        if sidewalk_nodes is not None:
            sidewalk_nodes.update(nodes)
        return patches + ramp_shoulders

    def scatter_clear(self, xz, y, radius, height):
        """Return the placements whose footprint and low profile clear the local streets."""
        keep = np.ones(len(xz), dtype=bool)
        if not len(xz):
            return keep
        bounds = (*xz.min(axis=0), *xz.max(axis=0))
        points = shapely.points(xz)
        opening = self.structures.opening(_expand(bounds, 0.001), 0)
        keep &= ~shapely.covers(opening, points)
        pieces = self._pieces(_expand(bounds, np.max(radius)), level=0, detailed=False)
        if not pieces:
            return keep
        shapes = shapely.make_valid(np.asarray([piece[0] for piece in pieces]))
        plant, patch = shapely.STRtree(shapes).query(points, predicate="dwithin", distance=radius)
        if not len(plant):
            return keep

        # On the verge, sample at the road edge reached by the footprint.
        lines = shapely.shortest_line(points[plant], shapes[patch])
        contact = shapely.get_coordinates(shapely.get_point(lines, 1))
        cells = np.floor(contact / GRADE_STEP).astype(int)
        road_y = self._grade(contact[:, None], cells)[:, 0]
        offsets = np.asarray([
            (*rise[0], rise[1] + _layer_height(layer)) if rise is not None
            else (0, 0, _layer_height(layer))
            for _, _, layer, rise in pieces
        ])[patch]
        road_y += np.sum(contact * offsets[:, :2], axis=1) + offsets[:, 2]
        hit = (road_y >= y[plant] - 0.30) & (road_y <= y[plant] + np.broadcast_to(height, y.shape)[plant])
        keep[plant[hit]] = False
        return keep

    def _triangles(self, bounds, level, *, contact=False, fill=None):
        """Assign same-grade overlaps once, then cut on the shared terrain planes."""
        fill_pieces = set() if fill is not None else None
        pieces = self._pieces(bounds, level, fill_pieces=fill_pieces)
        if not pieces:
            return np.empty((0, 3, 3)), np.empty((0, 3))
        # At a grade-separated fork a sidewalk may overlap the diverging lane.
        # Give the lane the shared area so its centre carries no kerb step.
        pieces.sort(key=lambda piece: bool(piece[2]) and piece[1] in (KERB, MEDIAN, PAVEMENT))
        geometries = np.asarray([piece[0] for piece in pieces])
        if contact:
            # Drop pieces outside the tile before repairing and clipping them.
            # Keep the renderer's order for same-grade overlap ownership.
            boxes = shapely.bounds(geometries)
            x, z, u, v = bounds
            keep = (boxes[:, 0] <= u) & (boxes[:, 1] <= v) & (boxes[:, 2] >= x) & (boxes[:, 3] >= z)
            geometries = geometries[keep]
            pieces = [pieces[i] for i in np.flatnonzero(keep)]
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
        grade = self._grade(xz, cells[parents])
        rises = np.asarray([(*piece[3][0], piece[3][1]) if piece[3] is not None else (0, 0, 0) for piece in pieces])
        elevation = (_layer_height(layers[owners, None])
                     + np.sum(xz * rises[owners, None, :2], axis=-1) + rises[owners, None, 2])
        y = grade + elevation
        if fill is not None:
            eligible = np.asarray([id(piece) in fill_pieces for piece in pieces])[owners]
            fill.extend((grade, elevation, eligible))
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

    def grade_at(self, points):
        """Evaluate the common terrain grade triangles at world positions."""
        return self._grade(points[:, None], np.floor(points / GRADE_STEP).astype(int))[:, 0]

    def _sidewalk_triangles(self, bounds):
        """Triangulate the curb and pavement on the same grade lattice as the road."""
        edges, nodes = [], set()
        pieces = self._pieces(_expand(bounds, sidewalks.HALO), 0, detailed=False,
                              sidewalk_edges=edges, sidewalk_nodes=nodes)
        footprints = [shape for shape, _, layer, _ in pieces if layer == 0]
        corners = list(self._sidewalk_corners(nodes)) if edges else []
        bands, road = sidewalks.bands(footprints, edges, corners, bounds)
        triangles, colors = [], []
        for shape, color in bands:
            parts, owners = _parts(np.asarray([shape]), np.arange(1))
            if not len(parts):
                continue
            parts, cells, _ = _grade_parts(parts, owners)
            faces, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
            xz = shapely.get_coordinates(faces).reshape(-1, 4, 2)[:, :3]
            valid = abs(_cross(xz[:, 1] - xz[:, 0], xz[:, 2] - xz[:, 0])) > EPS
            xz = xz[valid]
            if not len(xz):
                continue
            y = self._grade(xz, cells[parents[valid]])
            y += sidewalks.curb_rise(xz, road) if color == KERB else sidewalks.CURB_HEIGHT
            triangles.append(np.stack((xz[..., 0], y, xz[..., 1]), axis=-1))
            colors.extend([color] * len(xz))
        return (np.concatenate(triangles), np.asarray(colors)) if triangles else (None, None)

    @property
    def blocks(self) -> BlockFaces:
        """The cached block-face builder; its work belongs to a tile builder, never to a frame."""
        return self._blocks

    def _top(self, level, a, b):
        """Return the rendered road and sidewalk top, including oriented caps."""
        triangles, colors, _, caps, cap_colors = self._mesh_parts(level, a, b, True)
        if caps is not None:
            return np.concatenate((triangles, caps)), np.concatenate((colors, cap_colors))
        return triangles, colors

    def _mesh_parts(self, level, a, b, structures):
        """Share each rendered top even when the floor and street builders miss together."""
        with self._top_locks[hash((level, a, b)) % len(self._top_locks)]:
            return self._cached_top(level, a, b, structures)

    def _build_top(self, level, a, b, structures):
        x, z, side = self.terrain.node_box(level, a, b)
        bounds = (x, z, x + side, z + side)
        fill = [] if structures and self._packed else None
        triangles, colors = self._triangles(bounds, level, fill=fill)
        support = None
        asphalt = cap_colors = None
        if fill:
            embankment = self.structures.embankment(level, a, b)
            if embankment is None:
                from contravia.stream.structures import weld_fill_top

                support = self.structures.fill(bounds, triangles, *fill)
                if len(support):
                    support = weld_fill_top(support, triangles, None)
            else:
                _, support, caps = embankment
                triangles, colors, asphalt, cap_colors = _replace_supported_asphalt(triangles, colors, fill[-1], caps)
        if self._packed and level <= 1:
            pavement, paint = self._sidewalk_triangles((x, z, x + side, z + side))
            if pavement is not None:
                triangles = np.concatenate((triangles, pavement))
                colors = np.concatenate((colors, paint))
        return triangles, colors, support, asphalt, cap_colors

    def block_floor(self, level, a, b):
        """Return the tile-local block footprint clear of the rendered street top."""
        if level > 1:
            return shapely.Polygon()
        faces = self.blocks.at(level, a, b)
        if not faces:
            return shapely.Polygon()
        x, z, side = self.terrain.node_box(level, a, b)
        block = shapely.union_all([face.polygon for face in faces])
        block = block.intersection(shapely.box(x, z, x + side, z + side))
        triangles, _ = self._top(level, a, b)
        road = shapely.polygons(triangles[..., [0, 2]])
        road = road[shapely.relate_pattern(road, block, "2********")]
        floor = block.difference(shapely.union_all(road))
        return shapely.transform(floor, lambda xz: xz - [x, z])

    def floor_style(self, level, a, b):
        """Return the block floor's (colour, engine surface) for the buildings that stand on it.

        A block built over more than walks.DENSE of its land, or CENTRE_DENSE in the old centre, is one
        paved block in the old game; a park or a sparse block keeps the ground's own material.
        """
        floor = self.block_floor(level, a, b)
        folder = getattr(self.terrain, "folder", None)
        if floor.is_empty or folder is None or not (folder / "buildings.sqlite").is_file():
            return FLOOR, 0
        x, z, _ = self.terrain.node_box(level, a, b)
        block = shapely.transform(floor, lambda points: points + [x, z])
        from contravia.stream.building_store import BuildingStore
        from contravia.walks import CENTRE, CENTRE_DENSE, DENSE

        built, centre = 0.0, False
        with BuildingStore.discover(folder) as store:
            for building in store.around(block.bounds):
                centre = centre or any(name in CENTRE for name in (building.facade or {}).get("regions", ()))
                for polygon in building.polygons:
                    ring = np.asarray(polygon[0], dtype=float) * (1, -1) + building.origin
                    if len(ring) < 4:
                        continue
                    footprint = shapely.Polygon(ring)
                    if footprint.is_valid and block.intersects(footprint):
                        built += footprint.intersection(block).area
        share = built / block.area if block.area else 0.0
        if share >= (CENTRE_DENSE if centre else DENSE):
            return PAVEMENT, PAVEMENT_SURFACE
        return FLOOR, 0

    def mesh(self, level, a, b, *, structures=True):
        """Return triangles with node-local x/z and absolute y."""
        x, z, side = self.terrain.node_box(level, a, b)
        bounds = (x, z, x + side, z + side)
        triangles, colors, support, asphalt, cap_colors = self._mesh_parts(level, a, b, structures)
        triangles = triangles.copy()
        if not len(triangles) and not structures:
            return None
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        flip = normals[:, 1] < 0
        triangles[flip] = triangles[flip][:, [0, 2, 1]]
        normals[flip] *= -1
        if structures:
            from contravia.stream.rules.structures import CONCRETE_COLOR
            from contravia.stream.structures import portal_deck_seams

            shell, paint = clip_sections(self.structures, bounds, level, (a, b))
            seams = portal_deck_seams(self.structures, bounds, level, triangles)
            if len(seams):
                shell = np.concatenate((shell, seams))
                paint = np.concatenate((paint, np.broadcast_to(CONCRETE_COLOR, (len(seams), 3))))
            # Caps and retaining walls are faces of one oriented solid. An
            # almost collinear cap can change projected sign at float32
            # precision. Flipping it would reverse its edge against the wall.
            if asphalt is not None and len(asphalt):
                shell = np.concatenate((shell, asphalt))
                paint = np.concatenate((paint, cap_colors))
            if support is not None and len(support):
                from contravia.stream.rules.structures import FILL_COLOR

                shell = np.concatenate((shell, support))
                paint = np.concatenate((paint, np.broadcast_to(FILL_COLOR, (len(support), 3))))
            triangles = np.concatenate((triangles, shell))
            colors = np.concatenate((colors, paint))
            normals = np.concatenate((normals, np.cross(shell[:, 1] - shell[:, 0], shell[:, 2] - shell[:, 0])))
        if not len(triangles):
            return None
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 0
        if not valid.all():
            triangles, normals, colors, lengths = triangles[valid], normals[valid], colors[valid], lengths[valid]
        normals /= lengths[:, None]
        surfaces = surface_ids(colors)
        positions = (triangles - [x, 0, z]).reshape(-1, 3).astype(np.float32)
        return MeshData(positions, np.repeat(normals, 3, axis=0).astype(np.float32),
                        np.repeat(colors, 3, axis=0).astype(np.float32),
                        np.arange(len(positions), dtype=np.uint32),
                        surfaces=np.repeat(surfaces, 3))

    def portal_mesh(self, level, a, b, coarse, footprint):
        """Replace only the excavated corridor in a coarse physical-width mesh."""
        from contravia.stream.rules.structures import CONCRETE_COLOR
        from contravia.stream.structures import cut_ground, portal_deck_seams

        x, z, side = self.terrain.node_box(level, a, b)
        offset = np.array([x, 0, z])
        bounds = (x, z, x + side, z + side)
        parts = []
        if coarse is not None:
            local = shapely.transform(footprint, lambda points: points - [x, z])
            channels = dict(positions=coarse.positions, normals=coarse.normals, colors=coarse.colors,
                            surfaces=np.zeros(len(coarse.positions), np.int32))
            channels, faces = cut_ground(local, channels, coarse.indices)
            parts.append({name: values[faces.ravel()] for name, values in channels.items()})
        for shape in shapely.get_parts(footprint):
            if shape.geom_type != "Polygon" or shape.area == 0:
                continue
            triangles, colors = self._triangles(shape.bounds, 0)
            part = _portal_channels(triangles, colors, offset, upward=True)
            seams = portal_deck_seams(self.structures, shape.bounds, 0, triangles)
            if len(seams):
                channel = _portal_channels(seams, np.broadcast_to(CONCRETE_COLOR, (len(seams), 3)), offset)
                part = {name: np.concatenate((values, channel[name])) for name, values in part.items()}
            outside = shapely.transform(shapely.box(*shape.bounds).difference(shape),
                                        lambda points: points - [x, z])
            channels, faces = cut_ground(outside, part, np.arange(len(part["positions"])))
            parts.append({name: values[faces.ravel()] for name, values in channels.items()})
        shell, colors = clip_sections(self.structures, bounds, level, (a, b))
        parts.append(_portal_channels(shell, colors, offset))
        positions, normals, colors = (np.concatenate([part[key] for part in parts]).astype(np.float32)
                                      for key in ("positions", "normals", "colors"))
        surfaces = np.concatenate([part["surfaces"] for part in parts]).astype(np.int32)
        return MeshData(positions, normals, colors, np.arange(len(positions), dtype=np.uint32),
                        surfaces=surfaces)

    def grade_offset(self, ref, stations, length):
        """Return the edge's vertical offset at original-direction stations.

        The caller supplies the alignment length. Only local graph metadata is
        needed, so this also works with a different terrain sampling level.
        """
        stations = np.asarray(stations, dtype=float)
        if length <= EPS:
            layer = self._node_layer(self._edge(abs(ref))["a"])
            return np.full(stations.shape, _layer_height(layer))
        grade = self._grade_ramp(ref, length)
        return _layer_height(self._layer(ref)) + self._ramp_at(stations, length, grade)

    def route_height(self, ref, stations, positions):
        """Return the centreline grade at original-direction stations and world x/z.

        This samples the edge's grade and shared approach ramp directly. Route
        lines need no kerb, median, or crossing-polygon height corrections.
        """
        stations = np.asarray(stations, dtype=float)
        positions = np.asarray(positions, dtype=float)
        if not len(stations):
            return np.empty(0)
        ref = abs(ref)
        y = self.grade_at(positions) + self.grade_offset(ref, stations, self._alignment(ref).length)
        profile = self.structures.profile(ref) if self._layer(ref) else None
        if profile is not None:
            y += np.interp(stations, profile.stations, profile.correction)
        return y

    def corridor_boundaries(self, ref):
        """Return station and XYZ rows for the two oriented edges of a packed road.

        Positive XZ ring orientation puts the road on the left. The two sides
        share the surface's station lattice and cut exactly at the packed mouths.
        """
        if not self._packed:
            raise ValueError("Corridor boundaries require a normalized street pack")
        ref = abs(ref)
        curve = self._alignment(ref)
        if curve.length <= EPS:
            return np.empty((0, 4)), np.empty((0, 4))
        start, end = self._cut(ref), curve.length - self._cut(-ref)
        grade = self._grade_ramp(ref, curve.length)
        anchors = self._ramp_anchors(curve.length, grade) if grade[0] or grade[1] else ()
        stations = np.asarray(sorted(set(curve.stations(STEP, start, end)).union(
            station for station in anchors if start < station < end)))
        if not len(stations):
            return np.empty((0, 4)), np.empty((0, 4))
        centers, tangents = curve.sample(stations)
        normals = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
        bands, _ = self._section(ref)
        edges = []
        for offset in (bands[0].left, bands[-1].right):
            points = centers + normals * offset
            y = self.route_height(ref, stations, points)
            edges.append(np.column_stack((stations, points[:, 0], y, points[:, 1])))
        return edges[0], edges[1][::-1]

    def ground_corridor_boundary(self, ref):
        """Return ground-facing corridor sides, keyed by source edge and global station."""
        ref = abs(ref)
        edge = self._edge(ref)
        if self._layer(ref) or "compound_owner" in edge:
            return None
        return ref, self.corridor_boundaries(ref)

    def ground_junction_boundary(self, node_id):
        """Return the packed ground rings and the mouth edges shared with corridors.

        Rings are ordered with the road to the left on exterior and hole
        boundaries. Mouths describe where the ring meets another packed piece.
        A compound boundary is emitted only by its owner.
        """
        return self._junction_boundary(node_id, ground_mouths=True)

    def block_junction_boundary(self, node_id):
        """Return a ground or tunnel node's ring, never a bridge deck's.

        A tunnel entry cuts the ground, so its ring bounds land; a bridge deck stands over land and
        must not close or cut it. The ring itself is road either way.
        """
        return self._junction_boundary(node_id, ground_mouths=False)

    def _junction_boundary(self, node_id, *, ground_mouths: bool):
        if not self._packed:
            raise ValueError("Junction boundaries require a normalized street pack")
        node = self.graph.nodes[node_id]
        owner = node.get("compound_owner")
        if owner is not None and owner != node_id:
            return None
        junction = node.get("junction")
        if not junction:
            return None
        if not ground_mouths and self._node_layer(node_id) > 0:
            return None
        compound = node.get("compound")
        if compound:
            exterior = [(ident, row) for ident, ref in compound["external_mouths"]
                        for row in self.graph.nodes[ident]["junction"]["mouths"] if row[0] == ref]
            packed_rings = compound["boundaries"]
        else:
            exterior = [(node_id, mouth) for mouth in junction["mouths"]]
            packed_rings = junction["boundaries"]
        if ground_mouths and any(self._layer(row[0]) for _, row in exterior):
            return None

        refs = {row[0] for _, row in exterior}
        if compound:
            refs.update(link[0] for link in compound["internal_links"])
        ramps = any(any(self._grade_ramp(ref, self._alignment(ref).length)[:2]) for ref in refs)

        def xyz(points, mouth=None):
            points = np.asarray(points, dtype=float)
            x, z = points.T
            grade = self.grade_at(points)
            if mouth is not None:
                ref, station = mouth
                grade = self.route_height(ref, np.full(len(points), station), points)
            elif ramps:
                grade = self.height(x, z, near=grade)
            return np.column_stack((x, grade, z))

        rings = tuple(tuple(xyz(ring) for ring in polygon) for polygon in packed_rings)
        mouths = tuple((ident, ref, station, xyz([left, right], (ref, station)),
                        self.graph.nodes[ident].get("osm", {}))
                       for ident, (ref, _, station, _, left, right) in exterior)
        return node_id, rings, mouths

    def _build_height_tile(self, a, b):
        x, z = a * HEIGHT_TILE, b * HEIGHT_TILE
        triangles, _ = self._triangles((x, z, x + HEIGHT_TILE, z + HEIGHT_TILE), 0, contact=True)
        return _HeightTriangles(triangles)

    def roof(self, x, z, above):
        """Keep the driving camera in the bore at grade-separated crossings."""
        return self.structures.roof(x, z, above)



def _replace_supported_asphalt(roads, colors, eligible, caps):
    """Draw the solid's top in place of the matching road patches."""
    from contravia.stream.structures import _height_on_triangles

    if not len(caps) or not np.any(eligible):
        return roads, colors, caps[:0], colors[:0]
    refs = np.flatnonzero(eligible)
    road_plan = roads[refs][..., [0, 2]]
    cap_plan = caps[..., [0, 2]]
    road_polys = shapely.polygons(road_plan)
    cap_polys = shapely.polygons(cap_plan)
    cap, road = shapely.STRtree(road_polys).query(cap_polys, predicate="intersects")
    overlap = shapely.intersection(cap_polys[cap], road_polys[road])
    area = shapely.area(overlap)
    positive = area > 1e-10
    cap, road, area = cap[positive], road[positive], area[positive]
    if not len(cap):
        return roads, colors, caps[:0], colors[:0]

    # In a grade-separated crossing, overlapping projections can have
    # different heights. The difference is affine on each intersection,
    # so its extrema occur at the vertices.
    points, pairs = shapely.get_coordinates(overlap[positive], return_index=True)
    cap_y = _height_on_triangles(cap_plan[cap[pairs]], caps[cap[pairs], :, 1], points)
    road_y = _height_on_triangles(road_plan[road[pairs]], roads[refs[road[pairs]], :, 1], points)
    deviation = np.zeros(len(area))
    np.maximum.at(deviation, pairs, abs(cap_y - road_y))
    same_grade = deviation < .002
    cap, road, area = cap[same_grade], road[same_grade], area[same_grade]
    if not len(cap):
        return roads, colors, caps[:0], colors[:0]

    # Take the material from the source with the largest shared area.
    materials = np.full(len(caps), -1)
    cuts = {}
    for pair in np.argsort(area, kind="stable"):
        c, r = cap[pair], road[pair]
        materials[c] = refs[r]
        cuts.setdefault(r, []).append(c)
    covered = materials >= 0
    cut_roads = np.array(list(cuts))
    remainder = shapely.difference(road_polys[cut_roads], [shapely.union_all(cap_polys[cs]) for cs in cuts.values()])
    parts, sources = _parts(remainder, refs[cut_roads])
    pieces, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
    sources = sources[parents]
    coords = shapely.get_coordinates(pieces).reshape(-1, 4, 2)[:, :3]
    keep = np.ones(len(roads), dtype=bool)
    keep[refs[cut_roads]] = False
    triangles = [roads[keep]]
    paint = [colors[keep]]
    if len(coords):
        y = _height_on_triangles(roads[sources][..., [0, 2]], roads[sources, :, 1], coords)
        triangles.append(np.stack((coords[..., 0], y, coords[..., 1]), axis=-1))
        paint.append(colors[sources])
    return np.concatenate(triangles), np.concatenate(paint), caps[covered], colors[materials[covered]]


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


class _HeightTriangles:
    """Keep triangle edges and height deltas ready for repeated point queries."""

    def __init__(self, triangles):
        xz = triangles[..., [0, 2]]
        p, q, r = np.moveaxis(xz, 1, 0)
        edge_u, edge_v = q - p, r - p
        area = _cross(edge_u, edge_v)
        valid = np.abs(area) > EPS
        self.origin = p[valid]
        self.edge_u = edge_u[valid]
        self.edge_v = edge_v[valid]
        self.area = area[valid]
        a, b, c = triangles[valid, :, 1].T
        self.base = a.copy()
        self.rise_u = b - a
        self.rise_v = c - a

    def hits(self, point):
        offset = point - self.origin
        u = _cross(offset, self.edge_v) / self.area
        v = _cross(self.edge_u, offset) / self.area
        inside = (u >= -EPS) & (v >= -EPS) & (u + v <= 1 + EPS)
        return self.base[inside] + u[inside] * self.rise_u[inside] + v[inside] * self.rise_v[inside]

    def closest(self, points, hints):
        """Resolve a small batch against the same immutable contact tile."""
        if not len(self.base):
            return np.full(len(points), np.nan)
        offset = points[:, None] - self.origin
        u = _cross(offset, self.edge_v) / self.area
        v = _cross(self.edge_u, offset) / self.area
        inside = (u >= -EPS) & (v >= -EPS) & (u + v <= 1 + EPS)
        heights = self.base + u * self.rise_u + v * self.rise_v
        # Infinite and absent hints both choose the highest surface.
        rank = np.where(np.isfinite(hints[:, None]), np.abs(heights - hints[:, None]), -heights)
        best = np.where(inside, rank, np.inf).argmin(axis=1)
        return np.where(np.any(inside, axis=1), heights[np.arange(len(points)), best], np.nan)


def _portal_channels(triangles, colors, offset, *, upward=False):
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    triangles, normals, colors = triangles[valid], normals[valid], colors[valid]
    normals /= lengths[valid, None]
    if upward:
        flip = normals[:, 1] < 0
        triangles[flip] = triangles[flip][:, [0, 2, 1]]
        normals[flip] *= -1
    return dict(positions=(triangles - offset).reshape(-1, 3),
                normals=np.repeat(normals, 3, axis=0), colors=np.repeat(colors, 3, axis=0),
                surfaces=np.repeat(surface_ids(colors), 3))


def _hits(triangles, point):
    return _HeightTriangles(triangles).hits(point)
