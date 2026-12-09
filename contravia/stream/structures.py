"""Build streamed structures from the same world-space stations as the road."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import numpy as np
import shapely

from contravia.stream.rules import structures as rules

RIM_TOLERANCE = 0.0002  # metres, for matching float32 terrain edges to structure outlines


@dataclass(frozen=True)
class Profile:
    stations: np.ndarray
    heights: np.ndarray
    correction: np.ndarray


def solve(stations, ground, offsets, layer):
    """Solve the deck grade once, respecting endpoint transitions and terrain clearance."""
    y = ground + offsets
    grade = max(rules.PROFILE_GRADE, abs(y[-1] - y[0]) / (stations[-1] - stations[0]))
    distances = np.diff(stations) * grade
    direction = np.sign(layer)
    target = direction * y
    # The least raised profile that can reach all clearance samples at this grade.
    shifted = np.r_[0, np.cumsum(distances)]
    lower = np.maximum(np.maximum.accumulate(target + shifted) - shifted,
                       (np.maximum.accumulate((target - shifted)[::-1])[::-1] + shifted))
    # The ramps already join the streets at these two sections. Where available
    # clearance and a feasible grade conflict, the fixed mouths take precedence.
    limit = np.minimum(target[0] + shifted, target[-1] + shifted[-1] - shifted)
    heights = direction * np.minimum(lower, limit)
    heights[[0, -1]] = y[[0, -1]]
    return Profile(stations, heights, heights - y)


def _xyz(points, heights):
    return np.column_stack((points[:, 0], heights, points[:, 1]))


def _quad(a, b, c, d):
    return np.array([a, b, c, a, c, d]).reshape(2, 3, 3)


def _sweep(a, b):
    return np.concatenate([_quad(u, v, y, x) for u, v, x, y in zip(a[:-1], a[1:], b[:-1], b[1:])])


def _footprints(left, right, mask):
    rows = np.stack((left[:-1], left[1:], right[1:], right[:-1]), axis=1)
    return shapely.make_valid(shapely.polygons(rows[mask]))


def _height_on_triangles(plan, elevations, xy):
    """Sample affine heights on triangles, once per point or triangle vertex."""
    origin, b, c = np.moveaxis(plan, 1, 0)
    a, b = b - origin, c - origin
    matrix = np.stack((a, b), axis=-1)
    if xy.ndim == 3:
        weights = np.linalg.solve(matrix, np.swapaxes(xy - origin[:, None], 1, 2))
        return elevations[:, :1] + np.einsum("ni,nij->nj", elevations[:, 1:] - elevations[:, :1], weights)
    weights = np.linalg.solve(matrix, (xy - origin)[..., None])[..., 0]
    return elevations[:, 0] + np.sum((elevations[:, 1:] - elevations[:, :1]) * weights, axis=1)


def _tunnel_liner(contours, floor, ceiling, wall_spans, portal_a, portal_b, *, solid=False):
    """Use one occupied section around an empty bore on the packed contours."""
    from manifoldx._core_native import contour_prism_shell

    stations = len(contours)
    origin = contours[0, 0]
    plan = (contours - origin).reshape(-1, 2)
    ceiling = np.broadcast_to(ceiling[:, None], floor.shape)
    heights = np.stack((floor - rules.DECK, floor, ceiling, ceiling + rules.WALL), axis=-1)
    triangles = []
    cells = []
    for station in range(stations - 1):
        for strip in range(3):
            a = station * 4 + strip
            triangles.extend(([a, a + 4, a + 5], [a, a + 5, a + 1]))
            # Surface 0 is the visible road deck, drawn by the street mesh.
            # Surface 2 is the ceiling used by camera and contact queries.
            retain_wall = wall_spans[station, strip]
            floor_cell = [1, int(retain_wall), 1]
            wall_cell = [1, 1, 1] if retain_wall else None
            roof_cell = [1 if retain_wall else 2, 1, 1]
            cells.extend((floor_cell, wall_cell, roof_cell) * 2)
    vertices, faces, materials = contour_prism_shell(
        plan.tolist(), triangles, 4, heights.ravel().tolist(), cells)
    ids = np.asarray(faces)
    materials = np.asarray(materials)
    # The next ref supplies the continuation through an internal mouth.
    stations_of_vertices = ids // 16
    keep = materials != 0
    if not portal_a:
        keep &= ~(stations_of_vertices == 0).all(axis=1)
    if not portal_b:
        keep &= ~(stations_of_vertices == stations - 1).all(axis=1)
    points = np.asarray(vertices) + [origin[0], 0, origin[1]]
    face_points = points[ids[keep]]
    ceiling_faces = face_points[materials[keep] == 2]
    parts = (
        (face_points[materials[keep] == 1], rules.CONCRETE_COLOR, True),
        (ceiling_faces, rules.UNDERSIDE_COLOR, True),
    )
    if solid:
        # A continuation face closes the Boolean operand only. It never
        # becomes visible at a connection between alignments.
        materials[~keep & (materials != 0)] = 3
        return parts, ceiling_faces, (points, ids, materials)
    return parts, ceiling_faces


class Structures:
    """Share complete profiles between road, shells, openings and contact queries."""

    def __init__(self, surface):
        self.surface = surface
        self.profile = lru_cache(maxsize=256)(self.profile)
        self._parts = lru_cache(maxsize=128)(self._parts)
        self._join_liners = lru_cache(maxsize=32)(self._join_liners)
        self.embankment = lru_cache(maxsize=16)(self.embankment)
        self.approach = lru_cache(maxsize=128)(self.approach)
        self._portal_junction = lru_cache(maxsize=128)(self._portal_junction)
        self._near_tunnels = lru_cache(maxsize=64)(self._near_tunnels)
        self.portal_fallback = lru_cache(maxsize=64)(self.portal_fallback)
        self._coarse_rims = OrderedDict()
        self._coarse_rims_lock = Lock()

    def remember_portal_rim(self, tile, bounds, positions, faces):
        """Share the terrain's rim without retaining the terrain mesh."""
        from contravia.stream.streets import _expand

        opening = self.opening(_expand(bounds, 0.001), 0)
        rim = _rim_edges(opening, bounds, positions, faces)
        with self._coarse_rims_lock:
            self._coarse_rims[tile] = rim
            self._coarse_rims.move_to_end(tile)
            if len(self._coarse_rims) > 32:
                self._coarse_rims.popitem(last=False)

    def coarse_portal_rim(self, tile):
        with self._coarse_rims_lock:
            return self._coarse_rims.get(tile)


    def profile(self, ref):
        from contravia.stream.streets import EPS, STEP

        surface = self.surface
        curve = surface._alignment(ref)
        start, end = surface._cut(ref), curve.length - surface._cut(-ref)
        if end - start <= EPS:
            return None
        grade = surface._grade_ramp(ref, curve.length)
        stations = np.asarray(sorted(set(curve.stations(STEP, start, end)).union(
            s for s in surface._ramp_anchors(curve.length, grade) if start < s < end)))
        ground = surface.grade_at(curve.sample(stations)[0])
        offsets = surface.grade_offset(ref, stations, curve.length)
        return solve(stations, ground, offsets, surface._layer(ref))

    def refs(self, bounds, level=0):
        from contravia.stream.street_section import REACH
        from contravia.stream.streets import _expand

        return (ref for ref in self.surface.graph.query(_expand(bounds, REACH), level)
                if self.surface._layer(ref))

    def _clear_side(self, ref, side, bottom, top, *, open_cut=False):
        """Keep wall spans out of nearby traffic at its actual driving height."""
        from contravia.stream.street_section import REACH
        from contravia.stream.streets import _expand, _layer_height

        surface = self.surface
        bounds = (*side.min(axis=0), *side.max(axis=0))
        segments = shapely.linestrings(np.stack((side[:-1], side[1:]), axis=1))
        keep = np.ones(len(segments), dtype=bool)
        edge = surface._edge(ref)
        seen_nodes = {edge["a"], edge["b"]}
        window = shapely.box(*_expand(bounds, rules.WALL + 1.5))
        for other in surface.graph.query(_expand(bounds, REACH), 0):
            if other == ref:
                continue
            road = surface._ribbon(other, window.bounds, False)
            edge = surface._edge(other)
            for node in (edge["a"], edge["b"]):
                if node not in seen_nodes:
                    seen_nodes.add(node)
                    road.extend(surface._junction(node)[1])
            for geom, _, layer, rise in road:
                geom = shapely.make_valid(geom)
                if not shapely.intersects(geom, window):
                    continue
                overlap = shapely.intersects(segments, geom)
                near = shapely.dwithin(segments, geom, rules.WALL + 1.5) if open_cut else overlap
                for i in np.flatnonzero(keep & near):
                    if overlap[i]:
                        point = shapely.point_on_surface(shapely.intersection(segments[i], geom))
                    else:
                        point = shapely.get_point(shapely.shortest_line(segments[i], geom), 1)
                    xz = np.asarray(point.coords[0])
                    y = surface.grade_at(xz[None])[0] + _layer_height(layer)
                    if rise is not None:
                        y += xz @ rise[0] + rise[1]
                    floor = min(bottom[i:i+2])
                    crosses = overlap[i] and y + 2.5 > floor and y < max(top[i:i+2])
                    shares_cut = open_cut and abs(y - floor) < 1.8
                    if crosses or shares_cut:
                        keep[i] = False
        if open_cut and len(keep) > 2:
            # A momentary separation between converging lanes leaves no pier
            # of earth for an isolated retaining panel to hold back.
            keep[1:-1] &= keep[:-2] | keep[2:]
        return keep

    def _structure_ends(self, ref):
        """Find the ends that open out of an underground alignment."""
        surface = self.surface
        edge = surface._edge(ref)
        starts = surface.graph.nodes[edge["a"]]["mouths"]
        ends = surface.graph.nodes[edge["b"]]["mouths"]
        layer = surface._layer(ref)
        portal_a = layer < 0 and not any(m != ref and surface._layer(m) < 0 for m in starts)
        portal_b = layer < 0 and not any(m != -ref and surface._layer(m) < 0 for m in ends)
        return starts, ends, portal_a, portal_b

    def _portal_stations(self, ref, start, end):
        """Sample the excavated throat on the same station grid as the road."""
        from contravia.stream.streets import STEP

        surface = self.surface
        curve = surface._alignment(ref)
        grade = surface._grade_ramp(ref, curve.length)
        anchors = surface._ramp_anchors(curve.length, grade)
        return sorted(set(curve.stations(STEP, start, end)).union(s for s in anchors if start < s < end))

    def parts(self, ref):
        return self._parts(ref)[:4]

    def _parts(self, ref):
        """Sweep the undersides, walls, roofs and portal faces over a single section."""
        profile = self.profile(ref)
        if profile is None:
            return (), (), np.empty((0, 3, 3)), (), None
        surface = self.surface
        curve = surface._alignment(ref)
        starts, ends, portal_a, portal_b = self._structure_ends(ref)
        transition_a, transition_b = profile.stations[[0, -1]]
        start = transition_a if portal_a else 0
        end = transition_b if portal_b else curve.length
        stations = np.unique(np.r_[start, profile.stations, end])
        points, tangents = curve.sample(stations)
        normal = tangents[:, ::-1] * [-1, 1]
        bands, _ = surface._section(ref)
        left = points + normal * bands[0].left
        right = points + normal * bands[-1].right
        base = (surface.grade_offset(ref, stations, curve.length)
                + np.interp(stations, profile.stations, profile.correction))
        ly, ry = surface.grade_at(left) + base, surface.grade_at(right) + base
        bridge = surface._layer(ref) > 0
        bottom_l, bottom_r = _xyz(left, ly - rules.DECK), _xyz(right, ry - rules.DECK)
        inner_l, inner_r = _xyz(left, ly), _xyz(right, ry)
        outer_l, outer_r = left - normal * rules.WALL, right + normal * rules.WALL
        parts = [(_sweep(bottom_r, bottom_l), rules.UNDERSIDE_COLOR)]
        if bridge:
            closed_ends = tuple(i for i, mouths, signed_ref in ((0, starts, ref), (-1, ends, -ref))
                                if not any(m != signed_ref and surface._layer(m) > 0 for m in mouths))
            for inner, outer, low in ((inner_l, outer_l, bottom_l), (inner_r, outer_r, bottom_r)):
                top = inner.copy()
                top[:, 1] += rules.PARAPET
                rim = _xyz(outer, top[:, 1])
                foot = _xyz(outer, low[:, 1])
                keep = self._clear_side(ref, inner[:, [0, 2]], low[:, 1], top[:, 1])
                parts.extend((_sweep(a, b).reshape(-1, 2, 3, 3)[keep].reshape(-1, 3, 3), rules.CONCRETE_COLOR)
                             for a, b in ((inner, top), (top, rim), (rim, foot), (foot, low)))
                for i in closed_ends:
                    if keep[i]:
                        # Split the cap at the deck edge so it joins both the
                        # inboard parapet and the existing deck end face.
                        cap = np.concatenate((_quad(inner[i], foot[i], rim[i], top[i]),
                                              [[inner[i], low[i], foot[i]]]))
                        parts.append((cap, rules.CONCRETE_COLOR))
            for i in closed_ends:
                parts.append((_quad(inner_l[i], inner_r[i], bottom_r[i], bottom_l[i]), rules.CONCRETE_COLOR))
            parts.extend(self.piers(ref, profile))
            return tuple(parts), (), np.empty((0, 3, 3)), (), None
        roof_y = np.maximum(ly, ry) + rules.ROOF
        roof_l, roof_r = _xyz(left, roof_y), _xyz(right, roof_y)
        top_l, top_r = _xyz(outer_l, roof_y + rules.WALL), _xyz(outer_r, roof_y + rules.WALL)
        roof = _sweep(roof_l, roof_r)
        sides_retained = []
        side_parts = []
        for side, bottom, ceiling, outer, top in ((left, bottom_l, roof_l, outer_l, top_l),
                                                   (right, bottom_r, roof_r, outer_r, top_r)):
            outer_bottom = _xyz(outer, bottom[:, 1])
            keep = (self._clear_side(ref, side, bottom[:, 1], ceiling[:, 1], open_cut=True)
                    & self._clear_side(ref, outer, bottom[:, 1], top[:, 1], open_cut=True))
            sides_retained.append(keep)
            if not surface._packed:
                for a, b in ((bottom, ceiling), (top, outer_bottom)):
                    side_parts.append(
                        (_sweep(a, b).reshape(-1, 2, 3, 3)[keep].reshape(-1, 3, 3), rules.CONCRETE_COLOR))
        solid = None
        if surface._packed:
            left_wall, right_wall = sides_retained
            liner, roof, solid = _tunnel_liner(
                np.stack((outer_l, left, right, outer_r), axis=1),
                np.stack((ly, ly, ry, ry), axis=1),
                roof_y,
                np.column_stack((left_wall, np.zeros(len(left_wall), dtype=bool), right_wall)),
                portal_a,
                portal_b,
                solid=True,
            )
            parts = list(liner)
        else:
            parts.extend(((roof, rules.UNDERSIDE_COLOR), (_sweep(top_l, top_r), rules.CONCRETE_COLOR)))
            parts.extend(side_parts)
        gl, gr = surface.grade_at(outer_l), surface.grade_at(outer_r)
        cuts, water_cuts = [], []
        portals = [(i, a, b) for present, i, a, b in ((portal_a, 0, 0, transition_a),
                                                     (portal_b, -1, transition_b, curve.length)) if present]
        for i, a, b in portals:
            node = surface._edge(ref)["a" if i == 0 else "b"]
            if b > a and not self._has_portal_junction(node):
                faces, opening, water = self.open_cut(ref, self._portal_stations(ref, a, b))
                parts.extend(faces)
                cuts.extend(opening)
                water_cuts.extend(water)
            if surface._packed:
                continue  # the liner already closes its thickness around the opening
            # The façade closes the wall and roof thickness around the opening.
            l, r = top_l[i].copy(), top_r[i].copy()
            l[1] = max(l[1], gl[i] + rules.COPING)
            r[1] = max(r[1], gr[i] + rules.COPING)
            parts.append((_quad(roof_l[i], roof_r[i], r, l), rules.CONCRETE_COLOR))
            for keep, bottom, ceiling, rim, outer in zip(
                    sides_retained, (bottom_l, bottom_r), (roof_l, roof_r), (l, r), (outer_l, outer_r)):
                if keep[i]:
                    foot = _xyz(outer, bottom[:, 1])[i]
                    parts.append((_quad(bottom[i], ceiling[i], rim, foot), rules.CONCRETE_COLOR))
        # Avoid slicing away the cover above a buried bore. Where it stands clear
        # of the terrain, the complete footprint removes any intersecting ground.
        exposed = roof_y + rules.WALL > np.minimum(gl, gr)
        cuts.extend(_footprints(outer_l, outer_r, exposed[:-1] | exposed[1:]))
        return tuple(parts), tuple(cuts), roof, tuple(water_cuts), solid

    def _join_liners(self, refs):
        """Emit the exterior of neighboring liner volumes with source materials."""
        solids = [self._parts(ref)[4] for ref in refs]
        low = [points.min(axis=0) for points, _, _ in solids]
        high = [points.max(axis=0) for points, _, _ in solids]
        if not any((low[a] <= high[b]).all() and (low[b] <= high[a]).all()
                   for a in range(len(refs)) for b in range(a)):
            return tuple(part for ref in refs for part in self._parts(ref)[0][:2])
        from manifoldx._core_native import contour_solid_union

        points, faces, materials = contour_solid_union(
            [(positions.tolist(), indices.tolist(), surfaces.tolist()) for positions, indices, surfaces in solids])
        triangles = np.asarray(points)[np.asarray(faces)]
        materials = np.asarray(materials)
        return (
            (triangles[materials == 1], rules.CONCRETE_COLOR, True),
            (triangles[materials == 2], rules.UNDERSIDE_COLOR, True),
        )

    def draw_parts(self, bounds, level, *, retaining=None):
        """Assemble packed liners before clipping the visible skin to a tile."""
        parts, liners = [], []
        for ref in self.refs(bounds, level):
            section, _, _, _, solid = self._parts(ref)
            if solid is None:
                parts.extend(section)
            else:
                liners.append(ref)
                _append_open_cut(section[2:], parts, retaining)
        if liners:
            parts.extend(self._join_liners(tuple(sorted(liners))))
        return parts

    def _near_tunnels(self, a, b):
        x, z = a * 25, b * 25
        return tuple(ref for ref in self.refs((x, z, x + 25, z + 25)) if self.surface._layer(ref) < 0)

    def roof(self, x, z, above):
        """Return the lowest bore ceiling above an eye on the tunnel's deck."""
        from contravia.stream.streets import _hits

        nearest = None
        for ref in self._near_tunnels(int(x // 25), int(z // 25)):
            roof = self.parts(ref)[2]
            for y in _hits(roof, (x, z)):
                if 0 < y - above <= rules.ROOF and (nearest is None or y < nearest):
                    nearest = y
        return nearest

    def approaches(self, bounds, level):
        """Find untagged links that carry the open ramp to a tunnel mouth."""
        from contravia.stream.street_section import REACH
        from contravia.stream.streets import _expand

        for ref in self.surface.graph.query(_expand(bounds, REACH), level):
            if self.surface._layer(ref):
                continue
            edge = self.surface._edge(ref)
            if any(self.surface._node_layer(edge[end]) < 0 for end in ("a", "b")):
                yield ref

    def _approach_stations(self, ref):
        from contravia.stream.streets import EPS, STEP

        surface = self.surface
        curve = surface._alignment(ref)
        if curve.length <= EPS:
            return None
        grade = surface._grade_ramp(ref, curve.length)
        start, end = 0., curve.length
        if surface._packed:
            start, end = surface._cut(ref), end - surface._cut(-ref)
        if end - start <= EPS:
            return None
        anchors = (s for s in surface._ramp_anchors(curve.length, grade) if start < s < end)
        return np.asarray(sorted(set(curve.stations(STEP, start, end)).union(anchors)))

    def _has_portal_junction(self, node):
        surface = self.surface
        junction = surface.graph.nodes[node]
        if not surface._packed or not junction.get("junction"):
            return False
        layers = [surface._layer(ref) for ref in junction["mouths"]]
        return 0 in layers and sum(layer < 0 for layer in layers) == 1 and surface._node_layer(node) < 0

    def portal_junctions(self, bounds, level):
        """Use the packed junction deck in the gap between the liner and ramp ribbons."""
        surface = self.surface
        nodes = set()
        for ref in self.refs(bounds, level):
            if surface._layer(ref) < 0:
                edge = surface._edge(ref)
                nodes.update((edge["a"], edge["b"]))
        return [self._portal_junction(node) for node in sorted(nodes) if self._has_portal_junction(node)]

    def _portal_junction(self, node):
        from contravia.rules.ground import WATER_Y
        from contravia.stream.streets import _layer_height

        surface = self.surface
        junction = surface.graph.nodes[node]["junction"]
        deck = list(surface._junction(node)[1])
        opening = shapely.union_all([piece[0] for piece in deck])
        mouths = shapely.union_all([shapely.LineString([left, right])
                                    for _, _, _, _, left, right in junction["mouths"]])
        sides = opening.boundary.difference(mouths)
        roofs = self.ceiling_faces(opening.bounds, 0)
        cover = shapely.union_all(shapely.polygons(roofs[..., [0, 2]]))
        for shape, color, layer, rise in surface._pieces(opening.bounds, 0, detailed=False):
            if layer >= 0 and rise is None:
                continue
            shape = shapely.make_valid(shape)
            overlap = shape.buffer(-0.001).intersection(sides)
            if overlap.length <= 0.001:
                continue
            point = shapely.get_coordinates(overlap.interpolate(0.5, normalized=True))[0]
            offset = _layer_height(layer) + (0. if rise is None else point @ rise[0] + rise[1])
            if offset < -0.02:
                for part in shapely.get_parts(shape.difference(cover)):
                    if part.geom_type == "Polygon" and not part.is_empty:
                        deck.append((part, color, layer, rise))
        opening = shapely.union_all([piece[0] for piece in deck])
        water = []
        for shape, _, layer, rise in deck:
            points = np.asarray(shape.exterior.coords)[:-1]
            floor = surface.grade_at(points) + _layer_height(layer)
            if rise is not None:
                floor += points @ rise[0] + rise[1]
            if floor.min() < WATER_Y:
                water.append(shape)
        return opening, water, float(_layer_height(surface._node_layer(node)))

    def approach(self, ref):
        """Construct the open cut using the road's own ramp and width."""
        stations = self._approach_stations(ref)
        if stations is None:
            return (), (), ()
        return self.open_cut(ref, stations)

    def fill(self, bounds, triangles, grade, elevation, eligible, *, solid=False, foundation=None):
        """Return exterior fill walls under supported raised road patches.

        The terrain union uses the complete solid. The standalone fallback
        emits exterior walls and omits faces on shared tile boundaries.
        """
        from manifoldx._core_native import contour_column_union

        empty = None if solid else np.empty((0, 3, 3))
        selected = np.flatnonzero(eligible & (elevation.max(axis=1) > 1e-8))
        if not len(selected):
            return empty
        origin = np.array(bounds[:2])
        plan = triangles[..., [0, 2]] - origin
        footprints = shapely.polygons(plan)
        candidates = footprints[selected]
        # Keep the positive part of each affine ramp patch, ending precisely
        # on the line where its rise disappears.
        for i in np.flatnonzero((elevation[selected] < 0).any(axis=1)):
            ref = selected[i]
            row, offsets = plan[ref], elevation[ref]
            ring = []
            for a, b, low, high in zip(row, np.roll(row, -1, axis=0), offsets, np.roll(offsets, -1)):
                if low >= 0:
                    ring.append(a)
                if low * high < 0:
                    ring.append(a + (b - a) * (low / (low - high)))
            candidates[i] = shapely.Polygon(ring)
        # Never put fill through another deck, including dips and untagged
        # lower approaches. Intersect projected road patches before comparing
        # their actual affine grades.
        near, other = shapely.STRtree(footprints).query(candidates, predicate="intersects")
        overlap = shapely.intersection(candidates[near], footprints[other])
        positive = shapely.area(overlap) > 1e-8
        near, other, overlap = near[positive], other[positive], overlap[positive]
        probes, owners = shapely.get_coordinates(overlap, return_index=True)
        above = (_height_on_triangles(plan[selected[near[owners]]], triangles[selected[near[owners]], :, 1], probes)
                 - _height_on_triangles(plan[other[owners]], triangles[other[owners], :, 1], probes))
        occluded = np.unique(owners[above > rules.FILL_MIN_RISE])
        if len(occluded):
            cuts = {}
            for i in occluded:
                cuts.setdefault(near[i], []).append(overlap[i])
            for i, exclusions in cuts.items():
                candidates[i] = shapely.difference(
                    candidates[i], shapely.buffer(shapely.union_all(exclusions), rules.FILL_CLEARANCE))
        valid = ~shapely.is_empty(candidates)
        selected, candidates = selected[valid], candidates[valid]
        if not len(selected):
            return empty
        # Union the support before triangulation so internal road bands
        # do not contribute boundary walls.
        area = shapely.union_all(shapely.set_precision(candidates, rules.FILL_SNAP))
        rings = shapely.get_rings(shapely.get_parts(area))
        ring_points = [shapely.get_coordinates(ring)[:-1] for ring in rings]
        if not ring_points:
            return empty
        points, counts = np.unique(np.concatenate(ring_points), axis=0, return_counts=True)
        # A point contact between boundary rings would extrude into an
        # edge shared by four walls. Separate the footprints locally.
        if (counts > 1).any():
            contacts = shapely.points(points[counts > 1])
            gap = shapely.union_all(shapely.buffer(contacts, rules.FILL_POINT_GAP, quad_segs=4))
            area = shapely.difference(shapely.set_precision(area, 0), gap)
        # The snapped outline removes slivers at the outside of the fill. Keep the
        # original triangle underneath each clipped patch so its affine grade
        # and creases agree with both the road mesh and wheel contact.
        clipped = shapely.intersection(candidates, shapely.set_precision(area, 0), grid_size=0)
        parts, parents = shapely.get_parts(shapely.constrained_delaunay_triangles(clipped), return_index=True)
        coords = shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3].astype(np.float32)
        refs = selected[parents]
        top = _height_on_triangles(plan[refs], triangles[refs, :, 1], coords)
        base = _height_on_triangles(plan[refs], grade[refs], coords)
        rise = np.maximum(0., top - base)
        low = base - rules.FILL_EMBED * np.minimum(rise / rules.FILL_MIN_RISE, 1)
        if foundation is not None:
            low = np.full_like(low, foundation)
        high = base + rise
        edges = coords[:, 1:] - coords[:, :1]
        projected_area = abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
        keep = (projected_area > 1e-8) & ((high - low).max(axis=1) > 1e-5)
        if not keep.any():
            return empty
        columns = np.concatenate((coords, low[..., None], high[..., None]), axis=2)
        vertices, faces, materials = contour_column_union(columns[keep].tolist(), [0, 2, 1])
        if not faces:
            return empty
        walls = np.asarray(vertices)[np.asarray(faces)]
        materials = np.asarray(materials)
        dimensions = np.asarray(bounds[2:]) - origin
        for axis, extent in zip((0, 2), dimensions):
            side = walls[:, :, axis]
            seam = (np.abs(side) <= rules.FILL_SNAP).all(axis=1)
            seam |= (np.abs(side - extent) <= rules.FILL_SNAP).all(axis=1)
            materials[seam & (materials == 1)] = 3
        if solid:
            return vertices, faces, materials.tolist()
        return walls[materials == 1] + [origin[0], 0, origin[1]]

    def embankment(self, level, a, b):
        """Return the exposed terrain, walls and asphalt from the same solid union."""
        from contravia.stream.street_section import REACH
        from contravia.stream.streets import _expand

        surface = self.surface
        terrain = surface.terrain
        if not surface._packed or level > 1:
            return None
        x, z, side = terrain.node_box(level, a, b)
        bounds = (x, z, x + side, z + side)
        if not any(surface._layer(ref) > 0 for ref in surface.graph.query(_expand(bounds, REACH + 45), 0)):
            return None
        if level == 1:
            shared = self._coarse_embankment(a, b, side)
            if shared is not None:
                return shared
        fill = []
        triangles, _ = surface._triangles(bounds, level, fill=fill)
        if not fill or not len(triangles):
            return None
        ground = terrain.mesh(level, a, b)
        if ground is None:
            return None
        # Run the columns below the actual terrain. A road's sampled grade
        # can sit above the terrain triangles ultimately used for rendering.
        foundation = min(ground.positions[:, 1].min(), triangles[..., 1].min()) - 1.
        support = self.fill(bounds, triangles, *fill, solid=True, foundation=foundation)
        if support is None:
            return None
        union = _terrain_fill_union(ground, side, support)
        if union is None:
            return None
        terrain_mesh, walls, caps = union
        return terrain_mesh, walls + [x, 0, z], caps + [x, 0, z]

    def _coarse_embankment(self, a, b, side):
        """Publish the same fine-tile bank and terrain faces in the parent tile."""
        tiles = [(2 * a + dx, 2 * b + dz) for dz in range(2) for dx in range(2)]
        banks = [self.embankment(0, *tile) for tile in tiles]
        if not any(bank is not None for bank in banks):
            return None
        terrain = self.surface.terrain
        meshes = [terrain.mesh(0, *tile) if bank is None else bank[0] for tile, bank in zip(tiles, banks)]
        if any(mesh is None or mesh.facade is None for mesh in meshes):
            return None
        walls = np.concatenate([bank[1] for bank in banks if bank is not None])
        caps = np.concatenate([bank[2] for bank in banks if bank is not None])
        return _join_terrain_children(meshes, side), walls, caps

    def open_cut(self, ref, stations, *, water_only=False):
        """Sweep retaining walls along a ramp or the short road in front of a portal."""
        surface = self.surface
        curve = surface._alignment(ref)
        points, tangent = curve.sample(stations)
        normal = tangent[:, ::-1] * [-1, 1]
        bands, _ = surface._section(ref)
        left = points + normal * bands[0].left
        right = points + normal * bands[-1].right
        offset = surface.grade_offset(ref, stations, curve.length)
        opened = (offset[:-1] < -0.02) | (offset[1:] < -0.02)
        # A dry excavation excludes the sea for its full width. The centre
        # can rise above the plane while the lower shoulder still crosses it.
        opening = tuple(_footprints(left, right, opened))
        if water_only:
            return (), (), opening
        parts = []
        floors = []
        for side, outward in ((left, -normal), (right, normal)):
            y = surface.grade_at(side)
            bottom, top = _xyz(side, y + np.minimum(offset, 0)), _xyz(side, y + rules.COPING)
            retain = self._clear_side(ref, side, bottom[:, 1], top[:, 1], open_cut=True)
            faces = _sweep(bottom, top).reshape(-1, 2, 3, 3)[opened & retain].reshape(-1, 3, 3)
            parts.append((faces, rules.CONCRETE_COLOR))
            # Where adjacent ramps share a cut, continue the foundation under
            # the gap between their road bands so the excavation stays closed.
            shared = ~retain
            widen = np.r_[False, shared] | np.r_[shared, False]
            floor_edge = side + outward * (widen[:, None] * (rules.WALL + 1.5))
            floors.append(_xyz(floor_edge, bottom[:, 1] - rules.WALL))
        slab = _sweep(*floors).reshape(-1, 2, 3, 3)[opened].reshape(-1, 3, 3)
        parts.append((slab, rules.UNDERSIDE_COLOR))
        return tuple(parts), opening, opening

    def opening(self, bounds, level):
        """Union the local portal and approach footprints used to cut the ground."""
        footprints = [g for ref in self.refs(bounds, level) if self.surface._layer(ref) < 0
                      for g in self.parts(ref)[1]]
        footprints.extend(g for ref in self.approaches(bounds, level) for g in self.approach(ref)[1])
        footprints.extend(opening for opening, _, _ in self.portal_junctions(bounds, level))
        return shapely.intersection(shapely.union_all(footprints), shapely.box(*bounds))

    def portal_fallback(self, level, a, b):
        """Return the portal and bore footprints that need physical street geometry."""
        if level not in (1, 2, 3, 4) or not self.surface._packed:
            return None
        x, z, side = self.surface.terrain.node_box(level, a, b)
        bounds = (x, z, x + side, z + side)
        opening = self.opening(bounds, 0)
        if opening.is_empty:
            return None
        # The portal cut ends at the liner, but both must keep their actual
        # road surface. Limit the expensive street build to this area.
        roofs = self.ceiling_faces(bounds, 0)
        plan = shapely.union_all([opening, *shapely.polygons(roofs[..., [0, 2]])])
        return shapely.intersection(shapely.box(*bounds), plan.buffer(rules.WALL))

    def ceiling_faces(self, bounds, level):
        """Return the nearby bore ceilings, including those beneath intact terrain."""
        roofs = [self.parts(ref)[2] for ref in self.refs(bounds, level) if self.surface._layer(ref) < 0]
        return np.concatenate(roofs) if roofs else np.empty((0, 3, 3))

    def sea_opening(self, bounds):
        """Keep the sea outside the exposed approaches and the dry bore."""
        cuts = []
        for ref in self.approaches(bounds, 0):
            stations = self._approach_stations(ref)
            if stations is not None:
                cuts.extend(self.open_cut(ref, stations, water_only=True)[2])
        for ref in self.refs(bounds):
            if self.surface._layer(ref) >= 0:
                continue
            cuts.extend(_bore_water_opening(self.parts(ref)[2]))
            _, _, portal_a, portal_b = self._structure_ends(ref)
            if not (portal_a or portal_b):
                continue
            profile = self.profile(ref)
            if profile is None:
                continue
            start, end = profile.stations[[0, -1]]
            length = self.surface._alignment(ref).length
            edge = self.surface._edge(ref)
            for present, a, b, node in ((portal_a, 0, start, edge["a"]), (portal_b, end, length, edge["b"])):
                if present and b > a and not self._has_portal_junction(node):
                    cuts.extend(self.open_cut(ref, self._portal_stations(ref, a, b), water_only=True)[2])
        cuts.extend(shape for _, wet, _ in self.portal_junctions(bounds, 0) for shape in wet)
        return shapely.union_all(cuts)

    def piers(self, ref, profile):
        """Only put a pier where its volume clears every other carriageway."""
        from contravia.stream.street_section import REACH
        from contravia.stream.streets import _expand

        surface = self.surface
        curve = surface._alignment(ref)
        start, end = profile.stations[[0, -1]]
        for station in np.arange(start + rules.PIER_EVERY / 2, end, rules.PIER_EVERY):
            points, tangents = curve.sample([station])
            point, tangent = points[0], tangents[0] * rules.PIER
            normal = tangent[::-1] * [-1, 1]
            ring = point + np.array([tangent + normal, -tangent + normal, -tangent - normal, tangent - normal])
            top = np.interp(station, profile.stations, profile.heights) - rules.DECK
            ground = surface.terrain.height(*points.T)[0]
            if top - ground < rules.CLEAR_PIER:
                continue
            footprint = shapely.Polygon(ring)
            bounds = footprint.bounds
            for other in surface.graph.query(_expand(bounds, REACH), 0):
                if other == ref:
                    continue
                edge = surface._edge(other)
                road = surface._ribbon(other, bounds, False)
                junctions = [patch for end in ("a", "b") for patch in surface._junction(edge[end])[1]]
                if any(piece[0].intersects(footprint) for piece in (*road, *junctions)):
                    break
            else:
                low = _xyz(np.vstack((ring, ring[0])), np.full(5, ground - rules.PIER_FOOT))
                high = _xyz(np.vstack((ring, ring[0])), np.full(5, top))
                yield _sweep(low, high), rules.CONCRETE_COLOR


def _bore_water_opening(roof):
    """Project the bore ceiling above sea level, which hides the opening from above."""
    from contravia.rules.ground import WATER_Y
    from contravia.stream.world import clip

    positions = roof.reshape(-1, 3)
    if not len(positions) or positions[:, 1].max() <= WATER_Y:
        return []
    faces = np.arange(len(positions)).reshape(-1, 3)
    channels, faces = clip(
        {"positions": positions, "normals": np.broadcast_to([0., -1., 0.], positions.shape)},
        faces, WATER_Y,
    )
    footprints = shapely.polygons(channels["positions"][faces][..., [0, 2]])
    return footprints[shapely.area(footprints) > 0]


def _append_open_cut(section, parts, retaining):
    for part in section:
        if not len(part[0]):
            continue
        target = retaining if retaining is not None and part[1] == rules.CONCRETE_COLOR else parts
        target.append(part)


def _portal_rim(structures, bounds, level, tile):
    """Find the emitted terrain edges that define the actual opening rim."""
    from contravia.stream.streets import _expand

    if tile[0] > 1:
        rim = structures.coarse_portal_rim(tile)
        if rim is not None:
            return rim
    opening = structures.opening(_expand(bounds, 0.001), level)
    if opening.is_empty:
        return np.empty((0, 2, 3))
    ground = structures.surface.terrain.mesh(*tile, structures=structures)
    if ground is None:
        return np.empty((0, 2, 3))
    return _rim_edges(opening, bounds, ground.positions, ground.indices)


def _rim_edges(opening, bounds, positions, faces):
    if opening.is_empty:
        return np.empty((0, 2, 3))
    x, z = bounds[:2]
    triangles = positions[faces.reshape(-1, 3)] + [x, 0, z]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    edges = triangles[normal[:, 1] > 1e-8][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
    plan = edges[..., [0, 2]]
    outline = opening.boundary
    tolerance = RIM_TOLERANCE
    limits = np.asarray(outline.bounds).reshape(2, 2)
    limits[0] = np.maximum(limits[0], bounds[:2]) - tolerance
    limits[1] = np.minimum(limits[1], bounds[2:]) + tolerance
    candidates = ((plan >= limits[0]) & (plan <= limits[1])).all(axis=(1, 2))
    candidates &= (plan[:, 0] != plan[:, 1]).any(axis=1)
    edges, plan = edges[candidates], plan[candidates]
    on_rim = (shapely.distance(shapely.points(plan), outline) < tolerance).all(axis=1)
    edges, plan = edges[on_rim], plan[on_rim]
    return edges[shapely.distance(shapely.points(plan.mean(axis=1)), outline) < tolerance]


def _join_retaining_rim(walls, rim):
    """Use the ground's directed rim edge as the top of each matching wall span."""
    lines = shapely.linestrings(rim[..., [0, 2]])
    tree = shapely.STRtree(lines)
    joined, untouched = [], []
    for pair in walls.reshape(-1, 2, 3, 3):
        foot_a, foot_b, top_b = pair[0]
        top_a = pair[1, 2]
        start, end = foot_a[[0, 2]], foot_b[[0, 2]]
        along = end - start
        run = np.linalg.norm(along)
        if run == 0:
            untouched.extend(pair)
            continue
        candidates = tree.query(shapely.LineString([start, end]), predicate="dwithin", distance=RIM_TOLERANCE)
        controls = {0.: top_a, 1.: top_b}
        reverse = None
        for edge in rim[np.sort(candidates)]:
            xy = edge[:, [0, 2]] - start
            station = xy @ along / run ** 2
            if station.min() < -RIM_TOLERANCE / run or station.max() > 1 + RIM_TOLERANCE / run:
                continue
            if np.linalg.norm(xy - station[:, None] * along, axis=1).max() > RIM_TOLERANCE:
                continue
            if (edge[:, 1] <= foot_a[1] + station * (foot_b[1] - foot_a[1])).any():
                continue
            reverse = station[0] > station[1]
            for t, point in zip(station, edge):
                key = round(float(np.clip(t, 0, 1)), 8)
                controls[key] = point
        if reverse is None:
            untouched.extend(pair)
            continue
        stations = sorted(controls)
        for low, high in zip(stations[:-1], stations[1:]):
            top_a, top_b = controls[low], controls[high]
            a, b = top_a.copy(), top_b.copy()
            a[1] = foot_a[1] + low * (foot_b[1] - foot_a[1])
            b[1] = foot_a[1] + high * (foot_b[1] - foot_a[1])
            faces = _quad(a, b, top_b, top_a)
            joined.extend(faces[:, [0, 2, 1]] if reverse else faces)
    return np.asarray(untouched).reshape(-1, 3, 3), np.asarray(joined).reshape(-1, 3, 3)


def _close_portal_rim(surface, rim, junctions, roofs=None):
    """Close the terrain above the deck or the ceiling of a covered continuation."""
    plan = rim[..., [0, 2]]
    middle = plan.mean(axis=1)
    span = plan[:, 1] - plan[:, 0]
    widths = np.linalg.norm(span, axis=1)
    depth = min(offset for _, _, offset in junctions)
    # The terrain's top winding points along the rim with the excavation on
    # its left. A lower deck spanning both sides belongs to a shared passage.
    inward = span[:, ::-1] * [-1, 1] * (0.05 / widths[:, None])
    top = rim[..., 1].mean(axis=1)
    inside = surface.height(*(middle + inward).T, near=top + depth)
    outside = surface.height(*(middle - inward).T, near=top + depth)
    lateral = (inside < top - rules.WALL) & (outside >= top - rules.WALL)
    edges = rim[lateral]
    floor = edges.copy()
    floor[..., 1] = surface.height(
        *(plan[lateral] + inward[lateral, None]).transpose(2, 0, 1), near=edges[..., 1] + depth)
    floor[..., 1] = np.where(floor[..., 1] < edges[..., 1] - rules.WALL,
                             floor[..., 1], inside[lateral, None])
    walls = np.stack((floor[:, 0], floor[:, 1], edges[:, 1],
                      floor[:, 0], edges[:, 1], edges[:, 0]), axis=1).reshape(-1, 3, 3)
    if roofs is None or not len(roofs):
        return walls
    through = (inside < top - rules.WALL) & (outside < top - rules.WALL)
    return np.concatenate((walls, _close_above_ceilings(rim[through], roofs)))


def _close_above_ceilings(rim, roofs):
    """Close only the supported spans, preserving clearance below every ceiling."""
    plan = roofs[..., [0, 2]]
    polys = shapely.polygons(plan)
    valid = shapely.area(polys) > 1e-10
    roofs, plan = roofs[valid], plan[valid]
    # A rim stored in tile-local float32 can land just outside a coincident
    # roof edge. Match the footprints within the terrain rim weld tolerance.
    polys = shapely.buffer(polys[valid], RIM_TOLERANCE)
    lines = shapely.linestrings(rim[..., [0, 2]])
    tree = shapely.STRtree(polys)
    faces = []
    for edge, line in zip(rim, lines):
        matches = tree.query(line, predicate="intersects")
        if not len(matches):
            continue
        start, end = edge[:, [0, 2]]
        span = end - start
        low = min(edge[:, 1].min(), roofs[matches, :, 1].min()) - 1
        high = edge[:, 1].max() + 1
        supported, below = [], []
        for i in matches:
            xy = shapely.get_coordinates(line.intersection(polys[i]))
            if len(xy) != 2:
                continue
            station = np.clip((xy - start) @ span / (span @ span), 0, 1)
            order = np.argsort(station)
            a, b = station[order]
            if b <= a:
                continue
            ya, yb = _height_on_triangles(
                np.broadcast_to(plan[i], (2, 3, 2)),
                np.broadcast_to(roofs[i, :, 1], (2, 3)), xy[order],
            )
            supported.append(shapely.box(a, low, b, high))
            below.append(shapely.Polygon([(a, low), (b, low), (b, yb), (a, ya)]))
        wall = shapely.Polygon([(0, low), (1, low), (1, edge[1, 1]), (0, edge[0, 1])])
        wall = wall.intersection(shapely.union_all(supported)).difference(shapely.union_all(below))
        triangles = shapely.orient_polygons(shapely.constrained_delaunay_triangles(wall))
        chart = shapely.get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
        xz = start + chart[..., :1] * span
        faces.extend(np.stack((xz[..., 0], chart[..., 1], xz[..., 1]), axis=-1))
    return np.asarray(faces).reshape(-1, 3, 3)


def portal_deck_seams(structures, bounds, level, triangles):
    """Close exposed steps along shared edges of portal approach decks."""
    junctions = structures.portal_junctions(bounds, level)
    if not junctions or not len(triangles):
        return np.empty((0, 3, 3))
    opening = shapely.union_all([shape for shape, _, _ in junctions])
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    edges = triangles[normal[:, 1] != 0].copy()
    reverse = normal[normal[:, 1] != 0, 1] < 0
    edges[reverse] = edges[reverse][:, [0, 2, 1]]
    edges = edges[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
    plan = edges[..., [0, 2]]
    span = plan[:, 1] - plan[:, 0]
    length = np.linalg.norm(span, axis=1)
    # Compare in world metres before the tile-local float32 conversion.
    tolerance = 0.00002
    keep = (length > tolerance) & shapely.covers(opening.buffer(tolerance), shapely.points(plan.mean(axis=1)))
    edges, plan, span, length = edges[keep], plan[keep], span[keep], length[keep]
    along = span / length[:, None]
    lines = shapely.linestrings(plan)
    left, right = shapely.STRtree(lines).query(lines, predicate="dwithin", distance=tolerance)
    interiors = [[] for _ in edges]
    candidates = []
    for i, j in zip(left[left < right], right[left < right]):
        if along[i] @ along[j] >= 0:
            continue
        delta = plan[j] - plan[i, 0]
        if np.max(np.abs(delta @ [-along[i, 1], along[i, 0]])) > tolerance:
            continue
        start, end = delta @ along[i]
        low, high = max(0., end), min(length[i], start)
        if high - low <= tolerance:
            continue
        j_low, j_high = length[j] * (np.array([high, low]) - start) / (end - start)
        one = np.interp([low, high], [0., length[i]], edges[i, :, 1])
        two = np.interp([j_high, j_low], [0., length[j]], edges[j, :, 1])
        difference = one - two
        if np.max(np.abs(difference)) <= tolerance:
            interiors[i].append((low, high))
            interiors[j].append((j_low, j_high))
        else:
            candidates.append((i, j, low, high, start, end, difference))

    faces = []
    for i, j, low, high, start, end, difference in candidates:
        # Split where the upper deck changes or its thickness stops reaching
        # the continuing lower road. Interior edges of the upper deck remain
        # blocked regardless of the grade difference.
        stations = [low, high]
        if difference[0] != difference[1]:
            for height in (-rules.DECK, 0., rules.DECK):
                if min(difference) < height < max(difference):
                    fraction = (height - difference[0]) / (difference[1] - difference[0])
                    stations.append(low + fraction * (high - low))
        first = interiors[i]
        second = [(start + b * (end - start) / length[j],
                   start + a * (end - start) / length[j]) for a, b in interiors[j]]
        a, b = edges[i]
        c, d = edges[j]
        stations.sort()
        for start_at, end_at in zip(stations[:-1], stations[1:]):
            middle = np.interp((start_at + end_at) / 2, [low, high], difference)
            blocked = list(first if middle > 0 else second)
            if abs(middle) > rules.DECK:
                blocked.extend(second if middle > 0 else first)
            spans = []
            cursor = start_at
            for cut_start, cut_end in sorted(blocked):
                if cut_start >= end_at:
                    break
                if cut_start - cursor > tolerance:
                    spans.append((cursor, cut_start))
                cursor = max(cursor, cut_end)
            if end_at - cursor > tolerance:
                spans.append((cursor, end_at))
            for span_stations in np.asarray(spans).reshape(-1, 2, 1):
                one = a + (b - a) * (span_stations / length[i])
                two = c + (d - c) * ((span_stations - start) / (end - start))
                if middle > 0:
                    faces.extend(_quad(two[0], two[1], one[1], one[0]))
                else:
                    faces.extend(_quad(one[1], one[0], two[0], two[1]))
    return np.asarray(faces).reshape(-1, 3, 3)


def clip_sections(structures, bounds, level, tile=None):
    """Clip shell triangles in 3D, including vertical faces on a node boundary."""
    x, z, u, v = bounds
    triangles, colors = [], []
    rim_tile = None if tile is None else (level, *tile)
    if tile is not None and structures.portal_fallback(level, *tile) is not None:
        level = 0
    retaining = [] if tile is not None and structures.surface._packed and level <= 1 else None
    parts = structures.draw_parts(bounds, level, retaining=retaining)
    for ref in structures.approaches(bounds, level):
        _append_open_cut(structures.approach(ref)[0], parts, retaining)
    junctions = structures.portal_junctions(bounds, level) if retaining is not None else []
    if retaining or junctions:
        rim = _portal_rim(structures, bounds, level, rim_tile)
        for walls, color in retaining:
            untouched, joined = _join_retaining_rim(walls, rim)
            parts.extend(((untouched, color), (joined, color, True)))
        if junctions and len(rim):
            roofs = structures.ceiling_faces(bounds, level)
            faces = _close_portal_rim(structures.surface, rim, junctions, roofs)
            parts.append((faces, rules.CONCRETE_COLOR, True))
    for faces, color, *oriented in parts:
        low, high = faces.min(axis=1), faces.max(axis=1)
        keep = (high[:, 0] >= x) & (high[:, 2] >= z) & (low[:, 0] < u) & (low[:, 2] < v)
        for face in faces[keep]:
            polygon = list(face)
            for axis, edge, sense in ((0, x, 1), (2, z, 1), (0, u, -1), (2, v, -1)):
                clipped = []
                for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                    inside, following = sense * (a[axis] - edge) >= 0, sense * (b[axis] - edge) >= 0
                    if inside:
                        clipped.append(a)
                    if inside != following:
                        clipped.append(a + (b - a) * ((edge - a[axis]) / (b[axis] - a[axis])))
                polygon = clipped
            for i in range(1, len(polygon) - 1):
                a, b, c = polygon[0], polygon[i], polygon[i + 1]
                if np.linalg.norm(np.cross(b - a, c - a)) > 1e-8:
                    triangles.append((a, b, c))
                    colors.append(color)
                    if not oriented:
                        triangles.append((a, c, b))
                        colors.append(color)
    return np.asarray(triangles).reshape(-1, 3, 3), np.asarray(colors).reshape(-1, 3)


def _join_terrain_children(meshes, side):
    """Keep the parent perimeter apron and remove the aprons between children."""
    from manifoldx.streaming import MeshData

    child = side / 2
    offsets = [(0, 0, 0), (child, 0, 0), (0, 0, child), (child, 0, child)]
    positions, indices = [], []
    start = 0
    for mesh, offset in zip(meshes, offsets):
        indices_ = mesh.indices.reshape(-1, 3)
        plan = mesh.positions[indices_][..., [0, 2]]
        inside = ((plan >= 0) & (plan <= child)).all(axis=(1, 2))
        parent = plan + [offset[0], offset[2]]
        child_edge = (plan == 0).all(axis=1) | (plan == child).all(axis=1)
        internal_edge = child_edge & (parent[:, 0] > 0) & (parent[:, 0] < side)
        inside &= ~internal_edge.any(axis=1)
        perimeter = ((parent < 0) | (parent > side)).any(axis=(1, 2))
        positions.append((mesh.positions + offset).astype(np.float32))
        indices.append(indices_[inside | perimeter].ravel() + start)
        start += len(mesh.positions)
    return MeshData(
        positions=np.concatenate(positions),
        normals=np.concatenate([mesh.normals for mesh in meshes]),
        colors=np.concatenate([mesh.colors for mesh in meshes]),
        indices=np.concatenate(indices),
        surfaces=np.concatenate([mesh.surfaces for mesh in meshes]),
        facade=np.concatenate([mesh.facade for mesh in meshes]),
    )


def _terrain_fill_union(ground, side, support):
    """Keep the original terrain attributes on the native union's exposed faces."""
    from manifoldx._core_native import contour_prism_shell, contour_solid_union
    from manifoldx.streaming import MeshData

    indices = ground.indices.reshape(-1, 3)
    points = ground.positions[indices]
    plans = points[..., [0, 2]]
    inside = ((plans >= 0) & (plans <= side)).all(axis=(1, 2))
    # Only the upward terrain faces under the fill contribute to the union.
    # A shoreline refines and splits these faces between dry and wet materials.
    upward = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])[:, 1] > 1e-8
    outline = np.asarray(support[0])[:, [0, 2]]
    lower, upper = outline.min(axis=0) - 0.001, outline.max(axis=0) + 0.001
    inside &= upward & (plans.max(axis=1) >= lower).all(axis=1) & (plans.min(axis=1) <= upper).all(axis=1)
    top = indices[inside]
    # The native contour format reserves three material IDs before the face IDs.
    if not len(top) or len(top) + 3 > np.iinfo(np.uint16).max:
        return None
    plan, first, ids = np.unique(plans[inside].reshape(-1, 2), axis=0, return_index=True, return_inverse=True)
    top_y = points[inside, :, 1].ravel()[first]
    if not np.array_equal(points[inside, :, 1].ravel(), top_y[ids.ravel()]):
        return None  # Overhanging geometry has no single height in a terrain column.
    base = min(top_y.min(), min(p[1] for p in support[0])) - 1
    elevations = np.column_stack((np.full(len(plan), base), top_y))
    materials = [[3, i + 4, 3] for i in range(len(top))]
    soil = contour_prism_shell(plan.tolist(), ids.reshape(-1, 3).tolist(), 2,
                               elevations.ravel().tolist(), materials)
    positions, faces, materials = contour_solid_union([soil, support])
    triangles = np.asarray(positions)[np.asarray(faces)]
    materials = np.asarray(materials)
    terrain_faces = triangles[materials >= 4]
    source = top[materials[materials >= 4] - 4]
    weights = _triangle_weights(ground.positions[source][..., [0, 2]], terrain_faces[..., [0, 2]])

    def extend(values):
        extra = (weights @ values[source]).reshape(-1, values.shape[1])
        return np.concatenate((values, extra.astype(values.dtype)))

    offset = len(ground.positions)
    mesh = MeshData(
        positions=np.concatenate((ground.positions, terrain_faces.reshape(-1, 3).astype(np.float32))),
        normals=extend(ground.normals),
        colors=extend(ground.colors),
        indices=np.concatenate((indices[~inside].ravel(), np.arange(offset, offset + len(source) * 3, dtype=np.uint32))),
        surfaces=np.concatenate((ground.surfaces, np.repeat(ground.surfaces[source[:, 0]], 3))),
        facade=extend(ground.facade) if ground.facade is not None else None,
    )
    # Both sides of the joined edge enter their render buffers in tile-local float32.
    walls = triangles[materials == 1].astype(mesh.positions.dtype)
    asphalt = triangles[materials == 2].astype(mesh.positions.dtype)
    return mesh, walls, asphalt


def weld_fill_top(walls, road, ground):
    """Share the road's exact vertices where its edge matches an exposed fill edge."""
    from scipy.spatial import cKDTree

    vertices, wall_ids = np.unique(walls.reshape(-1, 3), axis=0, return_inverse=True)
    road_points, road_ids = np.unique(road.reshape(-1, 3), axis=0, return_inverse=True)
    wall_sides = wall_ids.reshape(-1, 3)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    road_sides = road_ids.reshape(-1, 3)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    sides, incidence = np.unique(np.sort(wall_sides, axis=1), return_counts=True, axis=0)
    road_edges = {tuple(edge) for edge in np.sort(road_sides, axis=1)}
    distance, nearest = cKDTree(road_points).query(vertices, distance_upper_bound=rules.FILL_SNAP)
    movable = np.isfinite(distance)
    if ground is not None:
        anchored, _ = cKDTree(ground).query(vertices, distance_upper_bound=rules.FILL_SNAP / 10)
        movable &= ~np.isfinite(anchored)
    for a, b in sides[incidence == 1]:
        if not (movable[a] and movable[b]):
            continue
        edge = tuple(sorted((nearest[a], nearest[b])))
        if edge in road_edges:
            vertices[[a, b]] = road_points[nearest[[a, b]]]
    welded = vertices[wall_ids].reshape(walls.shape)
    before = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
    after = np.cross(welded[:, 1] - welded[:, 0], welded[:, 2] - welded[:, 0])
    if (np.einsum("ij,ij->i", before, after) < 0).any():
        return walls
    return welded[np.linalg.norm(after, axis=1) > 1e-8]


def _triangle_weights(original, coords):
    """Interpolate split faces on a two-dimensional chart of the original triangle."""
    from contravia.stream.streets import _cross

    a, b = original[:, 1] - original[:, 0], original[:, 2] - original[:, 0]
    winding = _cross(a, b)
    flip = _cross(coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]) * winding < 0
    coords[flip] = coords[flip][:, [0, 2, 1]]
    delta = coords - original[:, :1]
    u = _cross(delta, b[:, None]) / winding[:, None]
    v = _cross(a[:, None], delta) / winding[:, None]
    return np.stack((1 - u - v, u, v), axis=-1)


def _cut_apron(opening, face, roofs, roof_polys, roof_tree):
    """Split a vertical terrain face at openings and below covered bore ceilings."""
    xz = face[:, [0, 2]]
    starts, ends = xz, np.roll(xz, -1, axis=0)
    lengths = np.linalg.norm(ends - starts, axis=1)
    longest = np.argmax(lengths)
    if lengths[longest] == 0:
        return [] if opening.covers(shapely.Point(*xz[0])) else None
    start, end = starts[longest], ends[longest]
    line = shapely.LineString([start, end])
    along = (end - start) / lengths[longest]
    chart = np.column_stack(((xz - start) @ along, face[:, 1]))
    polygon = shapely.Polygon(chart)
    low, high = face[:, 1].min() - 1, face[:, 1].max() + 1
    cuts = []
    for segment in shapely.get_parts(line.intersection(opening)):
        stations = (shapely.get_coordinates(segment) - start) @ along
        if len(stations) >= 2:
            cuts.append(shapely.box(stations.min(), low, stations.max(), high))
    for i in roof_tree.query(line, predicate="intersects"):
        coords = shapely.get_coordinates(line.intersection(roof_polys[i]))
        if len(coords) == 2:
            stations = (coords - start) @ along
            ceiling = _height_on_triangles(
                np.broadcast_to(roofs[i][:, [0, 2]], (2, 3, 2)),
                np.broadcast_to(roofs[i, :, 1], (2, 3)),
                coords,
            )
            if ceiling.max() > low + 1:
                ceiling = np.maximum(ceiling, low)
                cuts.append(shapely.Polygon([
                    [stations[0], low], [stations[1], low],
                    [stations[1], ceiling[1]], [stations[0], ceiling[0]],
                ]))
    if not cuts:
        return None
    if polygon.area == 0:
        return []
    pieces = polygon.difference(shapely.union_all(cuts))
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    coords = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]
    return _triangle_weights(np.broadcast_to(chart, coords.shape), coords)


def cut_ground(opening, channels, faces, *, roofs=None, floor_color=None, floor_surface=0):
    """Cut terrain openings or paint a grade-matched block floor."""
    if floor_color is not None:
        return _paint_ground_floor(opening, channels, faces, floor_color, floor_surface)
    from contravia.stream.streets import _parts

    faces = faces.reshape(-1, 3)
    xz = channels['positions'][faces][..., [0, 2]]
    if roofs is None:
        roofs = np.empty((0, 3, 3))
    roof_polys = shapely.polygons(roofs[..., [0, 2]])
    valid_roof = shapely.area(roof_polys) > 1e-10
    roofs, roof_polys = roofs[valid_roof], roof_polys[valid_roof]
    roof_tree = shapely.STRtree(roof_polys)
    bounds = shapely.total_bounds([opening, *roof_polys])
    low, high = xz.min(axis=1), xz.max(axis=1)
    candidates = np.flatnonzero(((high >= bounds[:2]) & (low <= bounds[2:])).all(axis=1))
    if not len(candidates):
        return channels, faces
    polys = shapely.polygons(xz[candidates])
    planar = shapely.area(polys) > 1e-10
    meets = planar & shapely.intersects(polys, opening)
    cut = candidates[meets]
    keep = np.ones(len(faces), dtype=bool)
    keep[cut] = False
    apron_weights, apron_source = [], []
    for i in candidates[~planar]:
        weights = _cut_apron(opening, channels['positions'][faces[i]], roofs, roof_polys, roof_tree)
        if weights is not None:
            keep[i] = False
            if len(weights):
                apron_weights.append(weights)
                apron_source.extend([i] * len(weights))
    if keep.all():
        return channels, faces
    difference = shapely.difference(polys[meets], opening)
    parts, parents = _parts(difference, cut)
    tris, owners = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
    coords = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]
    source = parents[owners]
    weights = np.concatenate((_triangle_weights(xz[source], coords), *apron_weights))
    source = np.concatenate((source, np.asarray(apron_source, dtype=source.dtype)))
    if not len(source):
        return channels, faces[keep]
    offset = len(channels['positions'])
    result = {}
    for key, values in channels.items():
        sampled = values[faces[source]]
        if values.ndim == 1:
            extra = np.repeat(sampled[:, 0], 3)
        else:
            extra = (weights @ sampled).reshape(-1, values.shape[1])
        result[key] = np.concatenate((values, extra.astype(values.dtype)))
    return result, np.concatenate((faces[keep], np.arange(offset, offset + len(source) * 3).reshape(-1, 3)))


def _paint_ground_floor(opening, channels, faces, floor_color, floor_surface=0):
    """Paint the inside of a block without changing the grade of the terrain."""
    from manifoldx.resources import SURFACE_WATER

    from contravia.stream.streets import _parts

    faces = faces.reshape(-1, 3)
    xz = channels['positions'][faces][..., [0, 2]]
    bounds = np.array(opening.bounds)
    low, high = xz.min(axis=1), xz.max(axis=1)
    candidates = np.flatnonzero(((high >= bounds[:2]) & (low <= bounds[2:])).all(axis=1))
    candidates = candidates[channels["surfaces"][faces[candidates, 0]] != SURFACE_WATER]
    if not len(candidates):
        return channels, faces
    polys = shapely.polygons(xz[candidates])
    meets = (shapely.area(polys) > 1e-10) & shapely.intersects(polys, opening)
    cut = candidates[meets]
    if not len(cut):
        return channels, faces
    keep = np.ones(len(faces), dtype=bool)
    keep[cut] = False
    outside = shapely.difference(polys[meets], opening)
    inside = shapely.intersection(polys[meets], opening)
    shapes = np.concatenate((outside, inside))
    source_faces = np.tile(cut, 2)
    parts, parents = _parts(shapes, np.arange(len(shapes)))
    tris, owners = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
    if not len(tris):
        return channels, faces[keep]
    coords = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]
    source = source_faces[parents[owners]]
    weights = _triangle_weights(xz[source], coords)
    offset = len(channels['positions'])
    painted = np.repeat(parents[owners] >= len(cut), 3)
    result = {}
    for key, values in channels.items():
        sampled = values[faces[source]]
        if values.ndim == 1:
            extra = np.repeat(sampled[:, 0], 3)
        else:
            extra = (weights @ sampled).reshape(-1, values.shape[1])
        if key == "colors":
            extra[painted] = floor_color
        elif key == "surfaces":
            extra[painted] = floor_surface
        elif key == "weights":
            extra[painted] = 0
        result[key] = np.concatenate((values, extra.astype(values.dtype)))
    return result, np.concatenate((faces[keep], np.arange(offset, offset + coords.size // 2).reshape(-1, 3)))
