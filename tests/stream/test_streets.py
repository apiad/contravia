"""Verify the world-space street top through meshes and the driving height API."""

import os
from concurrent.futures import ThreadPoolExecutor
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import pytest
import shapely

from contravia.street_alignment import Alignment
from contravia.stream.streets import StreetSurface, _hits


class Ground:
    cell = 20
    origin = (0, 0)

    def node_box(self, level, a, b):
        side = self.cell * (1 << level)
        return a * side, b * side, side

    def height(self, x, z, near=None):
        return 2 + np.asarray(x) * 0.02 + np.asarray(z) * 0.01 + np.asarray(x) * np.asarray(z) * 0.0007


class Graph:
    """A small in-memory graph implementing the same signed mouth contract."""

    def __init__(self, nodes, lines):
        self.nodes = {str(i): {"xz": p, "mouths": []} for i, p in enumerate(nodes)}
        self.lines = {}
        self.knots = {}
        for ref, (i, j, knots, tags) in enumerate(lines, 1):
            tags = dict(tags)
            width = tags.pop("width", 8)
            layer = tags.pop("layer", 0)
            structure = "bridge" if layer > 0 else "tunnel" if layer < 0 else "none"
            osm = {"highway": "secondary", "shoulder": "no", **tags}
            profile = dict(width_m=width, lanes_forward_osm=None, lanes_backward_osm=None, lanes_osm=None,
                           lanes_forward=1, lanes_backward=1, structure=structure, layer=layer, osm=osm)
            self.lines[ref] = ({"a": str(i), "b": str(j)}, Alignment([nodes[i], *knots, nodes[j]]), profile)
            self.knots[ref] = knots
            self.nodes[str(i)]["mouths"].append(ref)
            self.nodes[str(j)]["mouths"].append(-ref)

    def sidewalk_profiles(self):
        from contravia.stream.sidewalk_profile import resolve

        return resolve(
            [dict(edge, knots=self.knots[i + 1], profile=i)
             for i, (edge, _, _) in enumerate(self.lines.values())],
            [profile for _, _, profile in self.lines.values()], self.nodes,
        )

    def alignment(self, ref):
        return self.lines[abs(ref)][1]

    def edge(self, ref):
        return self.lines[abs(ref)][0]

    def profile(self, ref):
        return self.lines[abs(ref)][2]

    def query(self, bounds, level):
        return tuple(self.lines)


@pytest.mark.parametrize("tags", [{}, {"shoulder": "both"}, {"shoulder:right": "unpaved"}])
def test_streets_do_not_generate_gravel_shoulders(tags):
    from contravia.stream.street_section import ASPHALT, GRAVEL, packed_section

    profile = Graph([(0, 0), (0, 20)], [(0, 1, [], {})]).profile(1)
    profile["osm"] = {"highway": "secondary", **tags}
    bands, road = packed_section(profile)
    assert (bands[0].left, bands[-1].right) == (-4, 4)
    assert road == ASPHALT and all(b.color != GRAVEL for b in bands)


@pytest.mark.parametrize("unpaved", [True, False])
def test_old_shoulders_match_the_road_and_still_meet_packed_mouths(unpaved):
    from contravia.stream.street_section import ASPHALT, GRAVEL, packed_section

    road = GRAVEL if unpaved else ASPHALT
    profile = {"width_m": 8, "road_color": list(road), "bands": [
        [left, right, list(color), [0, 0], False]
        for left, right, color in [(-4.8, -4, GRAVEL), (-4, 4, road), (4, 4.8, GRAVEL)]
    ]}
    bands, color = packed_section(profile)
    assert color == road and all(b.color == road for b in bands)
    assert (bands[0].left, bands[-1].right) == (-4.8, 4.8)


def triangles(surface, level, a, b):
    mesh = surface.mesh(level, a, b, structures=False)
    assert mesh is not None
    assert np.isfinite(mesh.normals).all()
    assert (mesh.normals[:, 1] > 0).all()
    x, z, _ = surface.terrain.node_box(level, a, b)
    return mesh.positions[mesh.indices].reshape(-1, 3, 3).astype(float) + [x, 0, z]


def assert_single_ownership(mesh):
    polys = shapely.polygons(mesh[..., [0, 2]])
    assert sum(shapely.area(polys)) == pytest.approx(shapely.union_all(polys).area, abs=1e-4)


@pytest.mark.parametrize("fine, coarse, border", [(0, 0, 20), (0, 1, 40), (1, 2, 80)])
def test_shared_border_at_multiple_lods(fine, coarse, border):
    graph = Graph([(0, 12), (130, 9)], [(0, 1, [(24, 16), (39, 12), (80, 14)], {})])
    surface = StreetSurface(Ground(), graph)
    left = triangles(surface, fine, border // (20 << fine) - 1, 0)
    right = triangles(surface, coarse, border // (20 << coarse), 0)
    matched = 0
    for z in np.arange(5, 23, 0.05):
        a = _hits(left, (border, z))
        b = _hits(right, (border, z))
        assert bool(len(a)) == bool(len(b))
        if len(a):
            matched += 1
            assert np.max(abs(a - b[0])) < 0.001
            assert surface.height(border, z) == pytest.approx(a[0], abs=0.001)
    assert matched > 100


@pytest.mark.parametrize("layer", [-1, 1])
def test_structure_deck_shares_its_indexable_edges_at_mixed_lod(layer):
    graph = Graph([(5, 12), (100, 12)], [(0, 1, [], {"layer": layer})])
    surface = StreetSurface(Ground(), graph)

    def edges(mesh):
        sides = mesh[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
        boundary = sides[np.isclose(sides[:, :, 0], 40).all(axis=1)]
        return {
            tuple(sorted(tuple(point) for point in edge))
            for edge in np.rint(boundary[:, :, 1:] * 1000).astype(int)
        }

    fine = edges(triangles(surface, 0, 1, 0))
    coarse = edges(triangles(surface, 1, 1, 0))
    assert len(fine) > 1
    assert fine == coarse


@pytest.mark.parametrize("angles", [(0, 90, 180), (0, 90, 180, 270), (8, 63, 180, 240),
                                     (11, 34, 141, 230, 327), (8, 15, 73, 176, 230, 300)])
def test_ordered_intersections_have_one_continuous_top(angles):
    center = (20, 20)
    nodes = [center] + [(20 + 55 * cos(radians(a)), 20 + 55 * sin(radians(a))) for a in angles]
    surface = StreetSurface(Ground(), Graph(nodes, [(0, i, [], {}) for i in range(1, len(nodes))]))
    assert_single_ownership(triangles(surface, 2, 0, 0))
    for ref in range(1, len(nodes)):
        curve = surface.graph.alignment(ref)
        s = surface._cut(ref)
        xz, _ = curve.sample([s - 0.001, s, s + 0.001])
        y = surface.height(*xz.T)
        assert np.max(abs(np.diff(y))) < 0.001
        assert np.all(y > Ground().height(*xz.T))
    assert surface.height(*center) == pytest.approx(Ground().height(*center) + 0.1)


def test_detached_carriageways_cross_via_a_distinct_link():
    graph = Graph([(5, 12), (20, 12), (55, 12), (5, 43), (20, 43), (55, 43), (20, 5), (20, 55)],
                  [(0, 1, [], {}), (1, 2, [], {}), (3, 4, [], {}), (4, 5, [], {}),
                   (6, 1, [], {}), (1, 4, [], {}), (4, 7, [], {})])
    surface = StreetSurface(Ground(), graph)
    assert_single_ownership(triangles(surface, 2, 0, 0))
    assert surface.height(20, 25) > Ground().height(20, 25)
    assert surface.height(37, 25) == Ground().height(37, 25)


def test_ring_keeps_its_island_and_joins_the_access():
    from math import tau

    ring = [(40 + 25 * cos(i * tau / 8), 40 + 25 * sin(i * tau / 8)) for i in range(8)]
    graph = Graph([*ring, (95, 40)], [(i, (i + 1) % 8, [], {"junction": "roundabout"}) for i in range(8)]
                  + [(0, 8, [], {})])
    surface = StreetSurface(Ground(), graph)
    assert_single_ownership(triangles(surface, 3, 0, 0))
    assert surface.height(40, 40) == Ground().height(40, 40)
    assert surface.height(65, 40) > Ground().height(65, 40)
    assert surface.height(95, 40) > Ground().height(95, 40)
    assert surface.height(95.01, 40) == Ground().height(95.01, 40)


def test_height_selects_a_deck_and_can_sample_arrays_in_parallel():
    graph = Graph([(0, 10), (40, 10), (20, 0), (20, 40), (20, 0), (20, 40)],
                  [(0, 1, [], {}), (2, 3, [], {"layer": 1}), (4, 5, [], {"layer": -1})])
    surface = StreetSurface(Ground(), graph)
    ground = Ground().height(20, 10)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda y: surface.height(20, 10, near=ground + y), [-5, 0, 5]))
    np.testing.assert_allclose(result, ground + np.array([-8.4, 0.1, 5.1]))
    assert surface.height(20, 10) == pytest.approx(result[-1])
    np.testing.assert_allclose(surface.height([[20], [60]], [10, 12], near=ground),
                               [np.array([surface.height(20, z, near=ground) for z in [10, 12]]),
                                Ground().height(60, np.array([10, 12]))])


def test_wide_bands_enter_cells_with_no_centerline():
    graph = Graph([(2, 12), (2, 76)], [(0, 1, [], {"width": 42, "sidewalk": "both"})])
    surface = StreetSurface(Ground(), graph)
    mesh = triangles(surface, 0, 1, 2)
    assert _hits(mesh, (21, 43)).size
    assert surface.height(21, 43) == pytest.approx(_hits(mesh, (21, 43))[0], abs=0.001)
    assert surface.height(30, 43) == Ground().height(30, 43)


@pytest.fixture(scope="module")
def varadero():
    from contravia.stream.world import Terrain

    path = os.environ.get("CONTRAVIA_STREET_PILOT")
    if not path:
        pytest.skip("Set CONTRAVIA_STREET_PILOT to the folder containing island.ctr and streets.ctg")
    ground = Terrain(Path(path) / "island.ctr")
    try:
        yield StreetSurface(ground, ground.streets)
    finally:
        ground.close()


def _assert_matches_mesh(surface, points, heights):
    ground = surface.terrain
    cells = np.floor(points / ground.cell - ground.origin).astype(int)
    meshes = {(a, b): triangles(surface, 0, a, b) for a, b in set(map(tuple, cells))}
    for p, y, (a, b) in zip(points, heights, cells):
        assert min(abs(_hits(meshes[a, b], p) - y)) < 0.001


def test_varadero_six_mouth_crossing_preserves_the_real_short_link(varadero):
    graph = varadero.graph
    mouths = graph.nodes["353819520"]["mouths"]
    assert len(mouths) == 6
    ref = min(mouths, key=lambda ref: graph.alignment(ref).length)
    curve = graph.alignment(ref)
    assert curve.length == pytest.approx(5.81, abs=0.01)
    assert curve.length - varadero._cut(ref) - varadero._cut(-ref) > 2
    points, _ = curve.sample(np.linspace(0, curve.length, 121))
    ys = varadero.height(*points.T)
    _assert_matches_mesh(varadero, points, ys)
    assert np.max(abs(np.diff(ys))) < 0.05


def test_varadero_bascule_approaches_and_underpasses(varadero):
    graph = varadero.graph
    refs = graph.query((110180, -400, 110600, 30), 0)
    decks = [ref for ref in refs if graph.profile(ref)["osm"].get("bridge") == "movable"]
    assert len(decks) == 2

    def inside_mouth(ref):
        curve = graph.alignment(ref)
        s = 0.01 if ref > 0 else curve.length - 0.01
        return curve.sample([s])[0][0]

    for ref in decks:
        edge = graph.edge(ref)
        for node, mouth in ((edge["a"], ref), (edge["b"], -ref)):
            approach, = [r for r in graph.nodes[node]["mouths"] if r != mouth]
            points = np.array([inside_mouth(approach), graph.nodes[node]["xz"], inside_mouth(mouth)])
            ys = varadero.height(*points.T)
            assert np.ptp(ys) < 0.05
            _assert_matches_mesh(varadero, points, ys)

        curve = graph.alignment(ref)
        axis = shapely.LineString(curve.sample(curve.stations(0.5))[0])
        crossings = []
        for other in graph.query(axis.bounds, 0):
            if graph.profile(other)["structure"] != "none":
                continue
            curve = graph.alignment(other)
            underpass = shapely.LineString(curve.sample(curve.stations(0.5))[0])
            crossing = axis.intersection(underpass)
            if axis.crosses(underpass) and crossing.geom_type == "Point":
                crossings.append((crossing.x, crossing.y))
        assert len(crossings) == 2
        for x, z in crossings:
            ground = varadero.terrain.height(x, z)
            low = varadero.height(x, z, near=ground)
            high = varadero.height(x, z, near=ground + 5)
            assert low == pytest.approx(ground, abs=0.2)
            assert high - low > 4.9
            _assert_matches_mesh(varadero, np.array([[x, z], [x, z]]), [low, high])


@pytest.mark.parametrize("layer", [1, -1])
def test_structure_joins_explicit_approaches_at_shared_nodes(layer):
    graph = Graph([(0, 10), (40, 10), (80, 10), (120, 10), (60, 0), (60, 20)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": layer}), (2, 3, [], {}), (4, 5, [], {})])
    surface = StreetSurface(Ground(), graph)
    for endpoint in (40, 80):
        xs = np.asarray([endpoint - 0.01, endpoint, endpoint + 0.01])
        ys = surface.height(xs, 10)
        assert np.ptp(ys) < 0.05
        for x, y in zip(xs, ys):
            mesh = triangles(surface, 0, int(x // 20), 0)
            assert np.min(np.abs(_hits(mesh, (x, 10)) - y)) < 0.001
    base = Ground().height(60, 10) + 0.1
    assert surface.height(60, 10, near=base) == pytest.approx(base)
    deck = base + (5 if layer > 0 else -8.5)
    assert surface.height(60, 10, near=deck) == pytest.approx(deck)


def test_tagged_section_boxes_measured_width_and_slopes_kerbs_at_both_lods():
    from contravia.stream.street_section import MEDIAN, PAVEMENT

    graph = Graph([(0, 10), (100, 10)], [(0, 1, [], {"width": 10, "median": "raised", "sidewalk": "right"})])
    surface = StreetSurface(Ground(), graph)
    bands, _ = surface._section(1)
    assert bands[0].left == -5
    assert bands[-1].right == pytest.approx(6.8)
    assert any(band.color == MEDIAN for band in bands)
    mesh = surface.mesh(0, 2, 0)
    assert np.any(np.all(np.isclose(mesh.colors, PAVEMENT), axis=1))
    fine = triangles(surface, 0, 1, 0)
    coarse = triangles(surface, 1, 1, 0)
    for z in np.arange(14.98, 16.799, 0.01):
        a = _hits(fine, (40, z))[0]
        b = _hits(coarse, (40, z))[0]
        assert a == pytest.approx(b, abs=0.001)
    zs = np.arange(14.98, 15.18, 0.01)
    assert np.max(abs(np.diff(surface.height(40, zs)))) < 0.05

    graph.profile(1)["lanes_backward"] = 0
    assert all(band.color != MEDIAN for band in StreetSurface(Ground(), graph)._section(1)[0])


def test_route_height_follows_the_approach_and_selects_the_routed_deck():
    graph = Graph([(0, 10), (40, 10), (80, 10), (60, 0), (60, 20)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": 1}), (3, 4, [], {})])
    surface = StreetSurface(Ground(), graph)
    for ref, stations in ((1, [0, 20, 40]), (2, [0, 20, 40]), (3, [0, 10, 20])):
        positions, _ = graph.alignment(ref).sample(stations)
        route = surface.route_height(-ref, stations, positions)
        mesh = surface.height(*positions.T, near=route)
        np.testing.assert_allclose(route, mesh, atol=0.001)
    same_xz = np.array([[60, 10]])
    upper = surface.route_height(2, [20], same_xz)
    lower = surface.route_height(3, [10], same_xz)
    np.testing.assert_allclose(upper - lower, 5)
    assert surface.route_height(2, [], np.empty((0, 2))).size == 0


def _assert_cross_section(surface, center, outward, width):
    normal = np.array([-outward[1], outward[0]])
    center = np.asarray(center)
    points = center + np.linspace(-width / 2 + 0.06, width / 2 - 0.06, 41)[:, None] * normal
    ground = surface.terrain
    cells = np.floor(points / ground.cell - ground.origin).astype(int)
    meshes = {(a, b): triangles(surface, 0, a, b) for a, b in set(map(tuple, cells))}
    for point, (a, b) in zip(points, cells):
        assert len(_hits(meshes[a, b], point)), f"Missing road coverage at {point}"


def test_oblique_tee_keeps_the_through_road_full_width():
    graph = Graph([(10, 10), (55, 10), (-45, 11), (20, 50)],
                  [(0, 1, [], {}), (0, 2, [], {}), (0, 3, [], {})])
    _assert_cross_section(StreetSurface(Ground(), graph), (10, 10), (1, 0), 8)


def test_industria_keeps_both_real_loop_junctions_full_width():
    from contravia.stream.world import Terrain

    path = os.environ.get("CONTRAVIA_INDUSTRIA_PILOT")
    if not path:
        pytest.skip("Set CONTRAVIA_INDUSTRIA_PILOT to an island pack with the Industria junctions")
    with_terrain = Terrain(Path(path) / "island.ctr")
    try:
        graph = with_terrain.streets
        surface = StreetSurface(with_terrain, graph)
        for node_id in ("258739885", "258739882"):
            node = graph.nodes[node_id]
            assert len(node["mouths"]) == 3
            through, = [ref for ref in node["mouths"] if ref > 0 and graph.profile(ref)["osm"].get("name") == "Industria"]
            curve = graph.alignment(through)
            _, tangent = curve.sample([0])
            _assert_cross_section(surface, node["xz"], tangent[0], graph.profile(through)["width_m"])
    finally:
        with_terrain.close()


def test_grade_offset_uses_supplied_stations_and_length_without_terrain_or_alignment(monkeypatch):
    graph = Graph([(0, 10), (40, 10), (80, 10)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": -1})])
    surface = StreetSurface(None, graph)

    def unexpected_alignment(_):
        pytest.fail("The map supplies the alignment length")

    monkeypatch.setattr(surface, "_alignment", unexpected_alignment)
    np.testing.assert_allclose(surface.grade_offset(-1, [0, 20, 40], 40), [0, -5.3125, -8.5])
    np.testing.assert_allclose(surface.grade_offset(2, [0, 20, 40], 40), [-8.5, -8.5, -8.5])


def test_scatter_checks_the_footprint_and_the_height_of_each_deck():
    graph = Graph([(0, 10), (80, 10), (80, 90), (0, 40), (40, 40), (0, 65), (40, 65)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": 1}),
                   (3, 4, [], {"layer": 1}), (5, 6, [], {"layer": -1})])
    surface = StreetSurface(Ground(), graph)
    xz = np.array([
        [12, 10],  # asphalt
        [12, 15],  # trunk reaches over the road edge
        [12, 16],  # verge
        [20, 40],  # below an isolated bridge
        [20, 65],  # above an isolated tunnel
        [36, 10],  # low end of the ramp
        [74, 10],  # high end of the same approach
        [20, 40],  # at the bridge deck
    ], dtype=float)
    y = Ground().height(*xz.T)
    y[-1] += 5
    radii = [0, 1.2, 1.2, 0, 0, 0, 0, 0]
    expected = [False, False, True, True, True, False, True, False]
    np.testing.assert_array_equal(surface.scatter_clear(xz, y, radii, 1.5), expected)


def test_granma_drive_scatter():
    """Run with CONTRAVIA_GRANMA_DATA and CONTRAVIA_GRANMA_ROUTE, using the recorded drive JSON."""
    import json
    from time import perf_counter

    from contravia.stream.forest import Forest, TRUNK_RADII
    from contravia.stream.world import Terrain

    data = os.environ.get("CONTRAVIA_GRANMA_DATA")
    route_file = os.environ.get("CONTRAVIA_GRANMA_ROUTE")
    if not data or not route_file:
        pytest.skip("Set CONTRAVIA_GRANMA_DATA and CONTRAVIA_GRANMA_ROUTE to replay the recorded Granma drive")
    route = np.asarray(json.loads(Path(route_file).read_text())["Granma"])
    assert len(route) == 57
    ground = Terrain(Path(data) / "island.ctr")
    surface = StreetSurface(ground, ground.streets)
    forest = Forest(None, ground)
    try:
        # A one-node halo includes plants rooted beside the route's node boundaries.
        x0, z0 = np.floor(route.min(axis=0) / ground.cell).astype(int) - ground.origin - 1
        x1, z1 = np.floor(route.max(axis=0) / ground.cell).astype(int) - ground.origin + 1
        nodes = [(0, a, b) for a in range(x0, x1 + 1) for b in range(z0, z1 + 1)]
        assert len(nodes) <= 24
        eye = (603869, ground.height(603869, 300474), 300474)
        drive = shapely.LineString(route)
        mesh = [surface.mesh(*node) for node in nodes]
        road = shapely.union_all(np.concatenate([
            shapely.polygons(road_mesh.positions[road_mesh.indices].reshape(-1, 3, 3)[..., [0, 2]]
                             + ground.node_box(*node)[:2])
            for node, road_mesh in zip(nodes, mesh) if road_mesh is not None
        ]))

        def scatter(clear):
            forest.scatter_clear = clear
            started = perf_counter()
            plants = [forest._grow(node, eye)[0] for node in nodes]
            elapsed = (perf_counter() - started) * 1000
            trees = [stand.t for stand, _ in plants if stand is not None]
            trunks = np.concatenate([t.xz for t in trees])
            radii = np.concatenate([TRUNK_RADII[t.species] * t.scale for t in trees])
            grass = np.concatenate([g[:, [0, 2]] for _, g in plants])
            return trunks, radii, grass, elapsed

        # Warm the shared mesh and vegetation resources equally before measuring.
        scatter(None)
        before, after = scatter(None), scatter(surface.scatter_clear)
        stats = []
        for trunks, radii, grass, elapsed in (before, after):
            tree_points, grass_points = shapely.points(trunks), shapely.points(grass)
            tree_near = shapely.distance(drive, tree_points) < 15
            grass_near = shapely.distance(drive, grass_points) < 15
            tree_dist = shapely.distance(road, tree_points)
            grass_dist = shapely.distance(road, grass_points)
            # Compare to the generated road mesh independently of the scatter query.
            stats.append((np.count_nonzero(tree_near & (tree_dist <= radii)),
                          np.count_nonzero(grass_near & (grass_dist < 0.001)),
                          np.count_nonzero(tree_near & (tree_dist > 4)),
                          np.count_nonzero(grass_near & (grass_dist > 2))))
            print(f"{len(nodes)} nodes: {len(trunks)} trees, {len(grass)} grass patches, {elapsed:.1f} ms; "
                  f"trunk and grass hits, then clear verge counts: {stats[-1]}")
        assert min(stats[0][:2]) > 0
        assert stats[1][:2] == (0, 0)
        assert stats[1][2:] == stats[0][2:]
        assert min(stats[1][2:]) > 0
        again = scatter(surface.scatter_clear)
        for actual, expected in zip(again[:3], after[:3]):
            np.testing.assert_array_equal(actual, expected)
    finally:
        forest.close()
        ground.close()


def test_packed_through_band_keeps_measured_width_and_excludes_sidewalks():
    from contravia.stream.road_network import normalize
    from contravia.stream.street_section import PAVEMENT

    graph = Graph([(10, 10), (55, 10), (-45, 11), (20, 50), (4, -30)], [
        (0, 1, [], {"width": 14.2, "sidewalk": "both"}),
        (0, 2, [], {"width": 14.2, "sidewalk": "both"}),
        (0, 3, [], {"width": 4}),
        (0, 4, [], {"width": 4}),
    ])
    graph.road_rules = 1
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    report = normalize({"edges": edges, "profiles": profiles, "nodes": graph.nodes})
    junction = graph.nodes["0"]["junction"]
    assert report["junctions"] == 1
    assert {movement[0] for movement in junction["movements"]} == {-1, -2, -3, -4}
    for rings in junction["boundaries"]:
        polygon = shapely.Polygon(rings[0], rings[1:])
        assert polygon.is_valid and polygon.exterior.is_ccw
        assert all(not ring.is_ccw for ring in polygon.interiors)
    surface = StreetSurface(Ground(), graph)
    for x in (4, 7, 10, 13, 16):
        _assert_cross_section(surface, (x, 10 + max(0, 10 - x) / 55), (1, 0), 14.2)
    left, right = surface.corridor_boundaries(1)
    mouth = next(mouth for mouth in junction["mouths"] if mouth[0] == 1)
    assert left[0, 0] == right[-1, 0] == mouth[2]
    np.testing.assert_allclose(left[0, [1, 3]], mouth[4], atol=0.001)
    np.testing.assert_allclose(right[-1, [1, 3]], mouth[5], atol=0.001)
    assert (np.diff(left[:, 0]) > 0).all() and (np.diff(right[:, 0]) < 0).all()
    _, colors = surface._triangles((0, 0, 20, 20), 0, contact=True)
    assert not np.any(np.all(np.isclose(colors, PAVEMENT), axis=1))


def test_vehicle_envelope_checks_steering_and_body_clearance():
    from contravia.stream.road_validation import check_movement, stock_car

    car = stock_car()
    straight = [[0, 0], [3, 0], [6, 0], [9, 0]]
    assert check_movement(straight, shapely.box(-10, -5, 20, 5), car) is None
    assert check_movement(straight, shapely.box(-10, -0.5, 20, 5), car) == "swept_footprint"
    turn = [[0, 0], [0.5, 0], [1, 0.5], [1, 1]]
    assert check_movement(turn, shapely.box(-10, -5, 20, 5), car) == "steering_radius"


def test_longer_reservation_only_replaces_geometry_when_it_adds_valid_turns():
    from contravia.stream.road_network import _resolve_junction, resolve_junction
    from contravia.stream.road_validation import stock_car

    graph = Graph([(0, 0), (55, 0), (-45, 0), (5, 35), (-4, -40)], [
        (0, 1, [], {"width": 12, "lanes": "2"}),
        (0, 2, [], {"width": 12, "lanes": "2"}),
        (0, 3, [], {"width": 12, "lanes": "2"}),
        (0, 4, [], {"width": 12, "lanes": "2"}),
    ])
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    stock = stock_car()
    base = _resolve_junction(graph.nodes["0"], edges, profiles, graph.nodes, None, stock)
    result = resolve_junction(graph.nodes["0"], edges, profiles, graph.nodes, vehicle=stock)

    def valid(junction):
        return {tuple(move[:4]) for move in junction["movements"] if move[6] is None}

    assert valid(base) < valid(result)
    assert result["extra_reserve_m"] in (2, 4)
    for _, cut, _, length, _, _ in result["mouths"]:
        assert 2 * cut < length



def test_two_arm_bend_can_reserve_room_for_a_legal_continuation():
    from contravia.stream.road_network import _resolve_junction, resolve_junction
    from contravia.stream.road_validation import stock_car

    graph = Graph([(0, 0), (50, 0), (0, 50)], [
        (0, 1, [], {"width": 7.6, "shoulder": "paved"}),
        (0, 2, [], {"width": 7.6, "shoulder": "paved"}),
    ])
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    stock = stock_car()
    node = graph.nodes["0"]
    original = _resolve_junction(node, edges, profiles, graph.nodes, None, stock)
    result = resolve_junction(node, edges, profiles, graph.nodes, vehicle=stock)

    assert all(move[6] == "steering_radius" for move in original["movements"])
    assert {(move[0], move[2]) for move in result["movements"] if move[6] is None} == {
        (-1, 2), (-2, 1),
    }
    assert all(2 * cut < length for _, cut, _, length, _, _ in result["mouths"])


def test_compound_junction_keeps_the_short_link_and_service_destination():
    from contravia.stream.road_network import normalize
    from contravia.stream.routing import Router

    graph = Graph([(0, 0), (3.4, 0), (-50, 0), (50, 0), (0, 40), (3.4, -40), (3.4, 4)], [
        (0, 1, [], {"width": 10}),
        (2, 0, [], {"width": 10}),
        (1, 3, [], {"width": 10}),
        (0, 4, [], {"width": 4}),
        (1, 5, [], {"width": 8}),
        (1, 6, [], {"width": 4, "highway": "service"}),
    ])
    graph.road_rules = 3
    graph.turn_rules = ()
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles:
        profile.update(general_access=True, forward=True, backward=True)
    stats = normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    compound = graph.nodes["0"]["compound"]
    assert stats["compounds"] == {"constructed": 1}
    assert compound["nodes"] == ["0", "1"]
    assert compound["external_mouths"] == [("0", -2), ("0", 4), ("1", 3), ("1", 5), ("1", 6)]
    (ref, start, end, length), = compound["internal_links"]
    assert ref == 1 and length == pytest.approx(end - start)
    assert 0 < start < end < graph.alignment(ref).length
    assert edges[ref - 1]["compound_owner"] == "0"
    assert graph.nodes["6"]["mouths"] == [-6]

    for rings in compound["boundaries"]:
        polygon = shapely.Polygon(rings[0], rings[1:])
        assert polygon.is_valid and polygon.exterior.is_ccw
        assert all(not ring.is_ccw for ring in polygon.interiors)

    for ref, edge in enumerate(edges, 1):
        _, alignment, profile = graph.lines[ref]
        graph.lines[ref] = edge, alignment, profile
    surface = StreetSurface(Ground(), graph)
    assert surface.ground_corridor_boundary(1) is None
    assert surface.ground_junction_boundary("1") is None
    owner, rings, approaches = surface.ground_junction_boundary("0")
    assert owner == "0" and rings
    for polygon in rings:
        assert shapely.LinearRing(polygon[0][:, [0, 2]]).is_ccw
    for _, ref, station, mouth, _ in approaches:
        ident, (left, right) = surface.ground_corridor_boundary(ref)
        assert ident == abs(ref)
        ends = np.stack((left[0], right[-1])) if ref > 0 else np.stack((right[0], left[-1]))
        np.testing.assert_allclose(ends[:, 0], station, atol=0.001)
        np.testing.assert_allclose(ends[:, 1:], mouth, atol=0.001)

    router = Router(graph)
    route = router.route((-30, 0), (32, 0))
    assert route is not None
    np.testing.assert_allclose(route[[0, -1]], [(-30, 0), (32, 0)])
    assert router.route((3.4, -30), (3.4, 3.5)) is not None

    # The geometrically reachable corridor must disappear when the far
    # junction accepts only a different lane on the short internal link.
    far = graph.nodes["1"]["junction"]
    far["movements"] = [
        (*move[:1], move[1] + 10, *move[2:]) if move[0] == 1 else move
        for move in far["movements"]
    ]
    assert router.route((-30, 0), (32, 0)) is None


def test_vehicle_envelope_detects_a_corner_obstacle_between_sampled_poses():
    from contravia.stream.road_validation import Envelope, check_movement

    car = Envelope(front=3.58, rear=0.87, half_width=0.99, minimum_radius=3.829643381344628)
    controls = [[0, 0], [4, 0], [8, 4], [8, 8]]
    road = shapely.box(-10, -10, 20, 20)
    obstacle = shapely.Point(9.04169725, 11.47687752).buffer(0.0003)
    assert check_movement(controls, road, car) is None
    assert check_movement(controls, road.difference(obstacle), car) == "swept_footprint"


def test_taper_keeps_measured_narrowing_and_brings_a_new_lane_from_zero():
    from contravia.stream.road_network import normalize

    graph = Graph([(0, 0), (-80, 0), (80, 0)], [
        (1, 0, [], {"width": 8}),
        (0, 2, [], {"width": 12}),
    ])
    profiles = [graph.profile(ref) for ref in graph.lines]
    profiles[0].update(width_source="osm", lanes_osm=2)
    profiles[1].update(width_source="inferred", lanes_osm=3, lanes_forward=2)
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    junction = graph.nodes["0"]["junction"]
    taper = junction["transition"]
    assert taper["anchor_ref"] == -1
    stations, centers, bounds, lanes = zip(*taper["profiles"])
    stations, centers, bounds, lanes = map(np.asarray, (stations, centers, bounds, lanes))
    assert np.all(np.diff(stations) > 0) and np.max(np.diff(stations)) <= 0.51
    widths = bounds[:, 1] - bounds[:, 0]
    np.testing.assert_allclose(widths[centers[:, 0] <= 0], 8)
    np.testing.assert_allclose(sorted(widths[[0, -1]]), [8, 12])
    assert np.all((widths >= 8) & (widths <= 12))
    lane_widths = lanes[..., 1] - lanes[..., 0]
    assert np.all(lane_widths >= 0)
    assert np.count_nonzero(lane_widths == 0) > 0
    assert np.all(np.sum(lane_widths == 0, axis=1) <= 1)
    assert np.allclose(lane_widths.sum(axis=1), widths)


def test_packed_double_left_keeps_inside_and_outside_lane_pairs():
    from contravia.stream.road_network import normalize

    graph = Graph([(-150, 0), (0, 0), (0, -150)], [
        (0, 1, [], {"width": 14, "turn:lanes": "left|left"}),
        (1, 2, [], {"width": 14}),
    ])
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles:
        profile.update(forward=True, backward=False, lanes_forward=2, lanes_backward=0, lanes_osm=2)
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    turns = [move for move in graph.nodes["1"]["junction"]["movements"] if move[6] is None]
    assert [move[:4] for move in turns] == [(1, 0, 2, 0), (1, 1, 2, 1)]
    t = np.linspace(0, 1, 100)[:, None]
    u = 1 - t
    weights = np.concatenate((u**3, 3 * t * u**2, 3 * t**2 * u, t**3), axis=1)
    inner, outer = [shapely.LineString(weights @ move[4]) for move in turns]
    assert inner.length < outer.length
    assert inner.distance(outer) > 2


def test_packed_two_lane_roundabout_retains_two_ordered_complete_laps():
    from contravia.stream.road_network import normalize

    n = 12
    ring = [(50 * cos(radians(360 * i / n)), 50 * sin(radians(360 * i / n))) for i in range(n)]
    graph = Graph(ring, [(i, (i + 1) % n, [], {"junction": "roundabout"}) for i in range(n)])
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles:
        profile.update(forward=True, backward=False, lanes_forward=2, lanes_backward=0, lanes_osm=2)
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    result = normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    assert result["compounds"] == {}
    for i in range(n):
        node = graph.nodes[str(i)]
        valid = {move[:4] for move in node["junction"]["movements"] if move[6] is None}
        assert valid == {(i or n, lane, i + 1, lane) for lane in (0, 1)}


def test_packed_projected_crossing_does_not_invent_a_turn_between_levels():
    from contravia.stream.road_network import normalize
    from contravia.stream.routing import Router

    graph = Graph([(-40, 0), (40, 0), (0, -40), (0, 40)], [
        (0, 1, [], {"width": 8}),
        (2, 3, [], {"width": 8, "layer": 1}),
    ])
    graph.road_rules = 4
    graph.turn_rules = ()
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles:
        profile.update(forward=True, backward=True, general_access=True)
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    for ref, edge in enumerate(edges, 1):
        _, alignment, profile = graph.lines[ref]
        graph.lines[ref] = edge, alignment, profile
    normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    router = Router(graph)
    assert router.route((-30, 0), (30, 0)) is not None
    assert router.route((-30, 0), (0, 30)) is None
    surface = StreetSurface(Ground(), graph)
    assert surface.ground_corridor_boundary(1) is not None
    assert surface.ground_corridor_boundary(2) is None


def test_reservation_retries_with_unequal_tangent_arms_on_a_skew_service_crossing():
    from contravia.stream.road_network import resolve_junction
    from contravia.stream.road_validation import stock_car

    graph = Graph([(0, 0), (17.83, 23.78), (-9.44, -12.62), (-3.62, 2.55), (37.57, -26.32)], [
        (1, 0, [], {"highway": "service", "width": 4}),
        (0, 2, [], {"highway": "service", "width": 4}),
        (3, 0, [], {"highway": "service", "width": 4}),
        (0, 4, [], {"highway": "service", "width": 4}),
    ])
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles[:2]:
        profile.update(lanes_forward=1, lanes_backward=0, lanes_osm=1)
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    junction = resolve_junction(graph.nodes["0"], edges, profiles, graph.nodes, vehicle=stock_car())

    move, = (move for move in junction["movements"] if move[:4] == (-4, 0, 2, 0))
    assert move[6] is None
    p, q, r, s = np.asarray(move[4])
    assert np.linalg.norm(q - p) != pytest.approx(np.linalg.norm(s - r))


def test_quinta_west_uses_its_own_ramp_grade_under_an_overlapping_shoulder(varadero):
    start = [-5339.170795, 662.629514]
    end = [-5338.890137, 662.392147]
    points = np.linspace(start, end, 31)
    heights = varadero.height(*points.T, near=-4.5)
    assert np.max(np.abs(np.diff(heights))) < 0.01
    _assert_matches_mesh(varadero, points, heights)


def test_compound_stops_at_an_untagged_closed_source_loop():
    from contravia.stream.road_network import normalize

    graph = Graph([(0, 0), (3.4, 0), (-50, 0), (50, 0), (0, 40), (3.4, -40), (3.4, 4)], [
        (0, 1, [], {"width": 10}),
        (2, 0, [], {"width": 10}),
        (1, 3, [], {"width": 10}),
        (0, 4, [], {"width": 4}),
        (1, 5, [], {"width": 8}),
        (1, 6, [], {"width": 4, "highway": "service"}),
        (6, 6, [(15, 15), (3.4, 26), (-8, 15)], {"width": 4, "highway": "service"}),
    ])
    edges = [dict(graph.edge(ref), knots=graph.alignment(ref).curves[:-1, -1].tolist(),
                  profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    normalize(dict(edges=edges, profiles=profiles, nodes=graph.nodes), validate=True)

    compound = graph.nodes["0"]["compound"]
    assert compound["nodes"] == ["0", "1"]
    assert ("1", 6) in compound["external_mouths"]
    assert "compound_owner" not in graph.nodes["6"]
    assert graph.nodes["6"]["mouths"] == [-6, 7, -7]


def test_batched_contact_matches_scalar_at_tile_seams_and_across_decks():
    graph = Graph([(5, 10), (77, 10), (25, -5), (25, 30)], [
        (0, 1, [], {"layer": -1}),
        (2, 3, [], {"layer": 1}),
    ])
    surface = StreetSurface(Ground(), graph)
    x = np.tile([5, 25, 50, 77, 80], (130, 1))
    z = np.full_like(x, 10)
    ground = surface.terrain.height(x, z)
    near = ground + np.resize([-8.5, 5, np.nan, 0, np.inf], x.shape)
    region = surface.height(x, z, near=near)
    expected = [surface.height(px, pz, near=hint) for px, pz, hint in zip(x.flat, z.flat, near.flat)]
    np.testing.assert_allclose(region.ravel(), expected, atol=1e-10)


def test_block_walk_wraps_corner_and_matches_across_tiles():
    from contravia.stream.road_network import normalize
    from contravia.stream.street_section import KERB, PAVEMENT
    from contravia.stream.sidewalks import CURB_HEIGHT

    graph = Graph([(10, 10), (70, 10), (10, 70), (-40, 10)], [
        (0, 1, [], {"highway": "residential"}),
        (0, 2, [], {"highway": "residential"}),
        (0, 3, [], {"highway": "residential"}),
    ])
    graph.road_rules = 1
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    normalize({"edges": edges, "profiles": [graph.profile(ref) for ref in graph.lines], "nodes": graph.nodes})
    surface = StreetSurface(Ground(), graph)
    streets, _ = surface._triangles((0, 0, 40, 20), 0)
    road = shapely.union_all(shapely.polygons(streets[:, :, [0, 2]]))
    surfaces = []
    seam_heights = []
    for a in (0, 1):
        mesh = surface.mesh(0, a, 0, structures=False)
        faces = mesh.positions.reshape(-1, 3, 3) + [20 * a, 0, 0]
        colors = mesh.colors[::3]
        top = faces[np.all(np.isclose(colors, PAVEMENT), axis=1)]
        curb = faces[np.all(np.isclose(colors, KERB), axis=1)]
        assert len(top) and len(curb)
        walk = shapely.union_all(shapely.polygons(np.concatenate((top, curb))[:, :, [0, 2]]))
        assert road.intersection(walk).area < 1e-5
        sides = walk.intersection(shapely.LineString([(20, 0), (20, 20)]))
        assert sides.length == pytest.approx(4.4, abs=1e-5)
        seam_points = top[np.isclose(top[..., 0], 20)]
        np.testing.assert_allclose(seam_points[:, 1], surface.grade_at(seam_points[:, [0, 2]]) + CURB_HEIGHT,
                                   atol=1e-6)
        seam_heights.append(sorted(set(np.round(seam_points[:, 2], 5))))
        surfaces.append(walk)
    assert seam_heights[0] == seam_heights[1]
    land = shapely.union_all(surfaces).buffer(1e-6)
    assert land.covers(shapely.LineString([(25, 4.5), (10, 4.5), (2, 4.5)]))
    assert any(part.covers(shapely.MultiPoint([(18, 15), (15, 18)]))
               for part in shapely.get_parts(land))


def test_sidewalks_avoid_small_islands_but_face_a_block():
    from contravia.stream.sidewalks import bands

    island = shapely.box(9, 9, 11, 12)
    road = shapely.box(0, 0, 20, 20).difference(island)
    clip = (-10, -10, 30, 30)
    walks, _ = bands([road], [road.exterior, island.exterior], [], clip)
    assert all(shape.intersection(island).is_empty for shape, _ in walks)
    assert sum(shape.area for shape, _ in walks) > 0


    block = shapely.box(20, 10, 52, 70)
    road = shapely.box(0, 0, 72, 80).difference(block)
    walks, _ = bands([road], [road.exterior, block.exterior], [], (0, 0, 72, 80))
    assert sum(shape.intersection(block).area for shape, _ in walks) > 350
    assert all(shape.intersection(road).area < 1e-8 for shape, _ in walks)


def test_profiles_ignore_conflicting_tags_at_urban_splits_and_stop_outside_town():
    from contravia.stream.sidewalk_profile import MOTORWAY, RURAL, URBAN

    main = {"highway": "primary", "name": "Avenida"}
    local = {"highway": "residential"}
    graph = Graph([
        (-250, 0), (0, 0), (12, 0), (45, 0), (300, 0), (650, 0),
        (0, 45), (42, 45), (12, -420), (12, 22), (12, -22),
    ], [
        (0, 1, [], main),
        (1, 2, [], {**main, "sidewalk": "no"}),
        (2, 3, [], {**main, "sidewalk:right": "separate"}),
        (3, 4, [], main),
        (4, 5, [], {**main, "sidewalk": "both"}),
        (1, 6, [], local),
        (6, 7, [], local),
        (3, 7, [], local),
        (2, 8, [], {"highway": "secondary", "name": "Other street"}),
        (9, 10, [], {**main, "layer": 1}),
        (7, 5, [], {"highway": "motorway", "sidewalk": "both"}),
    ])
    profiles = graph.sidewalk_profiles()
    assert profiles[1] == profiles[2] == URBAN | 3
    assert profiles[4] == profiles[8] == profiles[9] == RURAL
    assert profiles[10] == MOTORWAY


@pytest.mark.parametrize("span, expected", [(21, (5, 5)), (46, (7, 7))])
def test_profiles_distinguish_open_medians_from_wide_blocks(span, expected):
    main = {"highway": "primary", "oneway": "yes", "name": "Avenida"}
    local = {"highway": "residential"}
    graph = Graph([
        (0, 0), (100, 0), (100, span), (0, span), (0, -30), (100, -30),
        (100, span + 30), (0, span + 30),
    ], [
        (0, 1, [], main), (2, 3, [], main),
        (0, 4, [], local), (4, 5, [], local), (5, 1, [], local),
        (2, 6, [], local), (6, 7, [], local), (7, 3, [], local),
    ])
    assert tuple(graph.sidewalk_profiles()[:2]) == expected


def test_sidewalk_turn_fills_the_join_but_keeps_open_ends_flat():
    from contravia.stream.sidewalks import bands

    road = shapely.box(-6, -6, 0, 0)
    side = shapely.LineString([(0, -5), (0, 0)])
    corner = shapely.LineString([(0, 0), (-4, 0)])
    strips, _ = bands([road], [side], [corner], (-8, -8, 8, 8))
    pavement = shapely.union_all([shape for shape, _ in strips])
    assert pavement.covers(shapely.box(0.1, 0.1, 1.8, 1.8))
    assert not pavement.covers(shapely.Point(1, -5.5))
    assert not pavement.covers(shapely.Point(-4.5, 1))
    assert pavement.intersection(road).area == 0


def test_surface_patterns_follow_the_cross_section_colours():
    from manifoldx.resources import DETAIL_ASPHALT

    from contravia.stream.street_section import ASPHALT, KERB, PAVEMENT
    from contravia.stream.streets import PAVEMENT_SURFACE, surface_ids

    ids = surface_ids(np.array([ASPHALT, PAVEMENT, KERB, (0.76, 0.75, 0.67)], dtype=float))
    assert ids.tolist() == [DETAIL_ASPHALT, PAVEMENT_SURFACE, 0, 0]


def test_rendered_street_mesh_carries_the_engine_surface_ids():
    from manifoldx.resources import DETAIL_ASPHALT

    graph = Graph([(0, 0), (20, 0)], [(0, 1, [], {})])
    surface = StreetSurface(Ground(), graph)
    mesh = surface.mesh(0, 0, 0)
    assert mesh is not None and mesh.surfaces is not None
    assert len(mesh.surfaces) == len(mesh.positions)
    assert DETAIL_ASPHALT in set(mesh.surfaces[mesh.indices[::3]].tolist())
