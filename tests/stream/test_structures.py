"""Exercise the shared profile through rendered meshes and wheel contact."""

import numpy as np
import pytest
import shapely

from contravia.stream.probe import wheel_steps
from contravia.stream.streets import StreetSurface, _hits
from contravia.stream.structures import (
    _close_portal_rim, _join_retaining_rim, _join_terrain_children, _quad, _terrain_fill_union, _tunnel_liner,
    cut_ground, portal_deck_seams, weld_fill_top,
)
from tests.stream.test_streets import Graph, Ground


class Flat(Ground):
    def height(self, x, z, near=None):
        return np.full(np.broadcast(x, z).shape, 20.0)


def test_bridge_deck_and_shell_cross_the_same_cell_edge():
    graph = Graph([(5, 10), (77, 10)], [(0, 1, [], {"layer": 1})])
    surface = StreetSurface(Flat(), graph)
    profile = surface.structures.profile(1)
    for cell in (0, 1):
        road = surface.mesh(0, cell, 0, structures=False)
        shell = surface.mesh(0, cell, 0)
        assert len(shell.indices) > len(road.indices)
        top = road.positions[road.indices].reshape(-1, 3, 3) + [20 * cell, 0, 0]
        assert _hits(top, (20, 10))[0] == pytest.approx(profile.heights[0], abs=1e-5)
        assert np.isfinite(shell.normals).all()
        assert np.min(shell.positions[:, 0]) >= 0
        assert np.max(shell.positions[:, 0]) <= 20
    assert wheel_steps(surface, 1) < 0.05


def test_bridge_parapets_close_at_both_exposed_ends():
    graph = Graph([(5, 10), (77, 10)], [(0, 1, [], {"layer": 1})])
    surface = StreetSurface(Flat(), graph)
    parts, _, _, _ = surface.structures.parts(1)
    faces = np.concatenate([faces for faces, _ in parts])
    for end in (5, 77):
        caps = faces[np.isclose(faces[:, :, 0], end).all(axis=1)]
        for side in (-1, 1):
            # The central deck cap reaches only up to the driving surface.
            parapet = caps[(side * (caps[:, :, 2].mean(axis=1) - 10) > 0) &
                           (caps[:, :, 1].max(axis=1) > surface.structures.profile(1).heights[0])]
            assert len(parapet) == 2


def test_two_tunnel_mouths_join_the_approaches_and_open_the_ground():
    graph = Graph([(-50, 10), (5, 10), (77, 10), (140, 10)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": -1}), (2, 3, [], {})])
    surface = StreetSurface(Flat(), graph)
    profile = surface.structures.profile(2)
    np.testing.assert_allclose(profile.heights, 11.6)
    assert wheel_steps(surface, 2) < 0.05
    for station in profile.stations[[0, -1]]:
        q = graph.alignment(2).sample(station + np.array([-0.01, 0, 0.01]))[0]
        assert np.ptp(surface.height(*q.T, near=11.6)) < 0.01
    for x in (4, 78):
        opening = surface.structures.opening((x - 3, 0, x + 3, 20), 0)
        assert opening.covers(shapely.Point(x, 10))
        assert not opening.covers(shapely.Point(x, 16))


def test_sea_opening_reaches_the_bore_but_leaves_water_outside_and_over_it():
    class Shore(Ground):
        def height(self, x, z, near=None):
            return np.clip(np.asarray(x) / 10 - 1, 0, 5) + np.zeros_like(z)

    graph = Graph([(5, 10), (77, 10)], [(0, 1, [], {"layer": -1})])
    surface = StreetSurface(Shore(), graph)
    opening = surface.structures.sea_opening((0, 0, 80, 20))
    assert opening.covers(shapely.Point(60, 10))
    assert not opening.covers(shapely.Point(60, 18))
    assert not opening.covers(shapely.Point(15, 10))


def test_sea_aperture_covers_the_lower_shoulder_of_a_dry_ramp():
    class Crossfall(Ground):
        def height(self, x, z, near=None):
            return 8.7 + (np.asarray(z) - 10) * 0.2 + np.zeros_like(x)

    graph = Graph([(5, 10), (77, 10), (137, 10)], [(0, 1, [], {"layer": -1}), (1, 2, [], {})])
    surface = StreetSurface(Crossfall(), graph)
    opening = surface.structures.sea_opening((70, 0, 100, 20))
    assert opening.covers(shapely.Point(80, 7.5))
    assert not opening.covers(shapely.Point(80, 0))


def test_packed_portal_junction_closes_the_lateral_gap_through_coarse_fallback(tmp_path):
    from types import SimpleNamespace

    from manifoldx.streaming import MeshData

    from contravia.stream.ctr import Writer
    from contravia.stream.entry import StreamApp
    from contravia.stream.world import Terrain
    from tests.stream.test_blocks import packed

    surface = packed([(10, 30), (55, 30), (120, 60)], [(0, 1, [], {"layer": -1}), (1, 2, [], {})])
    path = tmp_path / "island.ctr"
    Writer((0., 0.), 10., [np.full((32, 32), 50, np.int16)]).run(path, jobs=1)
    terrain = Terrain(path, cell=100., levels=2)
    try:
        surface.terrain = terrain
        junction = surface.graph.nodes["1"]["junction"]
        deck = shapely.union_all([piece[0] for piece in surface._junction("1")[1]])
        mouths = shapely.union_all([shapely.LineString(mouth[4:]) for mouth in junction["mouths"]])
        rim = max(shapely.get_parts(deck.boundary.difference(mouths)), key=lambda edge: edge.length)
        points = shapely.get_coordinates(shapely.line_interpolate_point(rim, [0.2, 0.5, 0.8], normalized=True))
        distant_road = MeshData(
            np.array([[190, 5, 85], [190, 5, 95], [210, 5, 85]], dtype=np.float32),
            np.tile([0., 1., 0.], (3, 1)).astype(np.float32),
            np.ones((3, 3), dtype=np.float32), np.arange(3, dtype=np.uint32),
        )
        app = SimpleNamespace(street_surface=surface,
                              street_map=SimpleNamespace(mesh=lambda *args, **kwargs: distant_road))
        for level in (0, 1, 2, 3, 4):
            ground = terrain.mesh(level, 0, 0, structures=surface.structures)
            soil = ground.positions[ground.indices.reshape(-1, 3)]
            deck_center = deck.representative_point().coords[0]
            assert not _hits(soil, deck_center).size
            mesh = StreamApp._street_node(app, level, 0, 0)
            walls = mesh.positions[mesh.indices].reshape(-1, 3, 3)
            if level >= 2:
                assert np.any(np.all(walls == distant_road.positions, axis=(1, 2)))
            walls = walls[np.ptp(walls[..., 1], axis=1) > 5]
            edges = shapely.linestrings(walls[:, [[0, 2], [1, 2], [2, 0]]][..., [0, 2]].reshape(-1, 2, 2))
            assert (shapely.distance(shapely.points(points[:, None]), edges).min(axis=1) < 1e-4).all()
    finally:
        terrain.close()


def test_curved_portal_excavation_tracks_the_road_stations(monkeypatch):
    graph = Graph([(5, 10), (77, 30)], [(0, 1, [(12, 14), (16, 23)], {"layer": -1})])
    surface = StreetSurface(Flat(), graph)
    monkeypatch.setattr(surface, "_cut", lambda ref: 16.0 if ref > 0 else 0.0)
    curve = graph.alignment(1)
    stations = curve.stations(4, 0, 16)
    _, expected, _ = surface.structures.open_cut(1, stations)
    _, actual, _, _ = surface.structures.parts(1)
    assert shapely.union_all(actual).equals(shapely.union_all(expected))


def test_wheel_above_tunnel_keeps_the_nearer_ground_contact():
    graph = Graph([(5, 10), (77, 10)], [(0, 1, [], {"layer": -1})])
    surface = StreetSurface(Flat(), graph)
    assert surface.height(25, 10, near=20.1) == 20.0
    assert surface.height(25, 10, near=12.1) == pytest.approx(11.6)
    assert surface.height(25, 10, near=16.8) == pytest.approx(11.6)
    np.testing.assert_allclose(surface.height([25, 25], 10, near=[20.1, 12.1]), [20.0, 11.6])


@pytest.mark.parametrize("separation", [4, 9])
def test_parallel_tunnel_walls_stay_out_of_both_driving_envelopes(separation):
    other = 6 + separation
    graph = Graph([(5, 6), (77, 6), (77, other), (5, other)],
                  [(0, 1, [], {"layer": -1}), (2, 3, [], {"layer": -1})])
    surface = StreetSurface(Flat(), graph)
    mesh = surface.mesh(0, 1, 0)
    wall = mesh.positions[np.abs(mesh.normals[:, 2]) > 0.99]
    assert len(wall)
    assert not np.any((wall[:, 2] > 4) & (wall[:, 2] < other + 2))
    assert surface.roof(25, 6, 12.6) == pytest.approx(17.1)
    assert surface.roof(25, other, 12.6) == pytest.approx(17.1)


def test_native_liner_leaves_a_shared_cut_open_without_removing_the_roof():
    stations = np.array([0., 4., 9.])
    sides = np.array([-3.3, -3., 3., 3.3])
    contours = np.stack(np.meshgrid(stations, sides, indexing="ij"), axis=-1)
    floor = np.broadcast_to(stations[:, None] / 10, contours.shape[:2])
    ceiling = floor[:, 0] + 4
    wall_spans = np.array([[False, False, True], [False, False, True]])
    parts, roof = _tunnel_liner(contours, floor, ceiling, wall_spans, True, True)
    triangles = np.concatenate([part[0] for part in parts])
    vertical = np.ptp(triangles[:, :, 1], axis=1) > 3
    assert np.any(vertical & np.isclose(triangles[:, :, 2], 3).all(axis=1))
    assert not np.any(vertical & np.isclose(triangles[:, :, 2], -3).all(axis=1))
    assert _hits(roof, (6, 0))[0] == pytest.approx(4.6)
    assert _hits(roof, (6, -3.2))[0] == pytest.approx(4.6)
    assert len(_hits(roof, (6, 3.2))) == 0


def test_overlapping_liners_emit_only_the_exposed_ceiling(monkeypatch):
    surface = StreetSurface(Flat(), Graph([(0, 0), (10, 0)], [(0, 1, [], {})]))
    contours = np.stack(np.meshgrid([0., 4.], [-3.3, -3., 3., 3.3], indexing="ij"), axis=-1)
    floor = np.zeros(contours.shape[:2])
    walls = np.zeros((1, 3), dtype=bool)
    parts = {}
    for ref, shift in ((1, 0.), (2, 0.1)):
        liner, roof, solid = _tunnel_liner(
            contours + [0, shift], floor, np.full(2, 4 + shift), walls, True, True, solid=True)
        parts[ref] = liner, (), roof, (), solid
    monkeypatch.setattr(surface.structures, "_parts", parts.__getitem__)
    concrete, ceiling = surface.structures._join_liners((1, 2))
    np.testing.assert_allclose(_hits(ceiling[0], (1, 0)), [4])
    assert not np.isclose(_hits(concrete[0], (1, 0)), 4.1).any()


def test_shared_ramp_foundation_covers_the_gap_between_road_bands():
    graph = Graph([(5, 6), (77, 6), (147, 6), (5, 15), (77, 15), (147, 15)],
                  [(0, 1, [], {}), (1, 2, [], {"layer": -1}),
                   (3, 4, [], {}), (4, 5, [], {"layer": -1})])
    surface = StreetSurface(Flat(), graph)
    floors = [surface.structures.approach(ref)[0][-1][0] for ref in (1, 3)]
    y = _hits(np.concatenate(floors), (60, 10.5))
    assert len(y)
    assert y.max() < surface.height(60, 6, near=12)


def test_piers_clear_the_width_of_every_crossing_road():
    graph = Graph([(0, 10), (60, 10), (12, -30), (12, 30)],
                  [(0, 1, [], {"layer": 1}), (2, 3, [], {})])
    surface = StreetSurface(Flat(), graph)
    piers = list(surface.structures.piers(1, surface.structures.profile(1)))
    assert len(piers) == 1
    assert piers[0][0][..., 0].mean() == pytest.approx(36.0)


@pytest.mark.parametrize("start", [0.0, -2.0])
def test_approach_fill_tapers_to_the_grade_without_a_vertical_end_cap(start):
    surface = StreetSurface(Flat(), Graph([(0, 0), (10, 0)], [(0, 1, [], {})]))
    y = 20 + start / 4
    corners = np.array([[start, y, 0], [start, y, 4], [4, 21, 0], [4, 21, 4]])
    triangles = corners[[[0, 1, 2], [1, 3, 2]]]
    base = np.full((2, 3), 20.0)
    fill = surface.structures.fill((-3, -1, 5, 5), triangles, base, triangles[..., 1] - base,
                                   np.ones(2, dtype=bool))
    at_grade = np.isclose(fill[..., 0], 0)
    assert at_grade.any()
    assert fill[..., 0].min() == pytest.approx(0)
    np.testing.assert_allclose(fill[..., 1][at_grade], 20)
    assert not at_grade.all(axis=1).any()


def test_approach_fill_top_follows_each_road_plane_including_an_interior_crest():
    surface = StreetSurface(Flat(), Graph([(0, 0), (10, 0)], [(0, 1, [], {})]))
    points = np.array([[0, 21, 0], [0, 21, 4], [4, 21, 4], [4, 21, 0], [2, 23, 2]])
    roads = points[[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]]
    base = np.full((4, 3), 20.)
    vertices, faces, materials = surface.structures.fill(
        (-1, -1, 5, 5), roads, base, roads[..., 1] - base, np.ones(4, dtype=bool), solid=True)
    top = np.asarray(vertices)[np.asarray(faces)[np.asarray(materials) == 2]] + [-1, 0, -1]
    for pos in [(2., 2.), (1., 2.), (3., 1.5), (2., .25)]:
        expected = _hits(roads, pos).max()
        np.testing.assert_allclose(_hits(top, pos), expected, atol=1e-6)


def test_asphalt_cap_keeps_lower_road_and_uncovered_upper_road():
    from contravia.stream.streets import _replace_supported_asphalt

    upper = np.array([[0, 5, 0], [0, 5, 4], [4, 5, 0]], dtype=float)
    lower = upper - [0, 5, 0]
    colors = np.array([[.4, .4, .4], [.2, .2, .2]])
    cap = np.array([[[0, 5, 0], [0, 5, 2], [2, 5, 0]]], dtype=float)
    rest, colors_out, asphalt, top_colors = _replace_supported_asphalt(np.array([upper, lower]), colors, [True, True], cap)
    np.testing.assert_array_equal(asphalt, cap)
    np.testing.assert_array_equal(top_colors, colors[:1])
    result = np.concatenate((rest, asphalt))
    paint = np.concatenate((colors_out, top_colors))
    low = (result[..., 1] == 0).all(axis=1)
    np.testing.assert_array_equal(result[low], lower[None])
    np.testing.assert_array_equal(paint[low], colors[1:])
    assert (result[~low] == cap).all(axis=(1, 2)).sum() == 1
    assert (paint[~low] == colors[0]).all()
    top = result[~low]
    area = np.abs(np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0])[:, 1]) / 2
    assert area.sum() == pytest.approx(8.)


def test_render_keeps_a_thin_native_cap_oriented_against_its_wall(monkeypatch):
    surface = StreetSurface(Flat(), Graph([(0, 0), (10, 0)], [(0, 1, [], {})]))
    # A thin cap from the solid keeps this order even when its float32
    # projection has a negative signed y normal.
    cap = np.array([[[1., 5., 1.], [7., 5., 2.], [6.99, 5., 1.999]]])
    wall = np.array([[cap[0, 1], cap[0, 0], [1., 0., 1.]]])
    assert np.cross(cap[0, 1] - cap[0, 0], cap[0, 2] - cap[0, 0])[1] < 0

    def roads(bounds, level, *, fill):
        fill.append(np.ones(1, dtype=bool))
        return cap.copy(), np.array([[.4, .4, .4]])

    monkeypatch.setattr(surface, "_packed", True)
    monkeypatch.setattr(surface, "_triangles", roads)
    monkeypatch.setattr(surface, "_sidewalk_triangles", lambda bounds: (None, None))
    monkeypatch.setattr(surface.structures, "embankment", lambda *args: (None, wall, cap))
    monkeypatch.setattr("contravia.stream.streets.clip_sections",
                        lambda *args: (np.empty((0, 3, 3)), np.empty((0, 3))))
    mesh = surface.mesh(0, 0, 0)
    faces = mesh.positions[mesh.indices].reshape(-1, 3, 3)
    np.testing.assert_array_equal(faces, np.concatenate((cap, wall)).astype(np.float32))
    assert np.isfinite(mesh.normals).all()


def test_approach_union_shares_ground_and_fill_boundary_edges():
    from manifoldx._core_native import contour_prism_shell
    from manifoldx.resources import SURFACE_TERRAIN
    from manifoldx.streaming import MeshData

    xx, zz = np.meshgrid(np.arange(21), np.arange(21))
    positions = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel())).astype(np.float32)
    nw = (np.arange(20)[:, None] * 21 + np.arange(20)).ravel()
    faces = np.stack((nw, nw + 21, nw + 1, nw + 1, nw + 21, nw + 22), axis=1)
    ground = MeshData(positions, np.tile((0., 1., 0.), (len(positions), 1)).astype(np.float32),
                      np.ones_like(positions), faces.astype(np.uint32).ravel(),
                      surfaces=np.full(len(positions), SURFACE_TERRAIN, dtype=np.int32))
    support = contour_prism_shell([[2.25, 2.25], [2.25, 3.75], [3.75, 2.25], [3.75, 3.75]],
                                  [[0, 1, 2], [1, 3, 2]], 2, [-0.5, 1.] * 4, [[0, 2, 1]] * 2)
    joined, walls, caps = _terrain_fill_union(ground, 20, support)
    assert walls[..., 1].min() == pytest.approx(0)

    def edges(triangles):
        return {(tuple(a), tuple(b)) for face in triangles for a, b in zip(face, np.roll(face, -1, axis=0))}

    soil = edges(joined.positions[joined.indices].reshape(-1, 3, 3))
    footing = {(b, a) for a, b in edges(walls.astype(np.float32)) if a[1] == b[1] == 0}
    assert footing and footing <= soil
    top = {(b, a) for a, b in edges(walls) if a[1] == b[1] == 1}
    assert top and top <= edges(caps)


def test_embankment_on_irregular_terrain_preserves_water_and_shares_its_footing():
    from manifoldx._core_native import contour_prism_shell
    from manifoldx.resources import SURFACE_TERRAIN, SURFACE_WATER
    from manifoldx.streaming import MeshData

    # The diagonal is also the boundary between the two shader materials.
    positions = np.array([(0, 0, 0), (0, 0, 5), (5, 0, 0),
                          (5, 0, 0), (0, 0, 5), (5, 0, 5)], dtype=np.float32)
    materials = np.repeat([SURFACE_TERRAIN, SURFACE_WATER], 3).astype(np.int32)
    ground = MeshData(positions, np.tile((0., 1., 0.), (6, 1)).astype(np.float32),
                      np.ones_like(positions), np.arange(6, dtype=np.uint32), surfaces=materials)
    support = contour_prism_shell([[2., 2.], [2., 3.], [3., 2.], [3., 3.]],
                                  [[0, 1, 2], [1, 3, 2]], 2, [-0.5, 1.] * 4, [[0, 2, 1]] * 2)
    joined, walls, caps = _terrain_fill_union(ground, 5, support)
    ground_faces = joined.indices.reshape(-1, 3)
    exterior = joined.positions[ground_faces]
    labels = joined.surfaces[ground_faces]
    assert set(labels[:, 0]) == {SURFACE_TERRAIN, SURFACE_WATER}
    assert (labels == labels[:, :1]).all()
    wet = exterior[labels[:, 0] == SURFACE_WATER]
    assert (wet[..., 0] + wet[..., 2] >= 5).all()
    assert walls[..., 1].min() == pytest.approx(0)
    soil_edges = {(tuple(a), tuple(b)) for face in exterior for a, b in zip(face, np.roll(face, -1, axis=0))}
    feet = {(tuple(b), tuple(a)) for face in walls for a, b in zip(face, np.roll(face, -1, axis=0))
            if a[1] == b[1] == 0}
    assert feet and feet <= soil_edges


def test_parent_embankment_mesh_drops_only_internal_child_aprons():
    from manifoldx.streaming import MeshData

    positions = np.array([[0, 0, 0], [1, 0, 1], [1, 0, 0], [1.1, -0.5, 0], [1, -0.5, 0]], dtype=np.float32)
    child = MeshData(positions, np.ones_like(positions), np.ones_like(positions),
                     np.array([0, 1, 2, 1, 3, 2, 1, 4, 2], dtype=np.uint32),
                     surfaces=np.zeros(5, dtype=np.int32), facade=np.ones((5, 4), dtype=np.float32))
    parent = _join_terrain_children([child] * 4, 2)
    faces = parent.positions[parent.indices].reshape(-1, 3, 3)
    assert len(faces) == 8
    apron = faces[(faces[..., 1] < 0).any(axis=1)]
    assert (apron[..., 0].max(axis=1) >= 2).all()


def test_portal_retaining_wall_reuses_both_terrain_rim_edges():
    wall = _quad([0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0])
    rim = np.array([[[0, 2, 0], [2, 3, 0]], [[2, 3, 0], [4, 2, 0]]], dtype=float)
    untouched, joined = _join_retaining_rim(wall, rim)
    assert not len(untouched)
    edges = {(tuple(a), tuple(b)) for face in joined for a, b in zip(face, np.roll(face, -1, axis=0))}
    assert all((tuple(b), tuple(a)) in edges for a, b in rim)
    assert joined[..., 1].max() == 3


def test_portal_rim_closes_only_the_outer_edge_of_a_shared_passage():
    class Decks:
        def height(self, x, z, near):
            return np.where((z > 0) | (x > 3), -6., 2.)

    rim = np.array([[[0., 2., 0.], [2., 2., 0.]], [[4., 2., 0.], [6., 2., 0.]]])
    wall = _close_portal_rim(Decks(), rim, [(None, (), -8.)])
    assert wall.shape == (2, 3, 3)
    assert (wall[..., 0] <= 2).all()
    assert wall[..., 1].min() == -6
    edges = {(tuple(a), tuple(b)) for face in wall for a, b in zip(face, np.roll(face, -1, axis=0))}
    assert (tuple(rim[0, 1]), tuple(rim[0, 0])) in edges


def test_portal_rim_closes_above_ceiling_without_blocking_a_continuing_deck():
    class Deck:
        def height(self, x, z, near):
            return np.full_like(x, -6.)

    rim = np.array([[[0., 3., 0.], [6., 3., 0.]]])
    roofs = np.array([[[1., -1., -1.], [3., 0., 1.], [5., 1., -1.]],
                      [[2., 1., -1.], [3., 1., 1.], [4., 1., -1.]]])
    wall = _close_portal_rim(Deck(), rim, [(None, (), -9.)], roofs)
    normal = np.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0])
    assert (normal[:, 2] > 0).all()
    chart = shapely.union_all(shapely.polygons(wall[..., :2]))
    assert chart.covers(shapely.Point(2.1, 0.5))
    assert chart.covers(shapely.Point(3., 2.))
    assert not chart.covers(shapely.Point(3., 0.5))
    assert not chart.covers(shapely.Point(1.5, 2.))
    assert not chart.covers(shapely.Point(4.5, 2.))


def test_portal_rim_welds_to_a_coincident_ceiling_edge_after_float32_rounding():
    class Deck:
        def height(self, x, z, near):
            return np.full_like(x, -6.)

    rim = np.array([[[0., 3., -0.00001], [2., 3., -0.00001]]])
    roofs = np.array([[[0., 1., 0.], [2., 1., 0.], [1., 1., 1.]]])
    wall = _close_portal_rim(Deck(), rim, [(None, (), -9.)], roofs)
    chart = shapely.union_all(shapely.polygons(wall[..., :2]))
    assert chart.covers(shapely.LineString([(0., 2.), (2., 2.)]))
    assert not chart.intersects(shapely.LineString([(0., 0.9), (2., 0.9)]))
    np.testing.assert_array_equal(wall[..., 2], -0.00001)


def test_fill_top_weld_keeps_the_terrain_vertices():
    soil = np.array([[0, 0, 0], [4, 0, 0]])
    road = np.array([[[0, 1, 0], [4, 1, 0], [4, 1, 4]]])
    walls = _quad(soil[0], soil[1], [4.0002, 1.0004, 0], [0.0002, 1.0004, 0])
    welded = weld_fill_top(walls, road, soil)
    np.testing.assert_array_equal(welded[0], [soil[0], soil[1], road[0, 1]])
    np.testing.assert_array_equal(welded[1], [soil[0], road[0, 1], road[0, 0]])


def test_cut_ground_preserves_winding_and_interpolates_attributes():
    positions = np.array([[0, 0, 0], [0, 0, 10], [10, 10, 0]], dtype=np.float32)
    hole = shapely.box(1, 1, 2, 2)
    channels, faces = cut_ground(hole, {"positions": positions}, np.array([0, 1, 2]))
    triangles = channels["positions"][faces]
    np.testing.assert_allclose(triangles[..., 0], triangles[..., 1])
    assert np.all(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[:, 1] > 0)
    remaining = shapely.union_all(shapely.polygons(triangles[..., [0, 2]]))
    assert remaining.area == pytest.approx(49)
    assert remaining.intersection(hole).area == 0


def test_cut_ground_removes_vertical_apron_inside_the_opening():
    positions = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0]], dtype=np.float32)
    scalar = np.array([[0], [4], [8]], dtype=np.float32)
    opening = shapely.box(1, -1, 3, 1)
    channels, faces = cut_ground(opening, {"positions": positions, "sample": scalar}, np.array([0, 1, 2]))
    triangles = channels["positions"][faces]
    x = triangles[..., 0]
    assert np.all((x <= 1).all(axis=1) | (x >= 3).all(axis=1))
    edges = triangles[:, 1:] - triangles[:, :1]
    normal = np.cross(edges[:, 0], edges[:, 1])
    assert (normal[:, 2] > 0).all()
    assert normal[:, 2].sum() / 2 == pytest.approx(4)
    np.testing.assert_allclose(channels["sample"][faces][..., 0], triangles[..., 0] + triangles[..., 1])


def test_cut_ground_preserves_the_apron_above_a_covered_tunnel():
    positions = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0]], dtype=np.float32)
    roof = np.array([[[1, 2, -1], [1, 2, 1], [3, 2, 1]], [[3, 2, 1], [3, 2, -1], [1, 2, -1]]])
    channels, faces = cut_ground(shapely.GeometryCollection(), {"positions": positions},
                                  np.array([0, 1, 2]), roofs=roof)
    triangles = channels["positions"][faces]
    area = shapely.union_all(shapely.polygons(triangles[..., :2]))
    assert area.area == pytest.approx(4.5)
    assert area.covers(shapely.Point(2.5, 2.25))
    assert not area.covers(shapely.Point(2.5, 1.5))


def test_portal_deck_seam_covers_shared_edges_with_different_subdivision():
    class Portal:
        def portal_junctions(self, bounds, level):
            return [(shapely.box(*bounds), (), -8.)]

    upper = [[0., -3., 0.], [0., -2., 4.], [2., -2., 4.]]
    lower = [[0., -5., 3.], [0., -5., 1.], [-1., -5., 1.]]
    disconnected = [[4., -5., 4.], [3., -5., 4.], [3., -5., 5.]]
    triangles = np.array([upper, lower, disconnected])
    seam = portal_deck_seams(Portal(), (-2, -1, 4, 6), 0, triangles)
    assert seam.shape == (2, 3, 3)
    assert (seam[..., 0] == 0).all()
    assert set(seam[..., 2].ravel()) == {1., 3.}
    assert set(seam[..., 1].ravel()) == {-5., -2.75, -2.25}
    normals = np.cross(seam[:, 1] - seam[:, 0], seam[:, 2] - seam[:, 0])
    assert (normals[:, 0] < 0).all()


def test_portal_deck_seams_skip_internal_edges_on_stacked_decks():
    class Portal:
        def portal_junctions(self, bounds, level):
            return [(shapely.box(*bounds), (), -8.)]

    deck = np.array([[[0., -3., 0.], [0., -3., 4.], [2., -3., 4.]],
                     [[0., -3., 4.], [0., -3., 0.], [-2., -3., 0.]]])
    stacked = np.concatenate((deck, deck + [0., 8., 0.]))
    assert not len(portal_deck_seams(Portal(), (-3, -1, 3, 5), 0, stacked))


def test_portal_deck_seams_close_shallow_overhang_and_keep_clear_passage():
    class Portal:
        def portal_junctions(self, bounds, level):
            return [(shapely.box(*bounds), (), -8.)]

    lower = np.array([[[0., -3., 0.], [0., -3., 4.], [2., -3., 4.]],
                      [[0., -3., 4.], [0., -3., 0.], [-2., -3., 0.]]])
    upper = np.array([[[0., -2.5, 0.], [0., -1.5, 4.], [2., -1.5, 4.]]])
    bounds = (-3., -1., 3., 5.)
    seam = portal_deck_seams(Portal(), bounds, 0, np.concatenate((lower, upper)))
    assert seam.shape == (2, 3, 3)
    assert (seam[..., 0] == 0).all()
    assert set(seam[..., 2].ravel()) == {0., 2.}
    assert seam[..., 1].min() == -3.
    assert seam[..., 1].max() == -2.


def test_coarse_portal_shell_uses_full_detail_structure_records():
    from types import SimpleNamespace

    from contravia.stream.structures import clip_sections

    liner = np.array([[[0.5, -2., 1.], [1.5, -2., 1.], [1.5, 0., 1.]]])

    class Aperture:
        surface = SimpleNamespace(_packed=True)

        def portal_fallback(self, level, a, b):
            return shapely.box(0., 0., 2., 2.)

        def draw_parts(self, bounds, level, *, retaining):
            return [(liner, (0.4, 0.4, 0.4))] if level == 0 else []

        def approaches(self, bounds, level):
            return ()

        def portal_junctions(self, bounds, level):
            return ()

    faces, paint = clip_sections(Aperture(), (0., 0., 2., 2.), 1, (0, 0))
    assert faces.shape == (2, 3, 3)
    np.testing.assert_array_equal(faces[0], liner[0])
    assert len(paint) == len(faces)


def test_lod_one_keeps_a_portal_opening_from_the_full_detail_graph():
    from types import SimpleNamespace

    from contravia.stream.structures import Structures

    structures = object.__new__(Structures)
    structures.surface = SimpleNamespace(
        _packed=True, terrain=SimpleNamespace(node_box=lambda *tile: (0., 0., 20.)))
    opening = shapely.box(4., 4., 12., 8.)
    structures.opening = lambda bounds, level: opening if level == 0 else shapely.Polygon()
    structures.ceiling_faces = lambda bounds, level: np.empty((0, 3, 3))

    coarse = structures.portal_fallback(1, 0, 0)
    assert coarse is not None and coarse.covers(opening)
