"""Exercise the far road mesh against packed terrain and the indexed edge contract."""

import numpy as np
import pytest
import shapely

from contravia.stream.ctr import Writer
from contravia.stream.street_map import CLEARANCE, MIN_LEVEL, StreetMap, _atlas_resolution, map_style
from contravia.stream.streets import StreetSurface, _hits
from contravia.stream.world import Terrain
from tests.stream.test_streets import Graph


class Edges:
    def __init__(self, *edges):
        self.edges = edges
        self.calls = []

    def map_edges(self, bounds, level):
        self.calls.append((bounds, level))
        for ref, points, width, *grade in self.edges:
            yield ref, points, width, None, grade[0] if grade else 0, False, False


@pytest.fixture
def ground(tmp_path):
    z, x = np.indices((120, 120))
    h = (100 + 11 * x + 23 * z + (3 * x * z) % 147).astype(np.int16)
    coarse = (100 + 13 * x[:60, :60] + 35 * z[:60, :60]).astype(np.int16)
    path = tmp_path / "island.ctr"
    Writer((0.0, 0.0), 90.0, [h, coarse]).run(path, jobs=1)
    terrain = Terrain(path)
    try:
        yield terrain
    finally:
        terrain.close()


def world_triangles(roads, node, **settings):
    mesh = roads.mesh(*node, **settings)
    assert mesh is not None
    assert np.isfinite(mesh.normals).all()
    assert (mesh.normals[:, 1] > 0).all()
    x, z, side = roads.terrain.node_box(*node)
    xz = mesh.positions[:, [0, 2]]
    assert ((xz >= 0) & (xz <= side)).all()
    return mesh.positions[mesh.indices].reshape(-1, 3, 3).astype(float) + [x, 0, z]


def test_drape_matches_active_packed_mip_between_vertices(ground):
    node = (4, 0, 0)
    roads = StreetMap(ground, Edges((1, [(50, 110), (3100, 2900)], 8)))
    triangles = world_triangles(roads, node)
    # Checking interiors catches faces that pass the height test at every
    # vertex yet cut through a ridge between them.
    samples = triangles.mean(axis=1)
    x, y, z = samples.T
    np.testing.assert_allclose(y, ground.node_height(node, x, z) + CLEARANCE, atol=2e-5)
    assert np.max(abs(y - ground.height(x, z))) > 10


def test_same_lod_seam_has_the_same_full_road_width_and_grade(ground):
    edges = Edges((1, [(100, 430), (800, 432), (2900, 450)], 12))
    roads = StreetMap(ground, edges)
    left = world_triangles(roads, (2, 0, 0))
    right = world_triangles(roads, (2, 1, 0))
    hits = 0
    for z in np.arange(423.75, 440.25, 0.25):
        a, b = _hits(left, (800, z)), _hits(right, (800, z))
        assert bool(len(a)) == bool(len(b))
        if len(a):
            hits += 1
            np.testing.assert_allclose(a, b[0], atol=2e-5)
    assert hits in {48, 49}
    assert edges.calls[0][1] == MIN_LEVEL
    assert edges.calls[0][0][2] > 800


def test_mixed_far_levels_keep_the_same_projected_crossing(ground):
    roads = StreetMap(ground, Edges((1, [(600, 440), (1600, 470), (3200, 465)], 10)))
    fine = world_triangles(roads, (2, 1, 0))
    coarse = world_triangles(roads, (3, 1, 0))
    for z in np.arange(461.75, 477.25, 0.25):
        assert bool(len(_hits(fine, (1600, z)))) == bool(len(_hits(coarse, (1600, z))))


def test_different_grades_survive_a_projected_crossing(ground):
    roads = StreetMap(ground, Edges((1, [(40, 260), (750, 260)], 10),
                                   (2, [(470, 20), (470, 780)], 10, 1),
                                   (3, [(470, 20), (470, 780)], 10, -1)))
    node = (2, 0, 0)
    triangles = world_triangles(roads, node)
    y = ground.node_height(node, 470, 260)
    np.testing.assert_allclose(np.unique(_hits(triangles, (470, 260))), y + [-4.9, 0.1, 5.1], atol=2e-5)


def test_shared_grade_approach_is_interpolated_after_clipping(ground):
    roads = StreetMap(ground, Edges((1, [(100, 252), (700, 252)], 10)),
                      grade_offset=lambda ref, s, length: 5 * np.maximum(0, 1 - s / 45))
    node = (2, 0, 0)
    triangles = world_triangles(roads, node)
    for x, rise in ((109, 4), (122.5, 2.5), (145, 0), (600, 0)):
        expected = ground.node_height(node, x, 252) + CLEARANCE + rise
        np.testing.assert_allclose(_hits(triangles, (x, 252)), expected, atol=2e-5)


def test_four_kilometre_axis_simplifies_before_drape(ground):
    points = [(x, 12800.0) for x in range(4000, 8001, 4)]
    roads = StreetMap(ground, Edges((1, points, 14)))
    triangles = world_triangles(roads, (8, 0, 0))
    outline = shapely.union_all(shapely.polygons(triangles[..., [0, 2]]))
    assert len(triangles) < 40
    assert outline.bounds == pytest.approx((4000, 12793, 8000, 12807))
    assert outline.area == pytest.approx(4000 * 14)
    assert roads._small_strip.cache_info().currsize == 0


def test_country_width_follows_view_scale_at_l6(ground):
    node = (6, 0, 0)
    edges = Edges((1, [(50, 900), (1100, 900)], 8))
    roads = StreetMap(ground, edges)
    physical = world_triangles(roads, node)
    assert np.ptp(physical[..., 2]) == 8
    assert edges.calls[-1][1] == 6
    style = map_style(1100)
    assert style == map_style(1400) == 1024
    assert map_style(500) == 512
    assert map_style(15) == 16
    assert map_style(8) == 8
    assert map_style(3) == 0
    map_view = world_triangles(roads, node, style=style)
    side = ground.node_box(*node)[2]
    pitch = side / _atlas_resolution(side, style)
    assert np.ptp(map_view[..., 2]) == pytest.approx(1.4 * style, abs=2 * pitch)
    assert pitch <= style / 4
    assert len(_hits(map_view, (400, 900)))
    assert edges.calls[-1][1] == 9
    assert StreetMap(ground, Edges()).mesh(*node, style=style) is None
    with pytest.raises(ValueError):
        roads.mesh(0, 0, 0)


def test_l2_rim_matches_near_grade_at_a_relief_break(ground):
    points = [(450, 362), (1250, 385)]
    surface = StreetSurface(ground, Graph(points, [(0, 1, [], {"width": 18})]))
    roads = StreetMap(ground, Edges((1, points, 18)), grade_offset=surface.grade_offset)
    near = world_triangles(surface, (1, 1, 0))
    far = world_triangles(roads, (2, 1, 0))
    for z in np.arange(364, 382, 0.125):
        a, b = _hits(near, (800, z)), _hits(far, (800, z))
        assert bool(len(a)) == bool(len(b))
        if len(a):
            np.testing.assert_allclose(a, b[0], atol=1e-5)


def test_country_simplification_keeps_closed_roundabout(ground):
    ring = [(875, 880), (880, 875), (885, 880), (880, 885), (875, 880)]
    roads = StreetMap(ground, Edges((1, ring, 8)))
    triangles = world_triangles(roads, (6, 0, 0), style=1024)
    assert len(triangles) > 0


def test_country_overlap_coalesces_without_joining_grades(ground):
    points = [(40, 260), (750, 260)]
    roads = StreetMap(ground, Edges((1, points, 10), (2, points, 10), (3, points, 10, 1)))
    triangles = world_triangles(roads, (2, 0, 0), style=128)
    polys = shapely.polygons(triangles[..., [0, 2]])
    area = shapely.area(shapely.union_all(polys))
    assert np.sum(shapely.area(polys)) == pytest.approx(2 * area, rel=1e-6)
    hits = np.unique(_hits(triangles, (452, 273)))
    assert np.ptp(hits) == pytest.approx(5, abs=1e-5)



def test_country_scale_blends_linked_axes_through_a_mixed_terrain_rim(ground):
    # L6 and L7 have the same atlas lattice pitch here, independent of which
    # height mesh the current terrain cut draws.
    edges = Edges((1, [(23000, 3000), (25600, 3400)], 8),
                  (2, [(25600, 3400), (27500, 3750)], 7))
    roads = StreetMap(ground, edges)
    fine = world_triangles(roads, (6, 1, 0), style=1024)
    coarse = world_triangles(roads, (7, 1, 0), style=1024)
    for z in np.linspace(3000, 3800, 9):
        assert len(_hits(fine, (25600, z)))
        assert len(_hits(coarse, (25600, z)))
