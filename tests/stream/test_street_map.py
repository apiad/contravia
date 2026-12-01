"""Exercise the far road mesh against packed terrain and the indexed edge contract."""

import numpy as np
import pytest
import shapely

from contravia.stream.ctr import Writer
from contravia.stream.street_map import CLEARANCE, MIN_LEVEL, StreetMap
from contravia.stream.streets import _hits
from contravia.stream.world import Terrain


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


def world_triangles(roads, node):
    mesh = roads.mesh(*node)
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


def test_country_width_fits_over_the_same_physical_axis(ground):
    node = (9, 1, 0)
    border = ground.node_box(*node)[0]
    roads = StreetMap(ground, Edges((1, [(border - 800, 300), (border + 800, 300)], 8)))
    physical = world_triangles(roads, (8, 1, 0))
    map_view = world_triangles(roads, node)
    assert np.ptp(physical[..., 2]) == 8
    assert np.ptp(map_view[..., 2]) == 100
    assert bool(len(_hits(physical, (border, 301))))
    assert bool(len(_hits(map_view, (border, 301))))
    assert StreetMap(ground, Edges()).mesh(*node) is None
    with pytest.raises(ValueError):
        roads.mesh(0, 0, 0)
