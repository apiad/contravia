"""Check closed ground-level block faces against the normalized street footprint."""

from math import cos, sin, tau

import numpy as np
import pytest
import shapely

from contravia.stream.blocks import BlockFace, BlockFaces
from contravia.stream.road_network import normalize
from contravia.stream.streets import StreetSurface
from contravia.stream.structures import cut_ground
from tests.stream.test_streets import Graph, Ground


class BoundedGraph(Graph):
    """The test graph with the pack's bounding-box query contract."""

    def query(self, bounds, level=0):
        x0, z0, x1, z1 = bounds
        found = []
        for ref, (edge, _, _) in self.lines.items():
            points = np.asarray([self.nodes[edge["a"]]["xz"], *self.knots[ref], self.nodes[edge["b"]]["xz"]])
            if (points[:, 0].max() >= x0 and points[:, 0].min() <= x1
                    and points[:, 1].max() >= z0 and points[:, 1].min() <= z1):
                found.append(ref)
        return tuple(sorted(found))


def packed(nodes, lines, graph_type=Graph):
    """A StreetSurface over a normalized pack, as the streaming reader sees it."""
    graph = graph_type(nodes, lines)
    graph.road_rules = 5
    edges = [dict(graph.edge(ref), knots=[], profile=ref - 1) for ref in graph.lines]
    profiles = [graph.profile(ref) for ref in graph.lines]
    for profile in profiles:
        profile.update(forward=True, backward=True, general_access=True)
    normalize({"edges": edges, "profiles": profiles, "nodes": graph.nodes})
    for ref, edge in enumerate(edges, 1):
        _, alignment, profile = graph.lines[ref]
        graph.lines[ref] = edge, alignment, profile
    return StreetSurface(Ground(), graph)


def square(*, right_layer=0, graph_type=Graph):
    tags = {"highway": "residential"}
    return packed([(0, 0), (100, 0), (100, 100), (0, 100)], [
        (0, 1, [], tags),
        (1, 2, [], {**tags, "layer": right_layer}),
        (2, 3, [], tags),
        (3, 0, [], tags),
    ], graph_type=graph_type)


def divided(span):
    main = {"highway": "primary", "oneway": "yes", "name": "Avenida"}
    local = {"highway": "residential", "name": "Calle"}
    return packed([(0, 0), (100, 0), (100, span), (0, span)], [
        (0, 1, [], main), (2, 3, [], main),
        (0, 3, [], local), (1, 2, [], local),
    ])


def test_a_closed_face_uses_the_refined_footprint_not_the_centre_lines():
    surface = square()
    faces = surface.blocks.around((0, 0, 100, 100))
    assert len(faces) == 1
    face, = faces
    # Each 8 m carriageway eats 4 m on both sides of the 100 m centre-line square.
    assert face.area == pytest.approx(92 * 92, rel=1e-6)
    assert face.centre == pytest.approx((50, 50), abs=0.5)
    assert len(face.sources) == 4
    assert all(source.startswith("e:") for source in face.sources)


def test_a_tile_border_never_invents_a_closing_road():
    surface = square(graph_type=BoundedGraph)
    # The context sees only the top and right roads: the ring is open, so no face exists.
    border = BlockFaces(surface, halo=10.0)
    assert border.around((40, 40, 200, 200)) == ()


def test_a_neighbouring_tile_request_returns_the_same_identity():
    surface = square()
    left = surface.blocks.around((-50, -50, 20, 150))
    right = surface.blocks.around((20, -50, 150, 150))
    assert len(left) == len(right) == 1
    assert left[0].id == right[0].id
    assert left[0].polygon.symmetric_difference(right[0].polygon).area < 1e-9
    # The tile API, not only the probe, agrees across a seam the face spans.
    a, b = surface.blocks.at(0, 2, 2), surface.blocks.at(0, 3, 2)
    assert {face.id for face in a} == {face.id for face in b} == {left[0].id}


def test_a_bridge_does_not_close_a_block_at_ground_level():
    assert square(right_layer=0).blocks.around((0, 0, 100, 100))
    bridge = square(right_layer=1)
    assert bridge.blocks.around((0, 0, 100, 100)) == ()
    # A bridge portal belongs to the deck; a tunnel entry cuts the ground and keeps its opening.
    assert bridge.ground_junction_boundary("1") is None
    assert bridge.block_junction_boundary("1") is None
    tunnel = square(right_layer=-1)
    assert tunnel.blocks.around((0, 0, 100, 100)) == ()
    assert tunnel.ground_junction_boundary("1") is None
    assert tunnel.block_junction_boundary("1") is not None


def test_only_a_true_wide_block_between_carriageways_counts():
    assert divided(21).blocks.around((-20, -20, 120, 140)) == ()
    faces = divided(46).blocks.around((-20, -20, 120, 140))
    assert len(faces) == 1
    assert faces[0].area == pytest.approx(92 * 38, rel=0.02)
    assert faces[0].centre == pytest.approx((50, 23), abs=1.0)


def test_a_small_slip_lane_triangle_is_not_a_block():
    def block(kind):
        tags = {"highway": "residential", "width": 2}
        return packed([(0, 0), (20, 0), (20, 8), (0, 8)], [
            (0, 1, [], {**tags, "highway": kind}),
            (1, 2, [], tags), (2, 3, [], tags), (3, 0, [], tags),
        ])

    assert block("primary_link").blocks.around((-10, -10, 30, 18)) == ()
    assert len(block("residential").blocks.around((-10, -10, 30, 18))) == 1


def test_a_roundabout_island_is_not_a_block():
    ring = [(40 + 25 * cos(i * tau / 8), 40 + 25 * sin(i * tau / 8)) for i in range(8)]
    surface = packed([*ring, (95, 40)], [
        (i, (i + 1) % 8, [], {"highway": "secondary", "junction": "roundabout"}) for i in range(8)
    ] + [(0, 8, [], {"highway": "residential"})])
    assert surface.blocks.around((0, 0, 100, 100)) == ()


def test_tile_faces_are_computed_once_and_cached():
    surface = square()
    first = surface.blocks.at(0, 2, 2)
    assert surface.blocks.computes == 1
    second = surface.blocks.at(0, 2, 2)
    assert surface.blocks.computes == 1
    assert first and first[0] is second[0]
    assert surface.blocks.at(0, 3, 2)[0] is first[0]
    assert surface.blocks.at(1, 1, 1)[0] is first[0]
    assert surface.blocks.computes == 1


def test_block_regions_reopen_from_cache_and_ignore_changed_pack(tmp_path):
    def packed_surface():
        surface = square()
        surface.terrain.folder = tmp_path
        surface.graph._signature = (1, 2, 3, 4, 5)
        return surface

    terrain = tmp_path / "island.ctr"
    terrain.write_bytes(b"old")
    original = packed_surface()
    face, = original.blocks.at(0, 2, 2)
    assert original.blocks.computes == 1

    reopened = packed_surface()
    cached, = reopened.blocks.at(1, 1, 1)
    assert (cached.id, cached.sources) == (face.id, face.sources)
    assert cached.polygon.equals_exact(face.polygon, 0)
    assert reopened.blocks.computes == 0

    terrain.write_bytes(b"new terrain")
    changed = packed_surface()
    assert changed.blocks.at(0, 2, 2)[0].id == face.id
    assert changed.blocks.computes == 1


def test_block_floor_trims_the_rendered_top_across_tiles(monkeypatch):
    surface = square()
    # Deliberately overrun the road with the input face to exercise the final trim.
    block = BlockFace(1, shapely.box(75, 35, 105, 45), ())
    monkeypatch.setattr(surface.blocks, "at", lambda *_: (block,))
    floors = []
    for a in (3, 4, 5):
        x, z, side = surface.terrain.node_box(0, a, 2)
        floor = shapely.transform(surface.block_floor(0, a, 2), lambda xz, offset=(x, z): xz + offset)
        road, _ = surface._top(0, a, 2)
        road = shapely.union_all(shapely.polygons(road[..., [0, 2]]))
        expected = block.polygon.intersection(shapely.box(x, z, x + side, z + side)).difference(road)
        assert floor.symmetric_difference(expected).area < 1e-8
        assert floor.intersection(road).area < 1e-8
        floors.append(floor)
    assert floors[0].intersection(floors[1]).length == pytest.approx(5)
    assert floors[0].intersection(floors[1]).area == 0
    assert 0 < sum(floor.area for floor in floors) < 150


def test_block_floor_replaces_terrain_on_the_same_slope_and_leaves_water():
    from manifoldx.resources import SURFACE_WATER

    points = np.array([[0, 2, 0], [0, 5, 6], [6, 8, 0],
                       [6, 8, 0], [0, 5, 6], [6, 11, 6]], dtype=np.float32)
    channels = {
        "positions": points,
        "normals": np.tile([-1, 1, -0.5], (6, 1)),
        "colors": np.ones((6, 3)),
        "surfaces": np.array([0] * 3 + [SURFACE_WATER] * 3),
    }
    floor = shapely.box(1, 1, 5, 5)
    color = (0.44, 0.41, 0.36)
    mesh, faces = cut_ground(floor, channels, np.arange(6), floor_color=color)
    tris = mesh["positions"][faces]
    x, y, z = np.moveaxis(tris, -1, 0)
    np.testing.assert_allclose(y, 2 + x + 0.5 * z, atol=1e-6)
    polys = shapely.polygons(tris[..., [0, 2]])
    assert sum(shapely.area(polys)) == pytest.approx(36)
    assert shapely.union_all(polys).area == pytest.approx(36)
    painted = (mesh["colors"][faces[:, 0]] == color).all(axis=1)
    assert sum(shapely.area(polys[painted])) == pytest.approx(8)
    np.testing.assert_array_equal(faces[mesh["surfaces"][faces[:, 0]] == SURFACE_WATER], [[3, 4, 5]])


def test_folded_corridor_is_repaired_before_precision_reduction(monkeypatch):
    surface = square()
    # The corridor sides cross at a tight bend. Snap the repaired ribbon, not the bow tie.
    left = np.array([[0, 0, 0], [4, 0, 4], [8, 0, 0]])
    right = np.array([[8, 0, 4], [4, 0, 0], [0, 0, 4]])
    monkeypatch.setattr(surface, "ground_corridor_boundary", lambda ref: (ref, (left, right)))
    *_, ribbon = surface.blocks._corridor(1)
    assert ribbon.is_valid
    assert ribbon.area == pytest.approx(16)


def test_native_floor_builder_passes_the_footprint_to_the_terrain():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from contravia.stream.entry import StreamApp
    from contravia.stream.layers import Layers

    app = StreamApp.__new__(StreamApp)
    footprint = shapely.box(1, 2, 10, 20)
    structures = object()
    app.street_surface = SimpleNamespace(block_floor=Mock(return_value=footprint),
                                         floor_style=Mock(return_value=((0.40, 0.38, 0.34), 9)),
                                         structures=structures)
    app.terrain = SimpleNamespace(mesh=Mock())
    app.layers = Layers()
    app.scatter_clear = None

    assert app._floor_node(0, 3, 5) is app.terrain.mesh.return_value
    app.street_surface.block_floor.assert_called_once_with(0, 3, 5)
    app.street_surface.floor_style.assert_called_once_with(0, 3, 5)
    app.terrain.mesh.assert_called_once_with(0, 3, 5, cover=True, nature=True, scatter_clear=None,
                                            structures=structures, block_floor=footprint,
                                            floor_color=(0.40, 0.38, 0.34), floor_surface=9)
