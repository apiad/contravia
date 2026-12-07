"""Check building geometry at the streamer's publication boundary."""

import sys
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Point, Polygon

from contravia.stream.building_mesh import BuildingStreamer, contours, mesh


def test_courtyard_and_slope_share_contours_at_a_seam():
    building = SimpleNamespace(
        id="relation/1", origin=(199.0, 100.0), ground_m=10.0, base_m=0.0, height_m=8.0, facade=None, facade_top=None,
        polygons=((((-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10)),
                   ((-4, -4), (-4, 4), (4, 4), (4, -4), (-4, -4))),),
    )
    terrain = SimpleNamespace(cell=200.0, origin=(0, 0), height=lambda x, z: (x - 199.0) / 5 + 10)
    outer, courtyard = list(contours(building, terrain))
    assert outer[0][:, 0].min() < 200 < outer[0][:, 0].max()
    assert courtyard[0][:, 0].min() < 200 < courtyard[0][:, 0].max()
    assert outer[1].min() < 9
    assert outer[2:] == courtyard[2:] == (10.0, 18.0)
    assert mesh((building,), terrain, 0, 1, 0) is None
    prepared = mesh((building,), terrain, 0, 0, 0)
    triangles = prepared.positions.reshape(-1, 3, 3)
    roof = triangles[np.all(triangles[:, :, 1] == 18.0, axis=1)]
    polygons = [Polygon(tri[:, (0, 2)]) for tri in roof]
    assert sum(poly.area for poly in polygons) == 20 * 20 - 8 * 8
    assert not any(poly.covers(Point(*building.origin)) for poly in polygons)
    assert np.min(triangles[:, :, 1]) < 9


def test_solid_placement_checks_the_oriented_hull_and_keeps_clear_off_road_poses(monkeypatch):
    from contravia.stream.building_placement import clear_position

    building = SimpleNamespace(
        origin=(0.0, 0.0), base_m=0.0, height_m=7.0, ground_m=10.0, facade_top=None,
        polygons=((((-4, -4), (4, -4), (4, 4), (-4, 4), (-4, -4)),),),
    )

    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *_error):
            pass

        def around(self, bounds):
            return (building,)

    reader = SimpleNamespace(discover=lambda _folder: Store())
    monkeypatch.setitem(sys.modules, "contravia.stream.building_store", SimpleNamespace(BuildingStore=reader))
    terrain = SimpleNamespace(height=lambda x, z, near=None: np.broadcast_to(10.0, np.shape(x)))
    wheels = tuple(SimpleNamespace(mount=(x, -0.3, z), radius=0.33, travel=0.14, spring=30000)
                   for x in (-1.6, 1.6) for z in (-0.8, 0.8))
    spec = SimpleNamespace(size=(4.2, 1.5, 1.8), mass=1500, wheels=wheels)

    assert clear_position("", terrain, terrain, spec, 10.0, 0.0, 0.0) == (10.0, 0.0)
    assert clear_position("", terrain, terrain, spec, 5.2, 0.0, np.pi / 2) == (5.2, 0.0)
    assert clear_position("", terrain, terrain, spec, 5.2, 0.0, 0.0) != (5.2, 0.0)
    resolved = clear_position("", terrain, terrain, spec, 0.0, 0.0, 0.0)
    assert resolved is not None
    assert clear_position("", terrain, terrain, spec, *resolved, 0.0) == resolved
    building.base_m = 4.0
    assert clear_position("", terrain, terrain, spec, 0.0, 0.0, 0.0) == (0.0, 0.0)


def _detail_fixture():
    from dataclasses import asdict, replace

    import shapely

    from contravia import regions
    from contravia.rules import facades
    from contravia.stream.building_store import Building
    from contravia.stream.facade_pack import _sides

    shell = [(185, 90), (185, 114), (213, 114), (213, 90), (185, 90)]
    hole = [(194, 98), (204, 98), (204, 106), (194, 106), (194, 98)]
    shape = shapely.MultiPolygon([Polygon(shell, [hole])])
    plan = replace(facades.plan(11, None, regions.Params(), shape.area), type="eclectic",
                   ground=4.5, floor=4.0, storeys=3, bay=4.0, portal=True)
    roads = np.array([[181, 85, 218, 85, 9.0]])
    sides = _sides("way/11", shape, roads, plan, (), tuple, grounded=True)
    payload = dict(asdict(plan), sides=sides, details=True, tanks=True)
    rings = tuple(tuple((x - 199, 100 - z) for x, z in ring) for ring in (shell, hole))
    record = Building("way/11", (199, 100), (rings,), 10, 0, 3, {}, "building", None,
                      payload, plan.roof, plan.height)
    return record, shape, roads, plan


def test_portal_uses_outward_frontage_width_and_solid_recess():
    import shapely

    from contravia.stream.facade_pack import _sides

    record, shape, roads, plan = _detail_fixture()
    shell, courtyard = record.facade["sides"][0]
    assert [side[2] for side in shell] == ["outer", "outer", "outer", "street"]
    assert [side[4] for side in shell] == [False, False, False, True]
    assert all(side[2:] == ("courtyard", 0.0, False) for side in courtyard)

    narrow_road = roads.copy()
    narrow_road[:, 4] = 5.0
    sides = _sides(record.id, shape, narrow_road, plan, (), tuple, grounded=True)
    assert sides[0][0][-1][2:] == ("street", 0.8, False)
    rear = shapely.MultiPolygon([Polygon(shape.geoms[0].exterior,
                                        [[(194, 91), (204, 91), (204, 95), (194, 95)]])])
    assert not _sides(record.id, rear, roads, plan, (), tuple, grounded=True)[0][0][-1][4]
    party = Polygon([(185, 86), (213, 86), (213, 90), (185, 90)])
    assert _sides(record.id, shape, roads, plan, (party,), tuple, grounded=True)[0][0][-1][2:] == (
        "party", 0.0, False)
    clearance = shapely.box(184, 88, 214, 89.5)
    assert _sides(record.id, shape, roads, plan, (), lambda: (clearance,), grounded=True)[0][0][-1][3] == 0.35


def test_native_detail_keeps_roof_void_lod_and_contact(monkeypatch):
    from dataclasses import replace

    import pytest
    from shapely.geometry import LineString

    pytest.importorskip("contravia._contravia_frame")
    from contravia.stream.building_mesh import tile_obstacles
    from contravia.stream.building_placement import clear_position
    from contravia.stream.building_store import BuildingStore

    record, _, _, _ = _detail_fixture()
    terrain = SimpleNamespace(folder="", cell=200.0, origin=(0, 0),
                              height=lambda x, z, near=None: np.broadcast_to(10.0, np.shape(x)))
    near = mesh((record,), terrain, 0, 0, 0)
    far = mesh((record,), terrain, 1, 0, 0)
    assert mesh((record,), terrain, 0, 1, 0) is None
    other = replace(record, origin=(40, 100), id="way/12")
    batch = mesh((other, record), terrain, 0, 0, 0)
    np.testing.assert_array_equal(batch.positions[-len(near.positions):], near.positions)
    np.testing.assert_array_equal(mesh((record,), terrain, 0, 0, 0).colors, near.colors)
    assert len(near.indices) > len(far.indices)
    assert far.positions[:, 1].max() == np.float32(10 + record.facade_top)
    assert near.positions[:, 1].max() > far.positions[:, 1].max()
    triangles = near.positions[near.indices].reshape(-1, 3, 3)
    roofs = triangles[(triangles[:, :, 1] >= 10 + record.facade_roof).all(axis=1)]
    courtyard = Polygon([(194, 98), (204, 98), (204, 106), (194, 106)])
    assert not any(Polygon(tri[:, (0, 2)]).intersection(courtyard).area > 1e-5 for tri in roofs)

    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *_error):
            pass

        def around(self, bounds):
            return (record,)

    monkeypatch.setattr(BuildingStore, "discover", lambda _folder: Store())
    obstacles = tile_obstacles("", terrain, (180, 85, 220, 100))
    walls = [LineString(edge) for edge, (lo, hi), _ in obstacles if lo < 11 < hi]
    columns = [w for w in walls if 90 < w.bounds[1] < 91]
    column_x = columns[0].centroid.x
    assert any(LineString([(column_x, 88), (column_x, 92)]).intersects(w) for w in columns)
    x = column_x - 2
    assert not any(LineString([(x, 88), (x, 92.5)]).intersects(w) for w in walls)
    assert any(LineString([(x, 92.5), (x, 94)]).intersects(w) for w in walls)

    wheels = tuple(SimpleNamespace(mount=(u, -0.3, v), radius=0.33, travel=0.14, spring=30000)
                   for u in (-1.6, 1.6) for v in (-0.8, 0.8))
    spec = SimpleNamespace(size=(4.2, 1.5, 1.8), mass=1500, wheels=wheels)
    assert clear_position("", terrain, terrain, spec, 200, 92.1, 0) == (200, 92.1)
    assert clear_position("", terrain, terrain, spec, 200, 93.4, 0) != (200, 93.4)


def test_building_stream_follows_terrain_cut_and_prefetches_only_player_tile():
    from types import SimpleNamespace

    calls = []
    follower = SimpleNamespace(_follow=lambda *args: calls.append(args))
    local = (0, 4, 8)
    resident = (1, 2, 4)
    terrain = SimpleNamespace(drawn=lambda: {resident, (3, 0, 1)}, street_focus=local,
                              street_prefetch=(local, (0, 4, 9), (2, 1, 2)))
    BuildingStreamer.follow(follower, terrain, 12, 34, 56, view='camera')
    assert calls == [({resident}, (local,), local, True, 12, 34, 56, 'camera')]
