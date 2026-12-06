"""Check building geometry at the streamer's publication boundary."""

import sys
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Point, Polygon

from contravia.stream.building_mesh import contours, mesh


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
