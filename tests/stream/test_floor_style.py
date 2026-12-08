"""The block floor takes the pavement only where the old game paves the block."""

from types import SimpleNamespace

import numpy as np
import shapely

from contravia.stream.building_store import BuildingStore
from contravia.stream.street_section import FLOOR, PAVEMENT
from contravia.stream.streets import PAVEMENT_SURFACE, StreetSurface


def _record(width, regions=()):
    half = width / 2
    ring = [(-half, -half), (-half, half), (half, half), (half, -half), (-half, -half)]
    return SimpleNamespace(origin=(50.0, 50.0), facade={"regions": list(regions)},
                           polygons=[[np.asarray(ring, dtype=float)]])


def _surface(tmp_path, record):
    (tmp_path / "buildings.sqlite").touch()
    surface = StreetSurface.__new__(StreetSurface)
    surface.terrain = SimpleNamespace(folder=tmp_path, node_box=lambda level, a, b: (0.0, 0.0, 100.0))
    surface.block_floor = lambda level, a, b: shapely.box(0.0, 0.0, 100.0, 100.0)
    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def around(self, bounds):
            return [record]

    return surface, Store()


def test_a_block_built_over_its_land_takes_the_pavement(tmp_path, monkeypatch):
    surface, store = _surface(tmp_path, _record(60.0))
    monkeypatch.setattr(BuildingStore, "discover", staticmethod(lambda folder: store))
    assert surface.floor_style(0, 0, 0) == (PAVEMENT, PAVEMENT_SURFACE)


def test_a_sparse_block_keeps_the_ground(tmp_path, monkeypatch):
    surface, store = _surface(tmp_path, _record(20.0))
    monkeypatch.setattr(BuildingStore, "discover", staticmethod(lambda folder: store))
    assert surface.floor_style(0, 0, 0) == (FLOOR, 0)


def test_the_old_centre_paves_a_block_the_outskirts_leave_alone(tmp_path, monkeypatch):
    record = _record(40.0, ("La Habana Vieja",))
    surface, store = _surface(tmp_path, record)
    monkeypatch.setattr(BuildingStore, "discover", staticmethod(lambda folder: store))
    assert surface.floor_style(0, 0, 0) == (PAVEMENT, PAVEMENT_SURFACE)
    record.facade["regions"] = []
    assert surface.floor_style(0, 0, 0) == (FLOOR, 0)
