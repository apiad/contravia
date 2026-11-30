"""The shore band: a beach, a cliff and a mangrove are each drawn on their own fine grid."""

import numpy as np

from contravia.rules import shore as rules
from contravia.stream.ctr import Writer
from contravia.stream.shore import Coast, band
from contravia.stream.world import Terrain


def island(tmp_path):
    """A coast at z = 1800 m in three stretches: flat beach, a cliff and a mangrove flat."""
    heights = np.zeros((40, 40), np.int16)
    classes = np.zeros((40, 40), np.uint8)
    heights[:20, :] = 20  # two metres of land
    classes[:20, :] = 30
    heights[:20, 11:22] = (150 + (19 - np.arange(20)) * 10)[:, None].astype(np.int16)
    classes[:20, 22:30] = 30
    classes[14:20, 22:30] = 95  # mangrove along the water
    mips = [heights]
    while len(mips) < 4:
        a = mips[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        mips.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    cls = []
    for m in mips:
        a = np.zeros(m.shape, np.uint8)
        r, c = min(m.shape[0], 20), min(m.shape[1], 30)
        a[:r, :c] = 30
        a[:min(r, 7), 5:min(c, 15)] = 95
        cls.append(a)
    cls[0] = classes
    path = tmp_path / "island.ctr"
    Writer((0.0, 0.0), 90.0, mips, cls).run(path, jobs=1)
    return path


def test_a_beach_a_cliff_and_a_mangrove(tmp_path):
    import shapely

    terrain = Terrain(island(tmp_path), cell=200.0)
    terrain.coast = Coast({"beach": shapely.box(-100, 1650, 1000, 1950)})
    try:
        beach = band(terrain, 400.0, 1600.0, 200.0)
        cliff = band(terrain, 1000.0, 1600.0, 200.0)
        mangrove = band(terrain, 2000.0, 1600.0, 200.0)
        assert beach is not None and cliff is not None and mangrove is not None
        assert rules.BEACH in beach["types"]
        assert rules.CLIFF in cliff["types"]
        assert rules.MANGROVE in mangrove["types"]
        for b in (beach, cliff, mangrove):
            assert np.isfinite(b["positions"]).all()
            assert np.allclose(np.linalg.norm(b["normals"], axis=1), 1.0, atol=1e-5)
            assert b["positions"][:, 0].min() >= -1e-3 and b["positions"][:, 0].max() <= 201
            assert b["positions"][:, 2].min() >= -1e-3 and b["positions"][:, 2].max() <= 201
            assert b["faces"].max() < len(b["positions"])
            # the band is the strip near the water, not the node: the coast runs along x, so z stays narrow
            assert b["positions"][:, 2].max() - b["positions"][:, 2].min() < 130
    finally:
        terrain.close()


def test_open_water_has_no_band(tmp_path):
    terrain = Terrain(island(tmp_path), cell=200.0)
    try:
        assert band(terrain, 0.0, 2700.0, 200.0) is None  # a node of open sea
    finally:
        terrain.close()
