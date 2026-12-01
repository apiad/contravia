"""The shore band: a beach, a cliff and a mangrove are each drawn on their own fine grid."""

import numpy as np

from contravia.rules import shore as rules
from contravia.stream.ctr import Writer
from contravia.stream.shore import Coast, band, surface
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


def test_the_rocky_band_adds_mesh_triangles_and_mangroves_use_the_field(tmp_path):
    from contravia.rules.species import SPECIES
    from contravia.stream.forest import Forest

    terrain = Terrain(island(tmp_path), cell=200.0)
    forest = Forest(None, terrain)
    try:
        cliff = (0, 5, 8)
        ground = terrain.mesh(*cliff, cover=False)
        dressed = terrain.mesh(*cliff, cover=False, nature=True)
        assert len(dressed.indices) > len(ground.indices)
        assert np.isfinite(dressed.positions).all()
        assert dressed.indices.max() < len(dressed.positions)
        node = (0, 10, 8)
        field, _ = surface(terrain, *terrain.node_box(*node))
        xz, y = rules.mangroves(field)
        actual = forest.rows(*node, field=field)
        mangle = actual.species == SPECIES.index("mangle")
        assert len(xz) > 0 and mangle.any()
        np.testing.assert_array_equal(actual.xz[mangle], xz)
        np.testing.assert_array_equal(actual.y[mangle], y)
    finally:
        forest.close()
        terrain.close()


def test_riprap_candidates_do_not_repeat_at_a_stream_node_boundary():
    from dataclasses import replace

    d = np.zeros((41, 41))
    w = np.zeros((*d.shape, len(rules.BAND)))
    w[..., rules.RIPRAP] = 1
    field = rules.Field(0.0, 0.0, d, w, np.ones_like(d), d, None, None, None, step=5.0, side=200.0)
    left, seeds = rules.riprap(field)
    right, next_seeds = rules.riprap(replace(field, x0=200.0))
    assert len(left) and len(right)
    assert left[:, 0].max() < 200 <= right[:, 0].min()
    assert not np.intersect1d(seeds, next_seeds).size


def test_an_inland_water_band_keeps_its_level_and_blends_colours(tmp_path):
    class Lake:
        def raster(self, x, z):
            wet = (x > 500) & (x < 575)
            return wet, np.where(wet, 1.5, np.nan)

    terrain = Terrain(island(tmp_path), cell=200.0)
    terrain.water = Lake()
    try:
        node = (0, 2, 4)  # entirely inland, with a strip of water above sea level
        field, types = surface(terrain, *terrain.node_box(*node))
        assert rules.BANK in types
        assert np.isclose(field.level([530], [900])[0], 1.5)
        mesh = terrain.mesh(*node, nature=True)
        assert np.isfinite(mesh.colors).all() and len(mesh.indices) > 0
    finally:
        terrain.close()


def test_coastal_faces_replace_base_coverage_on_land(tmp_path):
    import shapely

    terrain = Terrain(island(tmp_path))
    terrain.coast = Coast({"beach": shapely.box(-100, 1600, 1000, 1950)})
    try:
        # Stay just inland of the waterline, where the band rejoins the base surface.
        mesh = terrain.mesh(0, 2, 8)
        xz = mesh.positions[mesh.indices.reshape(-1, 3)][:, :, (0, 2)]
        polygons = shapely.polygons(xz)
        window = shapely.box(1, 1, 199, 110)
        shapes = shapely.intersection(polygons[shapely.intersects(polygons, window)], window)
        assert np.isclose(shapely.area(shapes).sum(), window.area)
        assert np.isclose(shapely.union_all(shapes).area, window.area)
    finally:
        terrain.close()


def test_narrow_stream_keeps_water_and_the_dry_bank_uses_ground_detail(tmp_path, monkeypatch):
    from contravia.stream import world

    class Stream:
        def raster(self, x, z):
            wet = np.abs(x - (510 + 0.1 * (z - 800))) < 2.5
            return wet, np.where(wet, 1.5, np.nan)

    terrain = Terrain(island(tmp_path))
    terrain.water = Stream()
    rendered = []
    replace = world.replace_band_cells

    def record(band, *args, **kwargs):
        result = replace(band, *args, **kwargs)
        rendered.append(band)
        return result

    monkeypatch.setattr(world, "replace_band_cells", record)
    try:
        for node in [(0, 2, 4), (0, 2, 5)]:
            mesh = terrain.mesh(*node)
            # Aprons on both sides of this crossing formerly rose above the channel.
            triangles = mesh.positions[mesh.indices.reshape(-1, 3)]
            xz = triangles[:, :, (0, 2)]
            assert (xz >= 0).all() and (xz <= 200).all()
            vertical = np.ptp(triangles[:, :, 2], axis=1) == 0
            at_join = triangles[:, 0, 2] == (200 if node[2] == 4 else 0)
            channel = np.abs(triangles[:, :, 0] - 130).max(axis=1) < 2.51
            wall = triangles[vertical & at_join & channel]
            assert len(wall) and np.isclose(wall[:, :, 1][wall[:, :, 0] == 130].max(), 1.54)
            band = rendered[-1]
            positions, distance = band["positions"], band["d"]
            for row in np.unique(positions[:, 2]):
                assert (distance[positions[:, 2] == row] < 0).any()
            wet_faces = (distance[band["faces"].reshape(-1, 3)] < 0).all(axis=1)
            assert wet_faces.any()
            assert np.allclose(positions[distance < 0, 1], 1.54)
            from manifoldx.resources import SURFACE_TERRAIN, SURFACE_WATER

            # Every triangle has a single shader. The two subsets share their
            # waterline and carry separate parameters on either side of it.
            ids = mesh.surfaces[mesh.indices.reshape(-1, 3)]
            assert (ids == ids[:, :1]).all()
            wet = mesh.surfaces == SURFACE_WATER
            assert wet.any() and (mesh.facade[wet, 2] >= -1e-5).all()
            assert np.allclose(mesh.facade[wet, 3], 0)
            dry = mesh.surfaces == SURFACE_TERRAIN
            lookup = {tuple(pos): w for pos, w in zip(mesh.positions[dry], mesh.facade[dry])}
            outer = positions[band["ground_share"] > .999].astype(np.float32)
            assert len(outer) and all(lookup[tuple(pos)][:2].sum() > .99 for pos in outer)
    finally:
        terrain.close()


def test_rock_clearance_keeps_the_seed_and_geometry_of_the_adjacent_rock():
    from contravia.mesh import MeshBuilder

    xz = np.array([[10., 12.], [14., 12.]])
    seeds = np.array([3, 5], dtype=np.uint64)
    y = np.array([2., 2.])
    filtered, adjacent = MeshBuilder(), MeshBuilder()

    def clear(points, base, radius, height):
        np.testing.assert_array_equal(points, xz)
        np.testing.assert_array_equal(base, y)
        assert np.all(radius > height)
        return np.array([False, True])

    rules.rock_mesh(filtered, xz, seeds, y, scatter_clear=clear)
    rules.rock_mesh(adjacent, xz[1:], seeds[1:], y[1:])
    actual, expected = filtered.to_meshdata(0, 0), adjacent.to_meshdata(0, 0)
    for attr in ("positions", "normals", "colors", "indices"):
        np.testing.assert_array_equal(getattr(actual, attr), getattr(expected, attr))
