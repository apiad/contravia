"""The terrain answers heights and builds a node the streamer can draw."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import shapely

from contravia import coast

from contravia.rules.ground import GROUND, SEA
from contravia.stream.ctr import Writer
from contravia.stream.world import Terrain


def terrain(tmp_path, rows=64, cols=80):
    """A small packed island at 90 m: a plateau at 20 m, a 70 m hill and the sea around it."""
    h = np.zeros((rows, cols), np.int16)
    h[8:56, 8:72] = 200
    h[20:36, 24:44] = 700
    mips = [h]
    while len(mips) < 4:
        a = mips[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        mips.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    path = tmp_path / "island.ctr"
    Writer((0.0, 0.0), 90.0, mips).run(path, jobs=1)
    return Terrain(path, cell=90.0, levels=4)


def test_height_is_bilinear_from_the_finest_level(tmp_path):
    t = terrain(tmp_path)
    try:
        assert float(t.height(90.0 * 10, 90.0 * 10)) == 20.0
        assert float(t.height(90.0 * 30, 90.0 * 30)) == 70.0
        # outside the packed grid there is sea, not a missing value
        assert float(t.height(-10_000.0, -10_000.0)) == 0.0
        mid = float(t.height(np.array([90.0 * 10]), np.array([90.0 * 3]))[0])
        assert 0.0 <= mid <= 70.0
    finally:
        t.close()


def test_a_node_mesh_sits_on_the_heights_and_has_an_apron(tmp_path):
    t = terrain(tmp_path)
    try:
        mesh = t.mesh(0, 24, 20)  # a 90 m node over the hill
        x0, z0, side = t.node_box(0, 24, 20)
        assert side == 90.0
        assert len(mesh.positions) == (16 + 3) ** 2
        assert mesh.indices.ndim == 1 and mesh.indices.size == 3 * (16 + 2) ** 2 * 2
        assert mesh.surfaces is not None and len(mesh.surfaces) == len(mesh.positions)
        assert mesh.indices.max() < len(mesh.positions)
        assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-5)
        assert np.allclose(mesh.colors, np.float32(GROUND))  # no cover in this pack: the ground's tone
        # the 17 x 17 inner samples are the terrain under them
        inner = mesh.positions.reshape(19, 19, 3)[1:-1, 1:-1]
        # mesh positions are node-relative; the height query takes world coordinates
        world_x = inner[..., 0].ravel() + x0
        world_z = inner[..., 2].ravel() + z0
        assert np.allclose(inner[..., 1].ravel(), t.height(world_x, world_z), atol=1e-4)
        # the apron hangs below the border, so a LOD seam has no hole
        ys = mesh.positions.reshape(19, 19, 3)[..., 1]
        assert ys[0].mean() < ys[1].mean()
        assert ys[-1].mean() < ys[-2].mean()
    finally:
        t.close()


def test_the_coast_is_cut_exactly_at_the_sea(tmp_path):
    t = terrain(tmp_path)
    try:
        mesh = t.mesh(0, 7, 20)  # the plateau starts at x = 720 m, this node spans 630 to 720
        ys = mesh.positions[mesh.indices, 1]  # the vertices the mesh draws
        assert ys.min() >= SEA - 1e-4  # nothing under the water
        assert ys.max() > SEA  # and the land above it
        assert np.count_nonzero(np.isclose(ys, SEA, atol=1e-4)) >= 2  # the waterline, a line not a step
        assert len(mesh.indices) < 3 * (16 + 2) ** 2 * 2  # the sea's triangles are gone
        # an inland node keeps every triangle
        land = t.mesh(0, 30, 30)
        assert len(land.indices) == 3 * (16 + 2) ** 2 * 2 and land.positions[land.indices, 1].min() > SEA
        # a node with nothing but sea is an empty cell, not a mesh of zero triangles
        assert t.mesh(0, 0, 0) is None
    finally:
        t.close()


def test_coarse_terrain_respects_mapped_water_even_if_the_mip_is_elevated(tmp_path):
    coast.save(shapely.box(3100, 0, 8000, 8000), tmp_path / coast.NAME)
    t = terrain(tmp_path)
    try:
        assert float(t.height(2160, 2160)) > SEA
        assert t.mesh(4, 1, 1) is None
        assert t.mesh(4, 3, 1) is not None
        assert t.mesh(0, 24, 24) is not None
    finally:
        t.close()


def test_overview_keeps_a_channel_narrower_than_its_sample_spacing(tmp_path):
    channel = shapely.box(2302, 0, 2308, 8000)
    coast.save(shapely.box(0, 0, 8000, 8000).difference(channel), tmp_path / coast.NAME)
    t = terrain(tmp_path)
    try:
        for level, a, b in ((2, 6, 6), (3, 3, 3), (4, 1, 1)):
            ground = t.mesh(level, a, b)
            x, z, _ = t.node_box(level, a, b)
            plan = ground.positions[ground.indices.reshape(-1, 3)][..., [0, 2]] + [x, z]
            triangles = shapely.polygons(plan)
            assert not shapely.intersects(triangles, shapely.LineString([(2305, 2190), (2305, 2460)])).any()
            assert shapely.covers(triangles, shapely.Point(2280, 2350)).any()
            assert shapely.covers(triangles, shapely.Point(2330, 2350)).any()
    finally:
        t.close()


def test_coast_mesh_builders_do_not_share_prepared_geos_geometry(tmp_path):
    coast.save(shapely.box(2200, 0, 8000, 8000), tmp_path / coast.NAME)
    t = terrain(tmp_path)
    together = Barrier(2)

    def worker():
        land = t._coast_for_worker()
        together.wait(timeout=10)
        for _ in range(8):
            assert t.mesh(3, 3, 3) is not None
        return land

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(worker)
            second = pool.submit(worker)
            assert first.result() is not second.result()
            assert first.result().equals(second.result())
    finally:
        t.close()


def test_the_tree_exists_inside_the_island_and_not_outside(tmp_path):
    t = terrain(tmp_path)
    try:
        assert t.exists(0, 10, 10)
        assert t.exists(3, 0, 0)  # the root reaches it
        assert not t.exists(0, 10_000, 10_000)
        assert t.error(0) < t.error(5)
        assert 0 <= t.mip(90.0) <= t.store.nlevels - 1
        assert t.mip(90_000.0) == t.store.nlevels - 1
        assert 0 <= t.centre[0] <= 80 * 90
    finally:
        t.close()


def test_native_cut_keys_match_exists_on_every_level(tmp_path):
    t = terrain(tmp_path)
    try:
        # A clipped root and fractional cell size exercise both edges of the rectangle.
        t.cell, t.levels, t.origin = 211.25, 6, (-4, -7)
        keys, offsets = t._native_cut_keys()
        assert keys.dtype == np.uint64
        assert offsets[0] == 0 and offsets[-1] == len(keys)
        for level in range(t.levels + 1):
            side = 1 << (t.levels - level)
            expected = [(a << 32) | b for a in range(side) for b in range(side) if t.exists(level, a, b)]
            assert keys[offsets[level]:offsets[level + 1]].tolist() == expected
    finally:
        t.close()
