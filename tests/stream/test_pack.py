"""The pack puts province grids of two steps on one lattice, without interpolating a sample."""

import numpy as np

from contravia import cover
from contravia.cover import CLASSES
from contravia.stream.cover import shares
from contravia.stream.ctr import Store
from contravia.stream.pack import pack, pyramid


def province(path, origin, step, heights):
    np.savez(path, heights=np.asarray(heights, np.float32), heights_origin=np.asarray(origin, float),
             heights_step=np.asarray([step, step], float))


def test_two_steps_land_on_one_lattice(tmp_path):
    built, out = tmp_path / "cuba", tmp_path / "stream" / "island.ctr"
    built.mkdir()
    # La Habana at 30 m: a plateau at 30 m with a 300 m run of it at 60 m
    fine = np.zeros((30, 30), np.float32)
    fine[10:20, 10:20] = 30.0
    fine[12:17, 12:17] = 60.0
    province(built / "la-habana.npz", (0.0, 0.0), 30.0, fine)
    # the provinces at 90 m: a hill at 45 m ten cells east
    coarse = np.zeros((10, 10), np.float32)
    coarse[2:8, 2:8] = 45.0
    province(built / "artemisa.npz", (900.0, 0.0), 90.0, coarse)
    info = pack(built, out, step=90.0, levels=3, jobs=1, verbose=False)
    store = Store(out)
    try:
        assert store.step == 90.0
        grid = store.window(0, 0, 0, store.rows, store.cols) / 10.0
        # the 30 m province keeps every third sample: (300, 300) is the plateau
        assert grid[3, 3] == 30.0
        # (390, 390) is the fine province's higher block, (450, 450) is back on the plateau
        assert grid[5, 5] == 60.0
        assert grid[6, 6] == 30.0
        # the 90 m province is copied as it is, ten cells east
        assert grid[3, 12] == 45.0
        # the sea stays zero
        assert grid[0, 0] == 0.0
        assert info["bytes"] < 1 << 20
    finally:
        store.close()


def test_the_pack_stores_the_cover_class_of_each_land_cell(tmp_path):
    built, out = tmp_path / "cuba", tmp_path / "stream" / "island.ctr"
    built.mkdir()
    heights = np.zeros((10, 10), np.float32)
    heights[2:8, 2:8] = 20.0
    province(built / "artemisa.npz", (0.0, 0.0), 90.0, heights)
    codes = np.full((8, 8), 30, np.uint8)  # grass everywhere
    codes[0, 0] = 80  # a water square: the sea draws it, the ground keeps no tone
    cover.save(cover.Cover(codes, (0.0, 0.0)), built / cover.NAME)
    info = pack(built, out, step=90.0, levels=2, jobs=1, verbose=False)
    store = Store(out)
    try:
        grid = store.window(0, 0, 0, store.rows, store.cols)
        cls = store.classes(0, 0, 0, store.rows, store.cols)
        assert info["cover_cells"] == int((grid > 0).sum())
        assert np.all(cls[grid > 0] == 30)
        assert np.all(cls[grid == 0] == 0)  # the sea and the water square carry no class
        assert np.all(store.classes(1, 0, 0, *store.dims(1))[1:4, 1:4] == 30)
    finally:
        store.close()


def test_a_cell_on_a_class_boundary_keeps_both_classes(tmp_path):
    built, out = tmp_path / "cuba", tmp_path / "stream" / "island.ctr"
    built.mkdir()
    heights = np.zeros((10, 10), np.float32)
    heights[1:9, 1:9] = 20.0
    province(built / "artemisa.npz", (0.0, 0.0), 90.0, heights)
    codes = np.full((8, 8), 30, np.uint8)  # grass west of the 400 m line
    codes[:, 3:] = 50  # built-up east of it
    cover.save(cover.Cover(codes, (0.0, 0.0)), built / cover.NAME)
    info = pack(built, out, step=90.0, levels=3, jobs=1, verbose=False)
    store = Store(out)
    try:
        cls = store.classes(1, 0, 0, *store.dims(1))
        mix = store.minority(1, 0, 0, *store.dims(1))
        # a 180 m cell at x = 180..360 straddles the 300 m line: grass first, built-up second
        r, c = 3, 1
        assert cls[r, c] == 30
        assert mix[r, c] >> 4 == CLASSES.index(50) + 1
        w = shares(cls[r, c], mix[r, c])
        assert 0.3 < w[CLASSES.index(50)] < 0.7
        # a cell well inside the grass keeps one class
        assert mix[0, 0] == 0
        assert info["cover_mixed"] > 0
    finally:
        store.close()


def test_the_pyramid_halves_and_rounds():
    h = np.array([[10, 20, 30, 40], [30, 41, 50, 60], [70, 80, 90, 100], [11, 12, 13, 14]], np.int16)
    levels = pyramid(h, 2)
    assert levels[0].shape == (4, 4)
    assert levels[1].shape == (2, 2)
    assert levels[1][0, 0] == round((10 + 20 + 30 + 41) / 4)
    assert levels[1][1, 1] == round((90 + 100 + 13 + 14) / 4)


def test_the_pack_refuses_a_folder_with_no_relief(tmp_path):
    built = tmp_path / "empty"
    built.mkdir()
    np.savez(built / "index.npz", cells=np.zeros((0, 2), np.int32))
    try:
        pack(built, tmp_path / "x.ctr", verbose=False)
    except ValueError as exc:
        assert "no province" in str(exc)
    else:
        raise AssertionError("an island with no relief must not pack")
