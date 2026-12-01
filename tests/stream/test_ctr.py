"""The .ctr file round-trips every level, and refuses a file that was cut or rewritten."""

import numpy as np
import pytest

from contravia.stream.ctr import Store, Writer, mask_rle, mask_unrle


def pyramid(rows=90, cols=120, levels=3):
    """A small island: sea, a coast and a hill with a coarse step under it."""
    rng = np.random.default_rng(7)
    h = np.zeros((rows, cols), np.int16)
    h[10:80, 10:110] = 20
    h[30:50, 40:70] = 450 + rng.integers(-15, 15, size=(20, 30)).astype(np.int16)
    out = [h]
    while len(out) < levels:
        a = out[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        out.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    return out


def test_every_level_round_trips(tmp_path):
    mips = pyramid()
    path = tmp_path / "probe.ctr"
    info = Writer((1_000.0, -2_000.0), 90.0, mips).run(path, jobs=2)
    store = Store(path)
    try:
        assert store.nlevels == len(mips)
        assert (store.ox, store.oz, store.step) == (1_000.0, -2_000.0, 90.0)
        for level in range(store.nlevels):
            rows, cols = store.dims(level)
            got = store.window(level, 0, 0, rows, cols)
            assert np.array_equal(got, mips[level][:rows, :cols]), f"level {level} differs"
        assert info["bytes"] == path.stat().st_size
    finally:
        store.close()


def test_the_cover_classes_round_trip_at_every_level(tmp_path):
    mips = pyramid(levels=3)
    classes = [np.where(m > 0, 30, 0).astype(np.uint8) for m in mips]
    classes[0][20:30, 20:30] = 50
    path = tmp_path / "classed.ctr"
    Writer((0.0, 0.0), 90.0, mips, classes).run(path, jobs=1)
    store = Store(path)
    try:
        assert store.flags & 1  # the file says it carries classes
        for level, want in enumerate(classes):
            rows, cols = store.dims(level)
            got = store.classes(level, 0, 0, rows, cols)
            assert np.array_equal(got, want[:rows, :cols]), f"level {level} differs"
        assert store.classes(0, 20, 20, 30, 30)[0, 0] == 50
    finally:
        store.close()


def test_the_minority_class_round_trips_at_every_level(tmp_path):
    mips = pyramid(levels=3)
    classes = [np.where(m > 0, 30, 0).astype(np.uint8) for m in mips]
    minors = [np.where(m > 0, 0, 0).astype(np.uint8) for m in mips]
    minors[0][25:35, 25:40] = ((2 + 1) << 4) | 5  # crops, a third of the cell
    minors[1][12:18, 12:20] = ((5 + 1) << 4) | 15  # built-up
    path = tmp_path / "mixed.ctr"
    Writer((0.0, 0.0), 90.0, mips, classes, minors).run(path, jobs=1)
    store = Store(path)
    try:
        for level, want in enumerate(minors):
            rows, cols = store.dims(level)
            got = store.minority(level, 0, 0, rows, cols)
            assert np.array_equal(got, want[:rows, :cols]), f"level {level} differs"
        assert store.minority(0, 25, 25, 26, 26)[0, 0] == 0x35
        assert not store.minority(0, 0, 0, 20, 20).any()  # sea cells carry none
    finally:
        store.close()


def test_a_file_without_classes_reads_zeros(tmp_path):
    mips = pyramid(levels=2)
    path = tmp_path / "plain.ctr"
    Writer((0.0, 0.0), 90.0, mips).run(path, jobs=1)
    store = Store(path)
    try:
        assert not store.flags & 1
        assert not store.classes(0, 0, 0, *store.dims(0)).any()
    finally:
        store.close()


def test_sea_is_not_stored_and_residuals_are_smaller(tmp_path):
    mips = pyramid(levels=4)
    info = Writer((0.0, 0.0), 90.0, mips).run(tmp_path / "t.ctr", jobs=1)
    assert info["per_level"][0]["raw"] < mips[0].nbytes  # the mask leaves the sea out
    assert sum(s["bytes"] for s in info["per_level"].values()) < sum(m.nbytes for m in mips)


def test_a_corrupt_chunk_is_refused(tmp_path):
    mips = pyramid(levels=2)
    path = tmp_path / "t.ctr"
    Writer((0.0, 0.0), 90.0, mips).run(path, jobs=1)
    store = Store(path)
    entry = next(iter(store.index.values()))
    store.close()
    data = bytearray(path.read_bytes())
    data[entry.offset + entry.csize // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    store = Store(path)
    try:
        with pytest.raises(ValueError, match="crc"):
            store.decode(entry.level, entry.bx, entry.bz)
    finally:
        store.close()


def test_a_file_that_is_not_a_ctr_is_refused(tmp_path):
    path = tmp_path / "no.ctr"
    path.write_bytes(b"not a terrain" * 400)
    with pytest.raises(ValueError, match="not a .ctr"):
        Store(path)


def test_the_mask_rle_survives_runs_of_every_length():
    bits = np.array([0, 1, 1, 1, 0, 0, 1] * 9, bool)
    data = mask_rle(bits)
    assert np.array_equal(mask_unrle(data, len(bits)), bits)


def test_concurrent_decodes_account_for_one_cached_block(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from contravia.stream.ctr import _size

    path = tmp_path / "concurrent.ctr"
    Writer((0.0, 0.0), 90.0, pyramid()).run(path, jobs=1)
    store = Store(path)
    try:
        start = Barrier(4, timeout=5)
        reconstruct = store._reconstruct

        def simultaneous(entry, chunk):
            start.wait()
            return reconstruct(entry, chunk)

        monkeypatch.setattr(store, "_reconstruct", simultaneous)
        with ThreadPoolExecutor(4) as pool:
            blocks = list(pool.map(lambda _: store.decode(store.nlevels - 1, 0, 0), range(4)))
        assert all(block is blocks[0] for block in blocks)
        assert store._bytes == _size(blocks[0])
    finally:
        store.close()
