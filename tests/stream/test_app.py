"""Slice 0 opens the packed island on manifoldx's native engine, drives on it and shows the map."""

import math
import os

import numpy as np
import pytest

pytest.importorskip("manifoldx._core_native")

from contravia.stream.ctr import Writer


def packed(tmp_path, rows=64, cols=80, wood=False):
    """A small packed island at 90 m: a plateau at 20 m, a 70 m hill and the sea around it."""
    h = np.zeros((rows, cols), np.int16)
    h[8:56, 8:72] = 200
    h[20:36, 24:44] = 700
    mips = [h]
    while len(mips) < 4:
        a = mips[-1]
        r, c = a.shape[0] // 2, a.shape[1] // 2
        mips.append(np.round(a[:2 * r, :2 * c].reshape(r, 2, c, 2).mean(axis=(1, 3))).astype(np.int16))
    classes = [np.where(m > 0, 30, 0).astype(np.uint8) for m in mips]
    if wood:
        classes[0][12:20, 12:20] = 10  # woods where the car starts, around (1300, 1400)
    Writer((0.0, 0.0), 90.0, mips, classes).run(tmp_path / "island.ctr", jobs=1)
    return tmp_path


def native(monkeypatch):
    """Select the native engine for this test and return manifoldx, or skip without it."""
    monkeypatch.setenv("MANIFOLDX_CORE", "rust")
    import manifoldx as mx
    from manifoldx._core import _selection

    if _selection()[0] != "rust":
        pytest.skip("the native manifoldx engine is not installed")
    return mx


def test_slice_zero_drives_on_the_native_engine(tmp_path, monkeypatch):
    mx = native(monkeypatch)
    from contravia.stream.entry import StreamApp

    engine = mx.Engine("stream", width=160, height=90)
    app = StreamApp(engine, packed(tmp_path), at=(1300.0, 1400.0))
    try:
        for _ in range(3):
            engine.render_frame(supersample=1)
        x0, z0, yaw = app.car.x, app.car.z, app.car.yaw
        ahead = np.array([[x0 + math.cos(yaw) * s, z0 + math.sin(yaw) * s]
                          for s in np.arange(0.0, 110.0, 10.0)])
        app.autopilot = (ahead, 0)
        worst = 0.0
        for _ in range(180):
            engine.render_frame(supersample=1)
            worst = max(worst, abs(app.car.y - float(app.terrain.height(app.car.x, app.car.z))))
        assert math.hypot(app.car.x - x0, app.car.z - z0) > 50.0
        assert worst < 0.1
        assert app.streamer is not None and app.streamer.drawn()
    finally:
        app.close()


def test_the_map_opens_on_the_native_engine(tmp_path, monkeypatch):
    mx = native(monkeypatch)
    from contravia.stream.entry import StreamApp

    engine = mx.Engine("stream", width=160, height=90)
    app = StreamApp(engine, packed(tmp_path), screen="map", height=300_000.0)
    try:
        try:
            engine.render_frame(supersample=1)
        except NotImplementedError as error:  # the pinned manifoldx predates the native vertical scale
            pytest.skip(str(error))
        for _ in range(600):  # the first node lands in a build: the map is never drawn empty
            engine.render_frame(supersample=1)
            if app.streamer is not None and app.streamer.drawn():
                break
        assert app.mode == "map"
        assert engine.camera.vertical_scale > 1.0
        assert app.streamer is not None and app.streamer.drawn()
    finally:
        app.close()


def test_the_camera_flies_up_to_the_map_and_down_to_the_ground(tmp_path, monkeypatch):
    mx = native(monkeypatch)
    from contravia.stream.entry import StreamApp

    engine = mx.Engine("stream", width=160, height=90)
    app = StreamApp(engine, packed(tmp_path), at=(1300.0, 1400.0))
    try:
        for _ in range(5):
            engine.render_frame(supersample=1)
        low = float(app.eye[1])
        engine.input._record_key_down("m", ())  # as the window reports it
        engine.render_frame(supersample=1)
        engine.input._record_key_up("m", ())
        assert app.flight is not None and app.mode == "map"
        rising = []
        for _ in range(600):
            engine.render_frame(supersample=1)
            rising.append(float(app.eye[1]))
            if app.flight is None:
                break
        assert app.mode == "map" and app.map is not None
        assert rising[-1] > low and rising[-1] > 100_000.0  # the whole island from the map's height
        assert any(low < h < rising[-1] for h in rising)  # one movement, not a cut
        here = (app.map.x, app.map.z)
        app._fly_down()
        for _ in range(600):
            engine.render_frame(supersample=1)
            if app.flight is None:
                break
        assert app.flight is None and app.mode == "drive"
        assert math.hypot(app.car.x - here[0], app.car.z - here[1]) < 1.0  # the car went down where the map was
        assert abs(app.car.y - float(app.terrain.height(app.car.x, app.car.z))) < 0.1
    finally:
        app.close()


def test_the_stream_command_selects_the_native_engine(monkeypatch):
    from contravia.stream import cli

    monkeypatch.setenv("MANIFOLDX_CORE", "python")
    monkeypatch.delenv("CONTRAVIA_CORE", raising=False)
    assert cli.select_core() == "rust"
    assert os.environ["MANIFOLDX_CORE"] == "rust"

    monkeypatch.setenv("CONTRAVIA_CORE", "python")
    assert cli.select_core() == "python"
    assert os.environ["MANIFOLDX_CORE"] == "python"


def test_the_trees_grow_on_the_drawn_nodes(tmp_path, monkeypatch):
    mx = native(monkeypatch)
    from contravia.stream.entry import StreamApp

    engine = mx.Engine("stream", width=160, height=90)
    app = StreamApp(engine, packed(tmp_path, wood=True), at=(1300.0, 1400.0))
    try:
        for _ in range(90):
            engine.render_frame(supersample=1)
        counts = app.forest.counts()
        assert counts["trees"] > 0
        assert counts["waiting"] < 30  # bakes and spawns still in flight, but no backlog
        assert app.forest.stands
    finally:
        app.close()
