"""Slice 0 opens the packed island on manifoldx's native engine, drives on it and shows the map."""

import math
import os
from time import monotonic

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
        engine.close()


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
        engine.close()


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
        assert rising[-1] > low and 150.0 < rising[-1] <= 250.0  # the map over the car, 200 m up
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
        engine.close()


def test_the_stream_command_selects_the_native_engine(monkeypatch):
    from contravia.stream import cli

    monkeypatch.setenv("MANIFOLDX_CORE", "python")
    monkeypatch.delenv("CONTRAVIA_CORE", raising=False)
    assert cli.select_core() == "rust"
    assert os.environ["MANIFOLDX_CORE"] == "rust"

    monkeypatch.setenv("CONTRAVIA_CORE", "python")
    assert cli.select_core() == "python"
    assert os.environ["MANIFOLDX_CORE"] == "python"


def test_native_nature_loads_and_unloads_after_teleport_and_layer_switch(tmp_path, monkeypatch):
    from contravia.stream.entry import StreamApp

    mx = native(monkeypatch)
    engine = mx.Engine("nature", width=160, height=90)
    app = StreamApp(engine, packed(tmp_path, wood=True), at=(1300.0, 1400.0))
    try:
        # This checks residency and cleanup, including on the software Vulkan runner.
        deadline = monotonic() + 45
        while monotonic() < deadline:
            engine.render_frame(dt=1 / 60)
            counts = app.forest.counts()
            if counts["grass"] and counts["trees"] and not counts["waiting"]:
                break
        assert counts["grass"] > 0 and counts["trees"] > 0 and counts["waiting"] == 0, counts
        handles = [batch for plot in app.forest.plots.values() for _, batch in plot.live.values()]
        assert any(len(batch.indices) > 1 for batch in handles)
        old = {int(i) for batch in handles for i in batch.indices}
        assert old & {e.slot for e in engine.world.query("Transform").read().entities}
        app._teleport_event({"x": 35_000, "z": 35_000})
        assert not app.forest.plots
        assert not old & {e.slot for e in engine.world.query("Transform").read().entities}
        for _ in range(8):
            engine.render_frame(dt=1 / 60)
        assert app.forest.counts()["trees"] == app.forest.counts()["grass"] == 0
        app._teleport_event({"x": 1300, "z": 1400})
        deadline = monotonic() + 45
        while monotonic() < deadline:
            engine.render_frame(dt=1 / 60)
            if app.forest.counts()["trees"]:
                break
        assert app.forest.counts()["trees"] > 0
        app._layers_event({"nature": 0})
        engine.render_frame(dt=1 / 60)
        assert app.forest.counts()["trees"] == app.forest.counts()["grass"] == 0
    finally:
        app.close()
        engine.close()


def test_player_menu_starts_pauses_and_restarts_the_same_stream(tmp_path, monkeypatch):
    from contravia.stream.free_drive import FreeDriveApp

    mx = native(monkeypatch)
    engine = mx.Engine("stream-menu", width=320, height=180)
    app = FreeDriveApp(engine, packed(tmp_path), at=(1300.0, 1400.0))

    def frame():
        engine.render_frame(supersample=1)

    def press(key):
        engine.input._record_key_down(key, ())
        frame()
        engine.input._record_key_up(key, ())

    def start():
        press("Enter")
        assert app.menu.current == "free"
        press("Enter")
        assert app.curtain is not None
        deadline = monotonic() + 10
        while app.pending is not None and monotonic() < deadline:
            frame()
        assert app.mode == "drive"
        app.drop_curtain()
        frame()

    try:
        frame()
        assert app.menu.current == "main"
        start()
        press("Escape")
        assert app.menu.current == "pause"
        pose = (app.car.x, app.car.z, app.car.yaw)
        press("w")
        assert (app.car.x, app.car.z, app.car.yaw) == pose
        press("Escape")
        assert app.menu.current is None and app.mode == "drive"
        low = app.eye[1]
        pose = (app.car.x, app.car.z, app.car.yaw)
        press("m")
        assert app.menu.current == "map" and app.flight is not None
        def flight_heights():
            heights = []
            for _ in range(160):
                engine.render_frame(dt=1 / 30)
                heights.append(app.eye[1])
                if app.flight is None:
                    return heights
            pytest.fail("camera flight did not finish")
        up = flight_heights()
        press("ArrowRight")
        assert app.map.x != pose[0]
        press("Escape")
        down = flight_heights()
        assert sum(low + 2 < h < up[-1] - 2 for h in up) > 5
        assert sum(low + 2 < h < up[-1] - 2 for h in down) > 5
        assert down[-1] == pytest.approx(low, abs=1)
        assert (app.car.x, app.car.z, app.car.yaw) == pose
        press("Escape")
        press("ArrowUp")
        press("Enter")
        assert app.menu.current == "main"
        start()
        assert app._session == 2 and app.destination is None
    finally:
        app.close()
        engine.close()


def test_map_teleports_to_the_crosshair_without_a_street_graph(tmp_path, monkeypatch):
    from contravia.stream.free_drive import FreeDriveApp

    mx = native(monkeypatch)
    engine = mx.Engine("map-teleport", width=320, height=180)
    app = FreeDriveApp(engine, packed(tmp_path), at=(1300.0, 1400.0))

    def press(key):
        engine.input._record_key_down(key, ())
        engine.render_frame(dt=1 / 60)
        engine.input._record_key_up(key, ())
        engine.render_frame(dt=1 / 60)

    def choose_point():
        press("ArrowRight")
        return app.map.x, app.map.z

    def teleport(destination):
        old = app.car.x, app.car.z
        high = app.eye[1]
        press("t")
        for _ in range(120):
            if app.flight is not None:
                break
            engine.render_frame(dt=1 / 60)
        assert app.flight is not None and app.curtain is None
        heights = []
        for _ in range(360):
            assert (app.car.x, app.car.z) == old
            engine.render_frame(dt=1 / 60)
            heights.append(app.eye[1])
            if app.flight is None:
                break
        assert app.flight is None
        assert sum(heights[-1] + 2 < h < high - 2 for h in heights) > 5
        assert (app.car.x, app.car.z) == pytest.approx(destination)

    try:
        engine.render_frame(dt=1 / 60)
        press("ArrowDown")
        press("Enter")
        assert app.menu.current == "map"
        first = choose_point()
        teleport(first)
        assert app.in_drive and app.map is None and app.menu.current is None
        vehicle = app.model
        app.km = 12.5
        press("m")
        while app.flight is not None:
            engine.render_frame(dt=1 / 30)
        second = choose_point()
        assert second != first
        press("Enter")
        assert app.menu.current == "map"
        teleport(second)
        assert app.mode == "drive" and app.menu.current is None
        assert (app.car.x, app.car.z) == pytest.approx(second)
        assert app.model is vehicle and app.km == pytest.approx(12.5)
        assert app.car.speed == pytest.approx(0)
    finally:
        app.close()
        engine.close()


def test_free_drive_can_select_first_vehicle_before_contact_placement(tmp_path, monkeypatch):
    from contravia.stream.free_drive import FreeDriveApp

    mx = native(monkeypatch)
    engine = mx.Engine("first free-drive vehicle", width=320, height=180)
    app = FreeDriveApp(engine, packed(tmp_path), at=(1300.0, 1400.0))
    try:
        # Resident contact can defer the initial model until its snapshot is ready.
        for handles in app.handles.values():
            for handle in handles:
                handle.destroy()
        app.handles = None
        app.set_vehicle(app.model)
        assert app.handles
        engine.render_frame(dt=1 / 60)
    finally:
        app.close()
        engine.close()
