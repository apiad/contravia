"""Every packed interactive play screen starts the native session; the reference path stays explicit."""

import pytest

import manifoldx as mx

from contravia.stream import entry


class Engine:
    def __init__(self, *args, **kwargs):
        self.w, self.h = 1280, 720

    def run(self):
        Direct.calls.append("engine.run")


class NativeEngine(Engine):
    def run_native(self, *args, **kwargs):
        pytest.fail("the native session double owns the run in this test")


class Native:
    calls = []

    def __init__(self, engine, data, **options):
        self.calls.append((data, options))

    def run(self):
        self.calls.append("run")

    def close(self):
        self.calls.append("close")


class Direct:
    calls = []

    def __init__(self, engine, data, **options):
        self.calls.append((data, options))

    def close(self):
        self.calls.append("close")


def test_every_interactive_screen_opens_the_native_session(monkeypatch):
    monkeypatch.delenv("CONTRAVIA_CORE", raising=False)
    monkeypatch.setattr(mx, "Engine", NativeEngine)
    monkeypatch.setattr(entry, "_native_session", lambda: Native)
    Native.calls = []

    for screen, height, yaw in (("main", None, 0.0), ("drive", None, 0.0), ("map", 300_000.0, 15.0)):
        entry.main("pack", at=(1300.0, 1400.0), layers="terrain,streets", screen=screen,
                   height=height, yaw=yaw)

    assert Native.calls == [
        ("pack", {"at": (1300.0, 1400.0), "layers": "terrain,streets", "screen": "main",
                  "height": None, "yaw": 0.0}),
        "run", "close",
        ("pack", {"at": (1300.0, 1400.0), "layers": "terrain,streets", "screen": "drive",
                  "height": None, "yaw": 0.0}),
        "run", "close",
        ("pack", {"at": (1300.0, 1400.0), "layers": "terrain,streets", "screen": "map",
                  "height": 300_000.0, "yaw": 15.0}),
        "run", "close",
    ]


def test_reference_core_keeps_the_documented_outside_path(monkeypatch):
    monkeypatch.setenv("CONTRAVIA_CORE", "python")
    monkeypatch.setattr(mx, "Engine", Engine)
    monkeypatch.setattr(entry, "StreamApp", Direct)
    Direct.calls = []

    entry.main("pack", at=(1300.0, 1400.0), screen="drive")

    assert Direct.calls == [("pack", {"at": (1300.0, 1400.0), "layers": "all", "screen": "drive",
                                      "height": None, "yaw": 0.0}), "engine.run", "close"]


def test_missing_native_engine_is_an_error_not_a_silent_fallback(monkeypatch):
    monkeypatch.delenv("CONTRAVIA_CORE", raising=False)
    monkeypatch.setattr(mx, "Engine", Engine)
    monkeypatch.setattr(entry, "StreamApp", Direct)
    Direct.calls = []

    with pytest.raises(RuntimeError, match="requires the native manifoldx engine"):
        entry.main("pack", screen="drive")
    assert Direct.calls == []
