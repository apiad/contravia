"""`contravia stream bench`: time the three scenes of the streaming engine and keep the numbers.

The scenes are `bench/stream.json`: `map` flies the camera from 300 km down to 5 km, `ground` looks at
the Malecón from two metres, and `route` drives three hundred metres along the coast. Each renders
offscreen, so a frame costs what it costs rather than what the screen allows, and the run appends one
line to `bench/history.jsonl` with the p50, the p95, the longest frame and the worst wait for the
streamer to settle. Slice 0 has only the terrain layer; later slices add theirs to the same scenes.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from contravia import mapview
from contravia.geo import to_local
from contravia.stream.entry import StreamApp

SCENES = Path("bench/stream.json")
HISTORY = Path("bench/history.jsonl")
FPS = 60  # frames a scene's seconds are timed at


def _machine(engine) -> dict:
    """Who ran it and on what, as every other bench line records."""
    info = dict(getattr(getattr(engine, "_adapter", None), "info", None) or {})
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True,
                            text=True).stdout.strip()
    return {"commit": commit, "host": platform.node(), "gpu": info.get("device"),
            "size": [engine.w, engine.h]}


def _summary(times: list[float]) -> dict:
    """The percentiles a slice's pull request reports."""
    a = np.asarray(times, float)
    return {"p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "max_ms": round(float(a.max()), 2)}


def _place(app, at: tuple[float, float]) -> tuple[float, float]:
    """Put the car on the ground at a LAT,LON and return its world (x, z)."""
    x, z = (float(v) for v in to_local(np.array([at[0]]), np.array([at[1]]))[0])
    app._place_car(x, z, app.car.yaw)
    return x, z


def _route(x: float, z: float, heading: float, metres: float) -> np.ndarray:
    """A straight path of that many metres from (x, z) at a heading, in 10 m points."""
    return np.array([[x + math.cos(heading) * s, z + math.sin(heading) * s]
                     for s in np.arange(0.0, metres + 10.0, 10.0)])


def _scene(engine, app, scene: dict) -> tuple[list[float], float]:
    """Render one scene and return its frame times and the wait before it settled."""
    at = scene.get("at", [23.135, -82.360])
    x, z = _place(app, at)
    frames = round(float(scene.get("seconds", 10)) * FPS)
    app.camera_override = None
    app.autopilot = None
    screen = scene.get("screen", "drive")
    if screen == "map":
        app.mode = "map"
        app.map = mapview.MapCam(x, z, float(scene.get("from_m", 300_000.0)), 0.0)
    elif screen == "ground":
        app.mode = "drive"
        ground = float(app.surface.height(x, z))
        dx, dz = (float(v) for v in scene.get("look", [1, 0]))
        length = math.hypot(dx, dz) or 1.0
        height = float(scene.get("height", 2.0))
        app.camera_override = ((x, ground + height, z),
                               (x + dx / length * 100.0, ground + height, z + dz / length * 100.0), 15_000.0)
    else:
        app.mode = "drive"
        app.autopilot = (_route(x, z, math.radians(float(scene.get("heading", 0.0))),
                                float(scene.get("metres", 300.0))), 0)
    started = time.perf_counter()
    while app.waiting() and time.perf_counter() - started < 30.0:
        engine.render_frame(supersample=1)
    wait = round(time.perf_counter() - started, 2)
    times = []
    for frame in range(frames):
        if screen == "map":
            t = frame / max(frames - 1, 1)
            height = math.exp(math.log(float(scene.get("from_m", 300_000.0))) * (1 - t)
                              + math.log(float(scene.get("to_m", 5_000.0))) * t)
            app.map = mapview.MapCam(x, z, height, 0.0)
        t0 = time.perf_counter()
        engine.render_frame(supersample=1)
        times.append((time.perf_counter() - t0) * 1000.0)
    app.autopilot = None
    app.camera_override = None
    return times, wait


def main(data: str = "data/stream", scenes: str | Path = SCENES, out: str | Path = HISTORY,
         size: tuple[int, int] = (1920, 1080), layers: str = "all", scene: str | None = None) -> dict:
    """Render the scenes, print their numbers and append the run to the history."""
    import manifoldx as mx

    spec = json.loads(Path(scenes).read_text())
    if scene is not None:
        spec = {scene: spec[scene]}
    engine = mx.Engine("contravia", width=size[0], height=size[1])
    engine.background_color = (0.42, 0.62, 0.82)
    app = StreamApp(engine, data, layers=layers)
    result = {"scene": "stream", "layers": layers, "scenes": {}}
    frames: list[float] = []
    waits: list[float] = []
    for name in ("map", "ground", "route"):
        if name not in spec:
            continue
        times, wait = _scene(engine, app, spec[name])
        result["scenes"][name] = {**_summary(times), "frames": len(times), "settle_s": wait,
                                   "streets": engine.state.stream["streets"]}
        frames += times
        waits.append(wait)
        print(f"{name:<7} {result['scenes'][name]}", flush=True)
    info = Path(data) / "island.ctr"
    result.update(_summary(frames))
    result["frames"] = len(frames)
    result["worst_wait_s"] = max(waits, default=0.0)
    result["artefact_mb"] = round(info.stat().st_size / 2**20, 2) if info.exists() else None
    graph_file = info.with_name("streets.ctg")
    result["streets_mb"] = round(graph_file.stat().st_size / 2**20, 2) if graph_file.is_file() else None
    result.update(_machine(engine))
    app.close()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
