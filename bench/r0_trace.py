"""Measure the pinned native desktop renderer with a deterministic streaming replay."""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

GAME_REFERENCE = "2d37b2f580ac3a4896b138c15e7f50a6f8405bb6"
ENGINE_REFERENCE = "c4e9eb1573c3d76206bbb5b796968af244ade1f1"
INPUTS = {
    "coast.src": "d18c2e8b905d1bc891214aa28bba02128047e13fe1d76f9bf0aada30b2feb2e8",
    "island.ctr": "dce6a3fc8ce52493175927dc225b4d76ff1570cc30a72c007440d20db2d0778b",
    "shore.src": "ce7d7488fc25f0383442301a6561e3e0963b95302b2040841dee02e5b7d53f94",
    "streets.ctg": "c9e148b8a400834f5e6a495cdc2ceaab1b0dc0a7b6eca9b070510b14dd998e92",
    "water.src": "9e7b85e0edfff7e7c94d1c333f774610d73e9cc70ba52551e366ea771575f2fd",
}

MARKERS = {
    "manifoldx._desktop": {
        "startup": "startup", "_desktop_begin_frame": "begin", "_desktop_key": "keyboard",
        "invoke_owned": "scheduler", "invoke": "scheduler", "_window_events": "input",
        "_pump_events": "input", "_desktop_finish_frame": "render_prepare", "_sync_scene": "scene_sync",
    },
    "contravia.stream.entry": {
        "frame": "game_tick", "_place_camera": "camera", "_publish": "game_publish",
        "_teleport_event": "teleport",
    },
    "manifoldx.events": {"_invoke_sync": "event_handler"},
    "manifoldx.streaming": {
        "_pack_native_cell": "build", "_upload_native": "upload", "_collect_publications": "publication",
        "_retire_held_version": "retire", "_destroy": "destroy", "_unload": "unload",
    },
    "concurrent.futures._base": {"result": "future_result"},
    "threading": {"wait": "condition_wait", "join": "thread_join"},
    "__main__": {"positive_callback": "positive_control"},
}
NATIVE_CALLS = {
    "stream_begin", "stream_write", "stream_publish", "stream_result", "stream_retire",
    "stream_poll", "stream_stage_payload", "stream_textures", "stream_cancel",
    "apply_stream_batch",
}


class FrameTrace:
    """Collect timestamped spans on the thread that ran them."""

    def __init__(self):
        self.main = threading.get_native_id()
        self.frame = 0
        self.local = threading.local()
        self.buffers = {}
        self.frames = []
        self.native_metrics = []

    def profile(self, frame, event, arg):
        if event not in ("call", "return", "c_call", "c_return", "c_exception"):
            return
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
        if event.startswith("c_"):
            reason = getattr(arg, "__name__", "")
            if reason == "acquire" and type(getattr(arg, "__self__", None)).__module__ == "_thread":
                if threading.get_native_id() != self.main:
                    return
                name = reason
                reason = "lock_acquire"
            elif reason in NATIVE_CALLS:
                name = reason
                reason = "native_stream_call"
            else:
                return
        else:
            reason = MARKERS.get(module, {}).get(name)
            parent = frame.f_back
            if reason in ("condition_wait", "thread_join", "future_result"):
                if threading.get_native_id() != self.main:
                    return
            elif name in ("__del__", "_weakref_cb", "finalize"):
                reason = "finalizer"
            elif reason is None and (parent is None or (
                parent.f_globals.get("__name__") == "manifoldx._desktop"
                and parent.f_code.co_name == "run"
            )):
                reason = "python_root"
            if reason is None:
                return
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
            self.local.rows = []
            self.buffers[threading.get_native_id()] = {
                "name": threading.current_thread().name, "spans": self.local.rows,
            }
        if event in ("call", "c_call"):
            start = time.perf_counter_ns()
            if reason == "begin":
                self.frame = len(self.frames) + 1
                self.frames.append(start)
            elif module == "manifoldx._desktop" and name == "close":
                self.frame = 0
            stack.append((id(frame), name, reason, self.frame, start, time.thread_time_ns()))
        elif stack and stack[-1][:2] == (id(frame), name):
            _, _, reason, sequence, start, cpu = stack.pop()
            self.local.rows.append([
                sequence, reason, module, frame.f_code.co_qualname, name,
                start, time.perf_counter_ns(), time.thread_time_ns() - cpu,
            ])

    def run(self, engine):
        loop = engine._world._loop
        trace = self

        class MeasuredLoop:
            def __getattr__(self, name):
                return getattr(loop, name)

            def run_desktop(self, *args, **kwargs):
                begin, finish = args[-1]

                def read_previous(*frame_args):
                    trace.native_metrics.append(loop.last_metrics())
                    return begin(*frame_args)

                kwargs["debug"] = True
                try:
                    return loop.run_desktop(*args[:-1], (read_previous, finish), **kwargs)
                finally:
                    trace.native_metrics.append(loop.last_metrics())

        if sys.getprofile() or threading.getprofile():
            raise RuntimeError("R0 tracing requires the Python profiler slot")
        engine._world._loop = MeasuredLoop()
        threading.setprofile_all_threads(self.profile)
        try:
            engine.run()
        finally:
            threading.setprofile_all_threads(None)
            engine._world._loop = loop


def sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def positive_callback(query, dt):
    """Deliberate additional native scheduler entry with a known lower wall bound."""
    time.sleep(0.001)


def replay(args):
    from contravia.stream.cli import select_core

    if select_core() != "rust":
        raise RuntimeError("R0 requires the native core")

    from manifoldx import Engine, _core_native
    from contravia import mapview
    from contravia.stream import bench, entry

    inputs = {name: sha256(args.pack / name) for name in INPUTS}
    if inputs != INPUTS:
        raise ValueError(f"pack differs from audit reference: {inputs}")
    native_hash = sha256(_core_native.__file__)
    os.environ["MANIFOLDX_DESKTOP_FRAMES"] = str(args.frames)
    os.environ["MANIFOLDX_PRESENT"] = "immediate"
    os.environ["MANIFOLDX_GPU_TIMINGS"] = "0" if args.mode == "baseline" else "1"

    engine = Engine("Contravia R0 replay", width=1920, height=1080)
    engine.background_color = (.42, .62, .82)
    engine.set_fixed_timestep(1 / 30)
    is_map = args.scenario == "zoom"
    origin = (23.135, -82.36) if is_map else (23.1439, -82.3640)
    app = entry.StreamApp(engine, args.pack, at=origin, layers="all",
                          screen="map" if is_map else "drive", height=300000 if is_map else None)
    if args.mode == "control":
        engine.system(positive_callback)
    route = bench._route(app.car.x, app.car.z, 0, 300)
    trace = FrameTrace() if args.mode in ("trace", "control") else None
    samples = []

    @engine.on("frame")
    def replay_frame(event):
        index = event["frame"]
        if args.scenario == "urban" and index == args.warmup:
            app.autopilot = (route, 0)
        if args.scenario == "teleport" and index == args.warmup:
            engine.emit("teleport", {"lat": 20.02, "lon": -75.83})
        if is_map and index >= args.warmup:
            fraction = (index - args.warmup) / max(1, args.frames - args.warmup - 1)
            height = 300000 * math.exp(math.log(220 / 300000) * (1 - abs(2 * fraction - 1)))
            app.map = mapview.MapCam(app.map.x, app.map.z, height, 0)
        if trace is not None:
            samples.append({
                "frame": index + 1, "wall_ns": time.perf_counter_ns(), "waiting": app.waiting(),
                "position": [app.car.x, app.car.z, app.car.y],
                "streams": {name: streamer.stats() for name, streamer in (
                    ("terrain", app.streamer), ("street", app.street_streamer),
                    ("staging", app._street_staging),
                ) if streamer is not None},
            })

    started = time.perf_counter_ns()
    if trace is None:
        engine.run()
    else:
        trace.run(engine)
    elapsed_ns = time.perf_counter_ns() - started
    desktop = engine.desktop_report
    if desktop["presented"] != args.frames or any(
        tuple(row["physical_px"]) != (1920, 1080) for row in desktop["samples"]
    ):
        raise RuntimeError("replay did not present every frame at 1920×1080")
    native_metrics = []
    if trace is not None:
        if len(trace.frames) != args.frames or len(trace.native_metrics) != args.frames + 1:
            raise RuntimeError("native update/present alignment mismatch")
        native_metrics = trace.native_metrics[1:]
        for index, (metrics, present) in enumerate(zip(native_metrics, desktop["samples"], strict=True), 1):
            if (metrics is None or present["sequence"] != index
                    or metrics["interval_ns"] != (present["wall_interval_ns"] or 0)
                    or metrics["submit_ns"] != present["submit_ns"]
                    or metrics["present_ns"] != present["present_ns"]):
                raise RuntimeError(f"native update/present metrics mismatch at frame {index}")
        controls = [span for thread in trace.buffers.values() for span in thread["spans"]
                    if span[1] == "positive_control"]
        expected = list(range(1, args.frames + 1)) if args.mode == "control" else []
        if sorted(span[0] for span in controls) != expected or any(
            span[6] - span[5] < 1_000_000 for span in controls
        ):
            raise RuntimeError("positive-control count or latency mismatch")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                  cwd=Path(__file__).resolve().parents[1], text=True).strip()
    record = {
        "schema": 1, "game_reference": GAME_REFERENCE, "engine_reference": ENGINE_REFERENCE,
        "checkout": git, "engine_binary_sha256": native_hash, "pack_sha256": inputs,
        "scenario": args.scenario, "mode": args.mode, "warmup_frames": args.warmup,
        "simulation_hz": 30, "python": sys.version, "main_tid": threading.get_native_id(),
        "elapsed_ns": elapsed_ns, "desktop": desktop, "native_metrics": native_metrics,
        "game_samples": samples, "update_begin_ns": trace.frames if trace else [],
        "threads": trace.buffers if trace else {},
        "span_fields": ["frame", "reason", "module", "qualified_name", "name",
                        "wall_start_ns", "wall_end_ns", "thread_cpu_ns"],
    }
    with gzip.open(args.output, "wt", encoding="utf-8") as file:
        json.dump(record, file, separators=(",", ":"), allow_nan=False)
    print(f"{desktop['presented']} frames, {len(native_metrics)} native update samples, "
          f"{sum(len(thread['spans']) for thread in record['threads'].values())} spans")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("scenario", choices=("urban", "zoom", "teleport"))
    parser.add_argument("mode", choices=("baseline", "gpu", "trace", "control"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--warmup", type=int, default=120)
    args = parser.parse_args()
    if not 0 < args.warmup < args.frames <= 600:
        parser.error("require 0 < warmup < frames <= 600")
    replay(args)


if __name__ == "__main__":
    main()
