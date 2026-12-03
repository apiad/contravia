"""Measure the pinned native desktop renderer with a deterministic streaming replay."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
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



# Start/end points resolved from the prior audit routes on the pinned CTG.
ROADS = {
    "contact": ((-3670.424081549219, 1376.1296674888138),
                (-3734.2298966706517, 1371.1672148721343)),
    "bridge": ((-4965.03406588093, 1762.4950031136038),
               (-5023.645, 1987.3099999999997)),
}

# Approaches and exits from the archived physical routes, resolved on INPUTS.
CROSSINGS = {"quinta-east": 27, "quinta-west": 174202, "almendares": 407248}
ROADS.update({
    "quinta-east": ((-5136.180380150674, 490.62794864768324), (-5385.738724537791, 693.045201804699)),
    "quinta-west": ((-5381.948572904902, 700.1274229784137), (-5133.082677345503, 494.8116137609387)),
    "almendares": ((-4965.03406588093, 1762.4950031136038), (-5023.645, 1987.3099999999997)),
})



class LightTrace:
    """Observe selected Python code objects and retain main-thread aggregates."""

    def __init__(self, targets):
        self.targets = {fn.__code__: name for name, fn in targets}
        self.thread = threading.get_native_id()
        self.frame = 0
        self.rows = [{}]
        self.stack = []
        self.cpu_ticks = []

    def start(self, code, _offset):
        if threading.get_native_id() != self.thread:
            return
        name = self.targets[code]
        if name == "begin":
            self.frame += 1
            self.rows.append({})
            self.cpu_ticks.append(time.thread_time_ns())
        elif name == "close":
            self.frame = 0
        self.stack.append([code, self.frame, time.perf_counter_ns(), time.thread_time_ns(), 0])

    def finish(self, code, _offset, _value):
        if threading.get_native_id() != self.thread or not self.stack:
            return
        # A tracked child that raised has no PY_RETURN. Discard its
        # incomplete span when its nearest tracked caller returns.
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] is code:
                break
        else:
            return
        _, frame, start_wall, start_cpu, child_cpu = self.stack[index]
        del self.stack[index:]
        name = self.targets[code]
        if name in ("condition_wait", "thread_join"):
            parents = {self.targets[parent[0]] for parent in self.stack}
            if name == "condition_wait" and "control_wait" in parents:
                name = "control_condition_wait"
            elif parents & {"contact_consume", "contact_height", "contact_roof"}:
                name = f"contact_{name}"
        wall = time.perf_counter_ns() - start_wall
        cpu = time.thread_time_ns() - start_cpu
        if self.stack:
            self.stack[-1][4] += cpu
        totals = self.rows[frame].setdefault(name, [0, 0, 0, 0])
        totals[0] += 1
        totals[1] += wall
        totals[2] += cpu
        totals[3] += cpu - child_cpu

    @contextmanager
    def enabled(self):
        monitor = sys.monitoring
        tool = next((i for i in (3, 4) if monitor.get_tool(i) is None), None)
        if tool is None:
            raise RuntimeError("no free local monitoring tool ID")
        monitor.use_tool_id(tool, "contravia-r0")
        events = monitor.events
        try:
            monitor.register_callback(tool, events.PY_START, self.start)
            monitor.register_callback(tool, events.PY_RETURN, self.finish)
            # Unwind is a global event. A bounded replay fails on unexpected
            # errors, so successful returns are the only light-mode spans.
            for code in self.targets:
                monitor.set_local_events(tool, code, events.PY_START | events.PY_RETURN)
            yield
        finally:
            monitor.clear_tool_id(tool)
            monitor.free_tool_id(tool)


def physical_route(app, scenario):
    """Use the archived endpoints against the verified graph."""
    import numpy as np
    import shapely
    from contravia.stream.routing import Router

    raw = Router(app.graph).route(*ROADS[scenario])
    if raw is None:
        raise RuntimeError(f"unreachable R0 route: {scenario}")
    line = shapely.LineString(raw)
    route = shapely.get_coordinates(
        shapely.line_interpolate_point(line, np.linspace(0, line.length, round(line.length) + 1))
    )
    x, z = route[0]
    dx, dz = route[1] - route[0]
    app._place_car(x, z, math.atan2(dz, dx))
    return route


def verify_light(desktop, light, args):
    probe = desktop["frame_probe"]
    if [row[0] for row in probe["frames"]] != list(range(1, args.frames + 1)):
        raise RuntimeError("native frame probe sequence mismatch")
    if len(light.rows) != args.frames + 1:
        raise RuntimeError("Python frame probe sequence mismatch")
    scheduler = probe["sites"].index("Scheduler")
    if args.mode in ("light-positive", "light-negative"):
        positive = args.mode == "light-positive"
        expected = 2 if positive else 1
        if any(row[scheduler][0] != expected for _, row in probe["frames"]):
            raise RuntimeError("native scheduler control count mismatch")
        if any(row.get("control_callback", [0])[0] != int(positive) for row in light.rows[1:]):
            raise RuntimeError("Python callback control count mismatch")
        for row in light.rows[1:]:
            waits = row.get("control_condition_wait", [0, 0])
            if waits[0] != int(positive) or (positive and waits[1] <= 0):
                raise RuntimeError("worker wait control count mismatch")
            if row.get("control_wait", [0])[0] != 1:
                raise RuntimeError("worker wait control did not execute")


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

    from manifoldx import Engine, _core_native, streaming
    from contravia import bench as driving, mapview
    from contravia.stream import bench, entry

    inputs = {name: sha256(args.pack / name) for name in INPUTS}
    if inputs != INPUTS:
        raise ValueError(f"pack differs from audit reference: {inputs}")
    native_hash = sha256(_core_native.__file__)
    os.environ["MANIFOLDX_DESKTOP_FRAMES"] = str(args.frames)
    os.environ["MANIFOLDX_PRESENT"] = "immediate"
    light_mode = args.mode.startswith("light")
    os.environ["MANIFOLDX_GPU_TIMINGS"] = str(int(args.mode in ("gpu", "trace", "control", "light-gpu")))
    if light_mode:
        os.environ["MANIFOLDX_FRAME_PROBE"] = "1"
    else:
        os.environ.pop("MANIFOLDX_FRAME_PROBE", None)
    burst_released = threading.Event()
    if args.scenario == "backlog" or args.burst_frame or args.worker_busy_ms:
        pack_cell = streaming._pack_native_cell

        def delayed_cell(*values, **kwargs):
            if args.scenario == "backlog":
                time.sleep(0.35)
            until = time.thread_time_ns() + args.worker_busy_ms * 1_000_000
            while time.thread_time_ns() < until:
                pass
            result = pack_cell(*values, **kwargs)
            if args.burst_frame and not burst_released.wait(10.0):
                raise RuntimeError("replay did not release its builder burst")
            return result

        streaming._pack_native_cell = delayed_cell
    crossing = args.scenario in CROSSINGS
    contact_delay = args.contact_delay_ms / 1000
    if contact_delay and hasattr(entry, "ContactWorker"):
        build_contact = entry.ContactWorker._build

        def delayed_contact(worker, *key):
            time.sleep(contact_delay)
            return build_contact(worker, *key)

        entry.ContactWorker._build = delayed_contact
    setup_start = time.perf_counter_ns()

    engine = Engine("Contravia R0 replay", width=1920, height=1080)
    engine.background_color = (.42, .62, .82)
    engine.set_fixed_timestep(1 / 30)
    is_map = args.scenario == "zoom"
    origin = (23.135, -82.36) if is_map else (23.1439, -82.3640)
    app = entry.StreamApp(engine, args.pack, at=origin, layers="all",
                          screen="map" if is_map else "drive", height=300000 if is_map else None)
    if args.mode in ("control", "light-positive"):
        engine.system(positive_callback)
    route = (physical_route(app, args.scenario) if args.scenario in ROADS
             else bench._route(app.car.x, app.car.z, 0, 300))
    parked_pose = None
    if args.parked:
        import numpy as np
        from manifoldx.modeling.assets.car import place_car

        from contravia.car import CarState, Driven

        if args.scenario == "bridge":
            x, z = map(float, route[0])
            dx, dz = route[1] - route[0]
            yaw = math.atan2(dz, dx)
        else:
            x, z, yaw = app.car.x, app.car.z, app.car.yaw
        y = float(app.surface.height(x, z))
        spec = app.spec if app.driven is None else app.driven.spec
        parked_car = Driven(spec, CarState(x, z, yaw, 0.0, y), app.surface)
        app.car = parked_car.state
        _, eye, target = entry.chase(None, app.car, 0.0, app.terrain)
        app.camera_override = (eye.copy(), target.copy(), entry.FAR_DRIVE)
        app._place_camera(*app.camera_override)
        parked_pose = ([app.car.x, app.car.y, app.car.z], app.car.yaw, eye.tolist(), target.tolist())
        placed = False

        def park(_dt):
            nonlocal placed
            if not placed and getattr(app, "_contact", None) is not None:
                surface = app._resident(x, z, yaw)
                if surface is not None:
                    app._pending_place = None
                    app._finish_place(x, z, yaw, None, surface)
            if not placed and app.handles is not None:
                app.driven = parked_car
                app.car = parked_car.state
                place_car(app.handles, app.model, **parked_car.pose())
                placed = True
            app._focus(x, z, app.car.y)

        app._drive_frame = park
    route_line = None
    structure_span = None
    if crossing:
        import shapely

        from r1_driver import drive

        if args.scenario == "almendares":
            from contravia.car import Controls

            def bridge_driver(state, path, index):
                if app._frame < args.warmup:
                    return Controls(0.0, 1.0, 0.0, True), index
                return drive(state, path, index)

            driving.autopilot = bridge_driver
            app.autopilot = (route, 0)
        else:
            driving.autopilot = drive
        route_line = shapely.LineString(route)
        curve = app.graph.alignment(CROSSINGS[args.scenario])
        structure_span = sorted(route_line.project(shapely.Point(curve.position(s)))
                                for s in (0, curve.length))
        if structure_span[1] - structure_span[0] < curve.length - 2:
            raise RuntimeError("route does not traverse the complete structure")
    pool = None
    if args.mode == "light-positive":
        pool = ThreadPoolExecutor(1)
        pool.submit(lambda: None).result()
    completed = Future()
    completed.set_result(None)

    def await_control():
        # An already-complete future follows the same result path without
        # entering Condition.wait. The positive one runs on the pool.
        future = pool.submit(time.sleep, .002) if pool is not None else completed
        future.result()

    light = None
    if light_mode:
        targets = [
            ("begin", engine._desktop_begin_frame), ("close", engine.close),
            ("input", engine._pump_events), ("prepare", engine._desktop_finish_frame),
            ("tick", app.frame), ("camera", app._place_camera),
            ("game_publish", app._publish), ("app_close", app.close),
            ("condition_wait", threading.Condition.wait), ("thread_join", threading.Thread.join),
            ("future_result", Future.result), ("control_callback", positive_callback),
            ("control_wait", await_control),
        ]
        from contravia.stream.ctr import Store
        from contravia.stream.streets import StreetSurface, _HeightTriangles
        from contravia.stream.structures import Structures

        targets.extend([
            ("contact_road_build", StreetSurface._build_height_tile),
            ("contact_triangle_build", _HeightTriangles.__init__),
            ("contact_roof_candidates", Structures._near_tunnels),
            ("ground_window", Store.window),
        ])
        if hasattr(entry, "ContactWorker"):
            from contravia.stream.contact import ResidentContact

            targets.extend([
                ("contact_tile_build", entry.ContactWorker._build),
                ("contact_snapshot_build", entry.ContactWorker._make_snapshot),
                ("contact_consume", app._resident),
                ("contact_height", ResidentContact.height),
                ("contact_roof", ResidentContact.roof),
            ])
        for cls in (streaming.QuadStreamer, streaming.Streamer):
            for name in ("_collect_publications", "_retire_held_version", "_destroy", "close"):
                if fn := getattr(cls, name, None):
                    targets.append((f"{cls.__name__}.{name}", fn))
        light = LightTrace(targets)
    setup_ns = time.perf_counter_ns() - setup_start
    trace = FrameTrace() if args.mode in ("trace", "control") else None
    samples = []
    first_settled = None
    first_settled_ns = None
    last_frame_ns = None
    parked_drift = []
    first_moving = None
    first_ready = None
    crossing_trace = []
    contact_trace = []

    @engine.on("frame")
    def replay_frame(event):
        nonlocal first_settled, first_settled_ns, first_moving, first_ready, last_frame_ns
        last_frame_ns = time.perf_counter_ns()
        if parked_pose is not None:
            position, yaw, eye, target = parked_pose
            parked_drift.append([
                math.dist(position, (app.car.x, app.car.y, app.car.z)),
                abs(math.remainder(app.car.yaw - yaw, 2 * math.pi)),
                math.dist(eye, np.asarray(engine.camera.position) + app.o),
                math.dist(target, np.asarray(engine.camera.target) + app.o),
            ])
        index = event["frame"]
        if index + 1 == args.burst_frame:
            burst_released.set()
        if args.mode in ("light-positive", "light-negative"):
            await_control()
        drive_start = min(args.warmup, 8) if args.scenario == "backlog" else args.warmup
        if (not args.parked and index == drive_start
                and (crossing or args.scenario in ("urban", "contact", "bridge", "backlog"))):
            app.autopilot = (route, 0)
            if crossing:
                x, z = route[0]
                dx, dz = route[1] - route[0]
                yaw = math.atan2(dz, dx)
                if getattr(app, "_contact", None) is not None:
                    surface = app._resident(x, z, yaw)
                    if surface is None:
                        raise RuntimeError("contact was unavailable at the crossing launch")
                    app._finish_place(x, z, yaw, None, surface)
                else:
                    app._place_car(x, z, yaw, reset=False)
                app.driven.fleet._acc = 0.0
                if args.scenario == "almendares":
                    app.driven.launch(6.0)
                    app.car = app.driven.state
        if args.scenario in ("teleport", "cold-miss") and index == args.warmup:
            engine.emit("teleport", {"lat": 20.02, "lon": -75.83})
        if is_map and index >= args.warmup:
            fraction = (index - args.warmup) / max(1, args.frames - args.warmup - 1)
            height = 300000 * math.exp(math.log(220 / 300000) * (1 - abs(2 * fraction - 1)))
            app.map = mapview.MapCam(app.map.x, app.map.z, height, 0)
        status = getattr(app, "contact_status", "ready")
        worker = getattr(app, "_contact", None)
        if worker is not None:
            snapshot = worker.snapshot
            contact_trace.append([index + 1, time.perf_counter_ns(), status, snapshot.generation,
                                  snapshot.version, snapshot.tile_count, snapshot.error, app.contact_version])
        if first_ready is None and not is_map and status == "ready":
            first_ready = index + 1
        if crossing and app.autopilot is not None and index >= drive_start:
            car = app.car
            point = shapely.Point(car.x, car.z)
            if app.driven is not None and status == "ready":
                fleet = app.driven.fleet
                crossing_trace.append([index + 1, route_line.project(point), route_line.distance(point),
                                       car.x, car.z, car.y, car.speed, app.driven.substeps,
                                       fleet.ground_y[0].tolist(), app.eye.tolist()])
            if crossing_trace and crossing_trace[-1][1] >= route_line.length - 4:
                app.autopilot = None
        if (light or args.sample_streaming) and first_moving is None and not is_map and abs(app.car.speed) > 0.1:
            first_moving = index + 1
        if (light or args.sample_streaming or args.parked) and first_settled is None and not is_map and not app.waiting():
            first_settled = index + 1
            first_settled_ns = last_frame_ns
        if trace is not None or ((light or args.sample_streaming) and index % 30 == 0):
            samples.append({
                "frame": index + 1, "wall_ns": time.perf_counter_ns(), "waiting": app.waiting(),
                "position": [app.car.x, app.car.z, app.car.y],
                "substeps": app.driven.substeps if app.driven is not None else 0,
                "speed": app.car.speed,
                "autopilot_index": app.autopilot[1] if app.autopilot else None,
                "streams": {name: streamer.stats() for name, streamer in (
                    ("terrain", app.streamer), ("street", app.street_streamer),
                    ("staging", getattr(app, "_street_staging", None)),
                ) if streamer is not None},
            })

    started = time.perf_counter_ns()
    try:
        if light:
            with light.enabled():
                engine.run()
        elif trace is None:
            engine.run()
        else:
            trace.run(engine)
    finally:
        if pool is not None:
            pool.shutdown()
    elapsed_ns = time.perf_counter_ns() - started
    desktop = engine.desktop_report
    if desktop["presented"] != args.frames or any(
        tuple(row["physical_px"]) != (1920, 1080) for row in desktop["samples"]
    ):
        raise RuntimeError("replay did not present every frame at 1920×1080")
    if light:
        verify_light(desktop, light, args)
        if getattr(app, "_contact", None) is not None:
            contact_builders = ("contact_road_build", "contact_triangle_build", "contact_roof_candidates",
                                "contact_tile_build", "contact_snapshot_build")
            contact_waits = ("contact_condition_wait", "contact_thread_join")
            if not any(row.get("contact_height", [0])[0] for row in light.rows[1:]):
                raise RuntimeError("replay did not exercise resident wheel height")
            if args.scenario in ("quinta-east", "quinta-west") and not any(
                row.get("contact_roof", [0])[0] for row in light.rows[1:]
            ):
                raise RuntimeError("tunnel replay did not exercise resident roof lookup")
            assert not any(row.get(name, [0])[0] for row in light.rows[1:]
                           for name in (*contact_builders, *contact_waits, "ground_window"))
    if getattr(app, "_contact", None) is not None and args.scenario in ("cold-miss", "backlog"):
        latest_generation = contact_trace[-1][3]
        waiting = [row for row in contact_trace if row[3] == latest_generation and row[2] == "loading contact"]
        if not waiting or not any(row[3] == latest_generation and row[2] == "ready" and row[0] > waiting[0][0]
                                  for row in contact_trace):
            raise RuntimeError("forced contact miss did not gate driving and recover within the capture")
    if crossing:
        if not crossing_trace or crossing_trace[-1][1] < max(structure_span[1], route_line.length - 4):
            raise RuntimeError(f"incomplete crossing: {crossing_trace[-1:]}")
        if max(row[2] for row in crossing_trace) >= 4:
            raise RuntimeError("car left the crossing corridor")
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
        "schema": 2, "game_reference": GAME_REFERENCE, "engine_reference": ENGINE_REFERENCE,
        "checkout": git, "engine_binary_sha256": native_hash, "pack_sha256": inputs,
        "replay_sha256": sha256(Path(__file__)),
        "driver_sha256": sha256(Path(__file__).with_name("r1_driver.py")) if crossing else None,
        "scenario": args.scenario, "mode": args.mode, "warmup_frames": args.warmup,
        "simulation_hz": 30, "python": sys.version, "main_tid": threading.get_native_id(),
        "contact_delay_ms": args.contact_delay_ms, "first_ready": first_ready,
        "contact_trace": contact_trace,
        "contact_fields": ["frame", "wall_ns", "status", "generation",
                           "published_version", "tiles", "error", "used_version"],
        "structure_span": structure_span,
        "route": route.tolist() if crossing else None, "crossing_trace": crossing_trace,
        "crossing_fields": ["frame", "progress_m", "lateral_error_m", "x", "z", "y",
                            "speed_mps", "substeps", "wheel_contact_y", "camera_xyz"],
        "setup_ns": setup_ns, "run_started_ns": started,
        "burst_frame": args.burst_frame, "worker_busy_ms": args.worker_busy_ms,
        "parked": args.parked, "sample_streaming": args.sample_streaming,
        "first_settled": first_settled, "first_moving": first_moving,
        "parked_pose": parked_pose,
        "parked_drift_fields": ["car_position_m", "car_yaw_rad", "camera_eye_m", "camera_target_m"],
        "parked_drift": parked_drift,
        "parked_full_detail": None if parked_pose is None else {
            "seconds": ((first_settled_ns or last_frame_ns) - started) / 1e9,
            "right_censored": first_settled_ns is None,
        },
        "light_python": light.rows if light else [],
        "light_python_fields": ["calls", "wall_ns", "cpu_ns", "cpu_excluding_tracked_children_ns"],
        "light_cpu_ticks_ns": light.cpu_ticks if light else [],
        "elapsed_ns": elapsed_ns, "desktop": desktop, "native_metrics": native_metrics,
        "game_samples": samples, "update_begin_ns": trace.frames if trace else [],
        "threads": trace.buffers if trace else {},
        "span_fields": ["frame", "reason", "module", "qualified_name", "name",
                        "wall_start_ns", "wall_end_ns", "thread_cpu_ns"],
    }
    with gzip.open(args.output, "wt", encoding="utf-8") as file:
        json.dump(record, file, separators=(",", ":"), allow_nan=False)
    measured = len(desktop.get("frame_probe", {}).get("frames", native_metrics))
    print(f"{desktop['presented']} frames, {measured} native update samples, "
          f"{sum(len(thread['spans']) for thread in record['threads'].values())} spans")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("scenario", choices=("urban", "zoom", "teleport", "contact", "bridge", "backlog", "cold-miss", *CROSSINGS))
    parser.add_argument("mode", choices=("baseline", "gpu", "trace", "control", "light", "light-gpu",
                                         "light-positive", "light-negative"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=720)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--contact-delay-ms", type=float, default=0.0)
    parser.add_argument("--burst-frame", type=int, default=0)
    parser.add_argument("--worker-busy-ms", type=int, default=0)
    parser.add_argument("--parked", action="store_true", help="keep the initial camera at the start")
    parser.add_argument("--sample-streaming", action="store_true", help="sample streaming in baseline mode")
    args = parser.parse_args()
    if args.parked and args.scenario not in ("urban", "bridge"):
        parser.error("--parked requires the urban or bridge replay")
    if not 0 <= args.burst_frame < args.frames or args.worker_busy_ms < 0:
        parser.error("invalid worker burst frame or CPU duration")
    if not 0 < args.warmup < args.frames <= 10000:
        parser.error("require 0 < warmup < frames <= 10000")
    replay(args)


if __name__ == "__main__":
    main()
