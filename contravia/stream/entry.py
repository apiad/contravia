"""Drive and map the packed island with terrain and optional procedural streets."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from contravia import flight, mapview
from contravia.camera import chase
from contravia.car import CarState, Driven
from contravia.geo import to_local
from contravia.input import Driver
from contravia.rules import handling
from contravia.stream.contact import ContactWorker, ResidentContact
from contravia.stream.forest import Forest
from contravia.stream.layers import BUILDINGS, COVER, NATURE, REGISTERED, STREETS, TERRAIN, Layers
from contravia.stream.materials import ground_material, sea_mesh, street_material, upload_ground_tiles
from contravia.stream.navigation import Navigation
from contravia.stream.world import Terrain

CAPITOLIO = (23.13528, -82.35972)  # where a run starts unless --at says otherwise
MAP_H = 1_000_000.0  # metres: `--screen map` opens where the whole island fits
MAP_TOP = 200.0  # metres: the height `M` lifts the camera to, a map over the car; the wheel goes past it
TAU = 1.5  # pixels of screen error a node may show before it splits
FAR_DRIVE = 15_000.0  # metres, as the old game's clear-weather fog
FPS_SMOOTH = 0.1
SEA_OPENING_CELL = 200
CONTACT_RADIUS = 12.0  # chase eye (at most 10.64 m) and the vehicle footprint
RECENTRE = 2_000.0  # metres from the engine's origin before it moves to the camera


class StreamApp:
    """The streaming app: the terrain cut, the car on it, the map, and the layer switch."""

    def __init__(self, engine, data: str | Path, at: tuple[float, float] | None = None, layers: str = "all",
                 screen: str = "drive", height: float | None = None, yaw: float = 0.0, *, surface_factory=None, host_terrain=False, desktop_feedback=None):
        from manifoldx.modeling.assets.car import CarParams, build_car, spawn_car
        from manifoldx.resources import DirectionalLight

        self.engine = engine
        self._host_terrain = (host_terrain or desktop_feedback is not None) and hasattr(engine, "host_terrain_selector")
        # Slice 0 has no atmosphere yet: one sky fill and one sun light the car and the grey ground.
        engine.set_environment("sky")
        engine.set_sun(DirectionalLight(color="#fff3dc", intensity=3.2, direction=(0.4, -0.8, 0.3)))
        self.data = Path(data)
        self.terrain = Terrain(self.data / "island.ctr")
        self.layers = Layers(REGISTERED, layers)
        self.graph = self.terrain.streets
        self.street_surface = None
        self._sea_warmup = None
        self.street_map = None
        self.navigation = None
        if self.graph is not None:
            from contravia.stream.street_map import StreetMap

            if surface_factory is None:
                from contravia.stream.streets import StreetSurface

                self.street_surface = StreetSurface(self.terrain, self.graph)
            else:
                self.street_surface = surface_factory(self.terrain, self.graph)
            structures = getattr(self.street_surface, "structures", None)
            if structures is not None:
                from contravia.stream.streets import NearbyWarmup

                @lru_cache(maxsize=32)
                def sea_opening_at(a, b):
                    size = SEA_OPENING_CELL
                    bounds = ((a - 2) * size, (b - 2) * size, (a + 3) * size, (b + 3) * size)
                    return structures.sea_opening(bounds)

                self._sea_warmup = NearbyWarmup(sea_opening_at, SEA_OPENING_CELL, "sea-opening")
            self.street_map = StreetMap(self.terrain, self.graph,
                                        grade_offset=getattr(self.street_surface, "grade_offset", None))
        self._first_map_cover = self._prepare_first_map_cover()
        if self.graph is not None:
            self.navigation = Navigation(engine, self.terrain, self.graph, self.street_surface,
                                         host_lines=self._host_terrain)
        self.surface = self.terrain if self.street_surface is None else self.street_surface
        self._contact = ContactWorker(self.terrain, self.street_surface, feedback=desktop_feedback) if surface_factory is None else None
        self._contact_generation = 0
        self._pending_place = None
        self._pending_descent = False
        self.contact_status = "ready"
        self.contact_version = None
        self._coverage = None
        self.street_streamer = None
        self.building_streamer = None
        self._street_staging = None
        self.nav_panel = self.nav_text = self.nav_cross = None
        self.scatter_clear = getattr(self.street_surface, "scatter_clear", None)
        self.forest = Forest(engine, self.terrain, scatter_clear=self.scatter_clear)
        self.material = ground_material(engine)
        self.streamer = None
        self._floor_worker = None
        if desktop_feedback is not None and hasattr(self.street_surface, "block_floor"):
            from contravia.stream.block_floor_stream import FloorBuilder

            self._floor_worker = FloorBuilder()
        self.sea = None
        self._native_sea = None
        self._sea_cell = None
        self._sea_has_opening = False
        self._show_streamer()
        if desktop_feedback is None:
            self._show_sea()
        elif self.layers.enabled(TERRAIN):
            from contravia.stream.sea import SeaStream

            self._native_sea = SeaStream(engine, self.material, self.terrain.centre, self._sea_warmup, SEA_OPENING_CELL)
        self._show_streets()
        self._show_buildings()
        # the car: the game's own model and handling, on the terrain as its ground
        self.model = build_car(CarParams())
        x, z = self._position(at)
        heading = 0.0
        if at is None and self.navigation is not None:
            spawn = self.navigation.router.spawn_near((x, z))
            if spawn is not None:
                (x, z), (dx, dz) = spawn
                heading = math.atan2(dz, dx)
        self.spec = handling.spec_for(self.model.params, "moderno")
        self.car = CarState(x, z, heading, 0.0, 0.0)
        self.driven = self.handles = None
        if self._contact is None:
            self.car.y = float(self.surface.height(x, z))
            self.driven = Driven(self.spec, self.car, self.surface)
            self.car = self.driven.state
            self.handles = spawn_car(engine, self.model)
        else:
            self._queue_place(x, z, heading, None)
        self.driver = Driver()
        self.autopilot = None
        self.rig = None
        self.mode = "map" if screen == "map" else "drive"
        cx, cz = self.terrain.centre
        if self.mode == "map" and at is not None:
            cx, cz = self._position(at)  # a map shot opens over the point it is given
        self.map = mapview.MapCam(cx, cz, MAP_H if height is None else float(height), math.radians(yaw)) \
            if self.mode == "map" else None
        self.overlay = []
        self.overlay_on = True
        self._overlay_panel = None
        self.camera_override = None  # (eye, target, far), for a scene that frames the island itself
        self.flight = None  # the camera flying between the chase camera and the map (contravia/flight.py)
        self._last = None
        self.fps = 0.0
        self._frame = 0
        # the camera starts where the car is, so the first frame does not look at the origin
        _, self.eye, self.target = chase(None, self.car, 0.0, self.surface if self.driven else None)
        self._place_camera(self.eye, self.target, FAR_DRIVE)
        if desktop_feedback is None:
            engine.on("startup")(self._started)
            engine.on("teleport")(self._teleport_event)
            engine.on("layers")(self._layers_event)
            engine.system(self.frame)
        else:
            engine.on("startup")(lambda _: self._start_native_scene(desktop_feedback))
        engine.on("shutdown")(self.close)
        self._publish()

    def _prepare_first_map_cover(self):
        return None

    def _start_native_scene(self, feedback):
        from contravia.stream.coverage import CoverageProducer
        from contravia.stream.forest import ForestPublisher

        upload_ground_tiles(self.engine, self.material.baked)
        self.forest = ForestPublisher(self.forest)
        if self._native_sea is not None:
            self._native_sea.start()
        self._coverage = CoverageProducer(self, feedback)
        self.engine.manage_stream_producer(self.forest.close)
        self.engine.manage_stream_producer(self._coverage.close)

    def _position(self, at) -> tuple[float, float]:
        """The car's world (x, z): a --at point, else the Malecón."""
        if at is None:
            return tuple(float(v) for v in to_local(np.array([CAPITOLIO[0]]), np.array([CAPITOLIO[1]]))[0])
        a, b = at
        if abs(a) <= 90.0 and abs(b) <= 180.0:
            return tuple(float(v) for v in to_local(np.array([a]), np.array([b]))[0])
        return float(a), float(b)

    # ------------------------------------------------------------ layers and the streamer

    def _show_streamer(self) -> None:
        """Make the terrain's streamer when its layer is on, or close it when it is off."""
        from contravia.stream.quadtree import TerrainStreamer

        if self.streamer is not None:
            self.streamer.close()
        self.streamer = None
        if not self.layers.enabled(TERRAIN):
            if self._host_terrain:
                self.engine.host_terrain_selector(None)
            return
        self.streamer = TerrainStreamer(
            self.engine, self.terrain.cell, self.terrain.origin, self.terrain.levels,
            self.terrain.exists, self._node, error=self.terrain.error, tau=TAU,
            workers="thread", builders=2, material=self.material, crossfade=0.25, focus_radius=600.0,
            native_cut_keys=self.terrain._native_cut_keys,
            floor_worker=self._floor_worker if self.layers.enabled(STREETS) else None,
            floor_build=self._floor_node,
        )

        if self._host_terrain:
            self.engine.host_terrain_selector(
                self.streamer._cut_selector,
                native_rules=(self.streamer.tau, self.streamer.merge, self.streamer.refine_ms),
            )

    def _show_streets(self) -> None:
        visible = self.street_surface is not None and self.layers.enabled(STREETS)
        if self.street_streamer is not None and not visible:
            self.street_streamer.close()
            self.street_streamer = None
            self._clear_street_staging()
            self.layers.cost[STREETS] = 0.0
        if visible and self.street_streamer is None:
            self.street_streamer = self._new_street_streamer(0)

    def _show_buildings(self):
        visible = self.layers.enabled(BUILDINGS) and (self.data / "buildings.sqlite").exists()
        if self._contact is not None:
            self._contact.buildings(visible)
        if self.building_streamer is not None and not visible:
            self.building_streamer.close()
            self.building_streamer = None
            self.layers.cost[BUILDINGS] = 0.0
        if not visible or self.building_streamer is not None:
            return

        from contravia.stream.building_mesh import BuildingStreamer, node_mesh

        crossfade = 0.25 if hasattr(getattr(self.engine, "_graphics", None), "stream_transition") else None
        self.building_streamer = BuildingStreamer(
            self.engine, self.terrain.cell, self.terrain.origin, self.terrain.levels,
            self.terrain.exists, lambda level, a, b: node_mesh(self.data, self.terrain, level, a, b),
            error=self.terrain.error, tau=TAU, workers="thread", builders=2, cache=64,
            material=street_material(faded=crossfade is not None), crossfade=crossfade,
            focus_radius=600.0, style=0,
        )

    def _new_street_streamer(self, style):
        from contravia.stream.quadtree import StreetStreamer

        crossfade = 0.25 if hasattr(getattr(self.engine, "_graphics", None), "stream_transition") else None
        return StreetStreamer(
            self.engine, self.terrain.cell, self.terrain.origin, self.terrain.levels,
            self.terrain.exists, lambda level, a, b: self._street_node(level, a, b, style=style),
            error=self.terrain.error, tau=TAU, workers="thread", builders=2, cache=64,
            material=street_material(faded=crossfade is not None), crossfade=crossfade,
            focus_radius=600.0, style=style,
        )

    def _street_node(self, level, a, b, *, style=0):
        from contravia.stream.street_map import MIN_LEVEL

        if level < MIN_LEVEL:
            return self.street_surface.mesh(level, a, b)
        coarse = self.street_map.mesh(level, a, b, style=style)
        structures = getattr(self.street_surface, "structures", None)
        if style or structures is None:
            return coarse
        footprint = structures.portal_fallback(level, a, b)
        if footprint is None:
            return coarse
        return self.street_surface.portal_mesh(level, a, b, coarse, footprint)

    def _clear_street_staging(self):
        if self._street_staging is not None:
            self._street_staging.close()
            self._street_staging = None

    def _focus(self, x, z, height, *, map_scale=0):
        if self.layers.enabled(TERRAIN) and self._sea_warmup is not None:
            a, b = math.floor(x / SEA_OPENING_CELL), math.floor(z / SEA_OPENING_CELL)
            if self._sea_cell != (a, b):
                opening = self._sea_warmup.focus(x, z)
                if opening is not None:
                    self._sea_cell = (a, b)
                    if not opening.is_empty or self._sea_has_opening:
                        self._show_sea(opening)
        if self._coverage is None:
            self._focus_coverage(x, z, height, map_scale)
        else:
            self._coverage.focus(x, z, height, map_scale)

    def _focus_coverage(self, x, z, height, map_scale, view=None):
        if self._native_sea is not None and (self._first_map_cover is None or not self._first_map_cover.preparing):
            self._native_sea.focus(x, z)
        if self.street_streamer is not None:
            from contravia.stream.street_map import map_style

            style = map_style(map_scale)
            active = self.street_streamer
            if style != active.style and active.drained and not active.drawn() and self._street_staging is None:
                active.close()
                self.street_streamer = self._new_street_streamer(style)
        if self.streamer is not None:
            self.streamer.focus(x, z, height, streets=self.street_streamer, view=view)
        if self.street_streamer is not None:
            started = perf_counter()
            self.street_streamer.follow(self.streamer, x, z, height, view=view)
            self._update_street_style(style, x, z, height, view)
            self.layers.cost[STREETS] = (perf_counter() - started) * 1000
        if self.building_streamer is not None:
            started = perf_counter()
            self.building_streamer.follow(self.streamer, x, z, height, view=view)
            self.layers.cost[BUILDINGS] = (perf_counter() - started) * 1000

    def _update_street_style(self, style, x, z, height, view=None):
        active = self.street_streamer
        pending = self._street_staging
        if pending is not None and pending.style != style:
            # Drop queued work and let running builds finish before creating another pool.
            pending.stage(set(), x, z, height, view=view)
            if pending.drained:
                self._clear_street_staging()
                pending = None
        if active.style == style or (pending is not None and pending.style != style):
            return
        cut = active.drawn() if self.streamer is None else self.streamer.drawn()
        if pending is None:
            pending = self._street_staging = self._new_street_streamer(style)
        if pending.stage(cut, x, z, height, view=view):
            active.close()
            self.street_streamer = pending
            self._street_staging = None
            pending.follow(self.streamer, x, z, height, view=view)

    def _apply_layers(self, previous):
        terrain_changed = any(self.layers.enabled(k) != previous[k] for k in (TERRAIN, COVER, NATURE, STREETS))
        if terrain_changed:
            self.forest.reset()
        if self.layers.enabled(TERRAIN) != previous[TERRAIN]:
            self._show_sea()
        if self._coverage is None:
            self._apply_coverage_layers(terrain_changed)
        else:
            self._coverage.change(lambda: self._apply_coverage_layers(terrain_changed))
        self._publish()

    def _apply_coverage_layers(self, terrain_changed):
        if terrain_changed:
            self._show_streamer()
        self._show_streets()
        self._show_buildings()

    def _floor_node(self, level, a, b):
        floor = self.street_surface.block_floor(level, a, b)
        if not floor.is_empty:
            color, surface = self.street_surface.floor_style(level, a, b)
            return self._node(level, a, b, floor=floor, floor_color=color, floor_surface=surface)
        return None

    def _node(self, level: int, a: int, b: int, *, floor=None, floor_color=None, floor_surface: int = 0):
        """A node's mesh: the cover's tones and materials only while that layer is on."""
        return self.terrain.mesh(level, a, b, cover=self.layers.enabled(COVER),
                                 nature=self.layers.enabled(NATURE), scatter_clear=self.scatter_clear,
                                 structures=getattr(self.street_surface, "structures", None),
                                 block_floor=floor, floor_color=floor_color, floor_surface=floor_surface)


    def _show_sea(self, opening=None) -> None:
        """Spawn the sea plane while the terrain layer is on, or destroy it with the layer."""
        from manifoldx.components import Material, Mesh, Transform

        if self.sea is not None:
            self.sea.destroy()
            self.sea = None
        if not self.layers.enabled(TERRAIN):
            return
        self._sea_has_opening = opening is not None and not opening.is_empty
        if opening is None:
            self._sea_cell = None
        cx, cz = self.terrain.centre
        if self._sea_has_opening:
            cx, cz = opening.centroid.coords[0]
        self.sea = self.engine.spawn(Mesh(sea_mesh(opening=opening, origin=(cx, cz))), Material(self.material),
                                     Transform(pos=(cx, 0.0, cz)))

    def _layers_event(self, payload) -> None:
        """`manifoldx emit layers terrain=0` or `{"only": "none"}`: switch the systems while playing."""
        if not isinstance(payload, dict):
            return
        previous = self.layers.on.copy()
        if "only" in payload:
            self.layers.only(str(payload["only"]))
        for name, value in payload.items():
            if name in self.layers.on:
                self.layers.on[name] = bool(int(value))
        self._apply_layers(previous)

    def _toggle_layer(self, number: int) -> None:
        name = self.layers.key(number)
        if name is None:
            return
        previous = self.layers.on.copy()
        self.layers.toggle(name)
        self._apply_layers(previous)

    def _streams_settled(self):
        return self._street_staging is None and all(
            streamer is None or streamer.settled for streamer in (self.streamer, self.street_streamer, self.building_streamer))

    def _coverage_settled(self):
        return self._streams_settled() if self._coverage is None else self._coverage.settled

    def _stream_snapshot(self):
        drawn = self.streamer.drawn() if self.streamer is not None else set()
        streets = self.street_streamer.visible_levels() if self.street_streamer is not None else {}
        return drawn, streets

    def _coverage_snapshot(self):
        return self._stream_snapshot() if self._coverage is None else self._coverage.snapshot()

    def waiting(self) -> bool:
        """Whether the camera's nodes or trees are still building."""
        return ((self.mode == "drive" and self.contact_status != "ready")
                or not self._coverage_settled() or bool(self.forest.waiting()))

    # ------------------------------------------------------------ the frame

    def frame(self, query, dt: float) -> None:
        """One frame: read the keys, move the car or the map, and stream the nodes the camera asks for."""
        dt = min(float(dt), 0.05)
        self._frame += 1
        if self.fps:
            self.fps += (1.0 / max(dt, 1e-6) - self.fps) * FPS_SMOOTH
        else:
            self.fps = 1.0 / max(dt, 1e-6)
        self._step_view(dt)
        if self.navigation is not None:
            self._update_navigation()
        if self.camera_override is not None:
            self._place_camera(*self.camera_override)
        if self.layers.enabled(TERRAIN) and self.layers.enabled(NATURE):
            started = perf_counter()
            drawn, _ = self._coverage_snapshot()
            self.forest.update(drawn, self.eye)
            self.layers.cost[NATURE] = getattr(self.forest, "cost", (perf_counter() - started) * 1000)
        else:
            self.forest.update((), self.eye)
            self.layers.cost[NATURE] = 0.0
        if self._frame % 10 == 0:
            self._publish()
            self._update_overlay()

    def _step_view(self, dt: float) -> None:
        """Advance the view and handle direct-drive input."""
        inp = self.engine.input
        if inp.just_pressed("F1"):
            self._toggle_overlay()
        for number in range(1, len(self.layers.names) + 1):
            if inp.just_pressed(str(number)):
                self._toggle_layer(number)
        if inp.just_pressed("m"):
            self._toggle_map()
        if self._pending_descent:
            self._fly_down()
        if self.flight is not None:
            self._flight_frame(dt)
        elif self.mode == "map":
            self._map_frame(dt)
        else:
            self._drive_frame(dt)

    def _drive_frame(self, dt: float) -> None:
        from manifoldx.modeling.assets.car import place_car

        if not self._complete_pending_place():
            return
        velocity = self.driven.velocity
        travel = math.hypot(float(velocity[0]), float(velocity[2])) * dt + 1.0
        surface = self._resident(self.car.x, self.car.z, self.car.yaw, self.car.speed, travel)
        if surface is None:
            self.driven.substeps = 0
            self._focus(self.car.x, self.car.z, self.car.y)
            return
        if self._contact is not None:
            self.driven.set_ground(surface)
        inp = self.engine.input
        if self.autopilot is not None:
            from contravia.bench import autopilot

            path, index = self.autopilot
            controls, index = autopilot(self.car, path, index)
            self.autopilot = (path, index)
        else:
            controls = self.driver.update(inp.is_pressed("ArrowLeft") or inp.is_pressed("a"),
                                          inp.is_pressed("ArrowRight") or inp.is_pressed("d"),
                                          inp.is_pressed("ArrowUp") or inp.is_pressed("w"),
                                          inp.is_pressed("ArrowDown") or inp.is_pressed("s"),
                                          inp.is_pressed("Space"), dt)
        if inp.just_pressed("r"):  # right the car where it stands
            y = float(surface.height(self.car.x, self.car.z, near=self.car.y))
            self.driven.place(self.car.x, self.car.z, self.car.yaw, y)
            self.car = self.driven.state
        self.car = self.driven.step(controls, dt, np.zeros((0, 2, 2), np.float32))
        place_car(self.handles, self.model, **self.driven.pose())
        self.rig, self.eye, self.target = chase(self.rig, self.driven.seen(), dt, surface)
        self._place_camera(self.eye, self.target, FAR_DRIVE)
        self.engine.camera.vertical_scale = 1.0
        self._focus(self.car.x, self.car.z, self.car.y)

    def _map_frame(self, dt: float) -> None:
        inp = self.engine.input
        wheel = inp.wheel_delta[1]
        if wheel:
            factor = math.exp(mapview.WHEEL_LOG * wheel)
            self.map = mapview.zoom_at(self.map, factor, *inp.mouse_pos, self.engine.w, self.engine.h)
        if inp.is_mouse_pressed(0):
            dx, dy = inp.mouse_delta
            if dx or dy:
                self.map = mapview.pan(self.map, -dx, -dy, self.engine.h)
        step = self.map.h * 1.2 * dt
        forward = (-math.sin(self.map.yaw), -math.cos(self.map.yaw))
        right = (math.cos(self.map.yaw), -math.sin(self.map.yaw))
        move = np.zeros(2)
        if inp.is_pressed("w") or inp.is_pressed("ArrowUp"):
            move += forward
        if inp.is_pressed("s") or inp.is_pressed("ArrowDown"):
            move -= forward
        if inp.is_pressed("d") or inp.is_pressed("ArrowRight"):
            move += right
        if inp.is_pressed("a") or inp.is_pressed("ArrowLeft"):
            move -= right
        if inp.is_pressed("q"):
            self.map = mapview.MapCam(self.map.x, self.map.z, self.map.h, self.map.yaw + 0.6 * dt)
        if inp.is_pressed("e"):
            self.map = mapview.MapCam(self.map.x, self.map.z, self.map.h, self.map.yaw - 0.6 * dt)
        if move.any():
            move /= np.linalg.norm(move)
            self.map = mapview.MapCam(self.map.x + move[0] * step, self.map.z + move[1] * step,
                                      self.map.h, self.map.yaw)
        if self._map_actions(inp) or self.flight is not None:
            return
        eye, target = mapview.pose(self.map)
        far, _ = mapview.far_and_fog(self.map)
        self._place_camera(eye, target, max(50_000.0, far))
        self.engine.camera.vertical_scale = mapview.exaggeration(self.map.h)
        self._focus(self.map.x, self.map.z, self.map.h, map_scale=mapview.metres_per_pixel(self.map, self.engine.h))

    def _map_actions(self, inp) -> bool:
        """Handle direct-map routing and landing keys."""
        if self.navigation is not None:
            if inp.just_pressed("p"):
                self.navigation.request((self.car.x, self.car.z), (self.map.x, self.map.z))
            if inp.just_pressed("Backspace"):
                self.navigation.clear()
        if inp.just_pressed("g") or inp.just_pressed("Enter"):
            self._fly_down()
            return True
        return False

    # ------------------------------------------------------------ the camera's flights

    def _toggle_map(self) -> None:
        """`M`: fly from the chase camera up to the map, or from the map down to the ground under it."""
        if self.flight is not None:
            return  # one flight at a time: a key that would reverse it waits until it lands
        if self.mode == "map":
            self._fly_down()
        else:
            self._fly_up()

    def _fly_up(self) -> None:
        """Open the map over the car and fly the camera up to it: it never waits for the ground."""
        self.mode = "map"
        self.map = mapview.MapCam(self.car.x, self.car.z, MAP_TOP, 0.0)
        self.flight = flight.up((self.eye.copy(), self.target.copy()), mapview.pose(self.map))
        self._publish()

    def _fly_down(self, *, start=None) -> None:
        """Leave the map for the ground under its centre: the camera descends and the car goes down on landing."""
        x, z = self.map.x, self.map.z
        yaw = -math.pi / 2 - self.map.yaw
        self._pending_place = None
        surface = self._resident(x, z, yaw)
        if surface is None:
            self._pending_descent = True
            return
        self._pending_descent = False
        car = CarState(x, z, yaw, 0.0, float(surface.height(x, z)))
        _, eye, target = chase(None, car, 0.0, surface)
        self.flight = flight.down(mapview.pose(self.map) if start is None else start, (eye, target), (x, z))
        self._yaw = yaw
        self.mode = "drive"
        self.map = None
        self._publish()

    def _flight_frame(self, dt: float, *, move_car=True) -> None:
        """This frame's pose on the flight; a descent slows while the ground under it is still building."""
        f = self.flight
        end = mapview.pose(self.map) if f.dest is None and self.map is not None else None
        ready = f.dest is None or self._coverage_settled()
        self.flight = flight.step(f, dt, ready=ready)
        eye, target = self.flight.pose(end)
        if self._contact is None:
            surface = self.surface
        else:
            snapshot = self._contact.snapshot
            surface = (ResidentContact(snapshot)
                       if snapshot.covers(eye[0], eye[2], 0.0) else None)
        if surface is not None:
            eye[1] = max(float(eye[1]), float(surface.height(eye[0], eye[2])) + 1.5)
        view = flight.view((eye, target))
        far, _ = mapview.far_and_fog(view)
        self._place_camera(eye, target, max(far, FAR_DRIVE))
        self.engine.camera.vertical_scale = mapview.exaggeration(max(view.h, 1.0))
        self._focus(float(eye[0]), float(eye[2]), float(eye[1]),
                    map_scale=mapview.metres_per_pixel(view, self.engine.h))
        if self.flight.done:
            if self.flight.dest is None:
                self.flight = None
            else:
                dest, self.flight = self.flight.dest, None
                if move_car:
                    resident = self._resident(*dest, self._yaw)
                    if resident is None:
                        self._queue_place(*dest, self._yaw, None)
                    else:
                        self._finish_place(*dest, self._yaw, None, resident)
                self._publish()

    def _drop_car(self) -> None:
        """Put the car under the map's centre, on the decoded ground, facing where the map looks."""
        self._place_car(self.map.x, self.map.z, -math.pi / 2 - self.map.yaw)

    def _place_car(self, x: float, z: float, yaw: float, near=None, *, reset=True) -> None:
        """Stand the car on the decoded ground at (x, z) and let the chase camera start from there."""
        if reset:
            self._reset_location()
        if self._contact is None:
            self._finish_place(x, z, yaw, near, self.surface)
        else:
            self._queue_place(x, z, yaw, near)

    def _complete_pending_place(self):
        if self._pending_place is None:
            return True
        x, z, yaw, near = self._pending_place
        surface = self._resident(x, z, yaw)
        if surface is None:
            self._focus(x, z, 0.0)
            return False
        self._pending_place = None
        self._finish_place(x, z, yaw, near, surface)
        return True

    def _queue_place(self, x, z, yaw, near):
        self._contact_generation += 1
        self._pending_place = (x, z, yaw, near)
        self._resident(x, z, yaw)

    def _resident(self, x, z, yaw, speed=0.0, travel=0.0):
        if self._contact is None:
            return self.surface
        radius = CONTACT_RADIUS + travel
        generation = self._contact_generation
        self._contact.focus(generation, x, z, yaw, speed, radius)
        snapshot = self._contact.snapshot
        if snapshot.generation != generation or not snapshot.covers(x, z, radius):
            self.contact_status = snapshot.error or "loading contact"
            self.contact_version = None
            return None
        self.contact_status = "ready"
        self.contact_version = snapshot.version
        return ResidentContact(snapshot)

    def _new_drive(self, state, surface):
        return Driven(self.spec, state, surface)

    def _finish_place(self, x, z, yaw, near, surface):
        from manifoldx.modeling.assets.car import place_car, spawn_car

        y = float(surface.height(x, z, near=near))
        if self.driven is None:
            self.driven = self._new_drive(CarState(x, z, yaw, 0.0, y), surface)
            if self.handles is None:
                self.handles = spawn_car(self.engine, self.model)
        else:
            if self._contact is not None:
                self.driven.set_ground(surface)
            self.driven.place(x, z, yaw, y)
        self.car = self.driven.state
        place_car(self.handles, self.model, **self.driven.pose())
        self.rig = None
        _, self.eye, self.target = chase(None, self.car, 0.0, surface)
        self.engine.state.teleport = {"to": [x, z], "error": None}

    def _reset_location(self):
        if self._coverage is None:
            self._reset_coverage()
        else:
            self._coverage.change(self._reset_coverage)
        self.forest.reset()
        if self.navigation is not None:
            self.navigation.clear()

    def _reset_coverage(self):
        if self.streamer is not None:
            self.streamer.cancel()
        if self.street_streamer is not None:
            self.street_streamer.clear_visible()
        if self.building_streamer is not None:
            self.building_streamer.clear_visible()
        self._clear_street_staging()

    def _place_camera(self, eye, target, far: float) -> None:
        """Put the camera at a world pose, moving the engine's origin with it so float32 stays precise."""
        eye = np.asarray(eye, float)
        target = np.asarray(target, float)
        self.eye, self.target = eye, target
        ox, oz = self.engine.origin
        if math.hypot(float(eye[0]) - ox, float(eye[2]) - oz) > RECENTRE:
            self.engine.set_origin(float(eye[0]), float(eye[2]))
            ox, oz = self.engine.origin
        self.o = np.array([ox, 0.0, oz])
        camera = self.engine.camera
        camera.set_pose(tuple(eye - self.o), tuple(target - self.o))
        camera.far = float(far)
        camera.fov = 60.0

    # ------------------------------------------------------------ teleport, overlay, state

    def _teleport_event(self, payload) -> None:
        """`manifoldx emit teleport lat=20.02 lon=-75.83 [altitude=300000]`: the car there, or the map above it."""
        if not isinstance(payload, dict):
            return
        if "lat" in payload:
            x, z = (float(v) for v in to_local(np.array([float(payload["lat"])]),
                                               np.array([float(payload["lon"])]))[0])
        else:
            x, z = float(payload["x"]), float(payload["z"])
        self.flight = None
        self._pending_descent = False
        altitude = payload.get("altitude", payload.get("height"))
        if altitude is not None and float(altitude) > 100.0:
            self.mode = "map"
            self._pending_place = None
            if self._contact is not None:
                self._contact_generation += 1
                self._contact.cancel()
            self.map = mapview.MapCam(x, z, float(altitude), 0.0)
            self._reset_location()
        else:
            self.mode = "drive"
            self.map = None
            self._place_car(x, z, self.car.yaw, payload.get("y"))
        self._publish()

    def _update_navigation(self):
        map_cam = self.map if self.mode == "map" and self.flight is None else None
        self.navigation.update(map_cam)
        if self.nav_text is None:
            return
        self.nav_text.text = f"P route to center · Backspace clear · GPS {self.navigation.status}"
        if map_cam is not None and self.nav_panel not in self.engine.gui:
            self.engine.gui.append(self.nav_panel)
            self.engine.gui.append(self.nav_cross)
        elif map_cam is None and self.nav_panel in self.engine.gui:
            self.engine.gui.remove(self.nav_panel)
            self.engine.gui.remove(self.nav_cross)

    def _started(self, _=None) -> None:
        """Build the debug overlay once the engine's GUI is up."""
        from manifoldx.gui import Panel, Text

        upload_ground_tiles(self.engine, self.material.baked)
        self.engine.gui.design_height = 720
        if self.navigation is not None:
            style = {"font_size": 16, "fg": "#f2f2e9"}
            self.nav_text = Text("", style_overrides=style)
            self.nav_panel = Panel([self.nav_text], anchor="bottom-left", offset=(24, 24),
                                   style_overrides={"padding": "8 12", "bg": "#05080dc0"})
            self.nav_cross = Panel([Text("+", style_overrides=style)], anchor="center",
                                   style_overrides={"padding": 0, "bg": "#00000000"})
        self.overlay = [Text("", style_overrides={"font_size": 14, "fg": "#f2f2e9"})
                        for _ in range(7 + len(self.layers.names))]
        panel = Panel(self.overlay, anchor="top-left", offset=(24, 24),
                      style_overrides={"direction": "v", "padding": "8 12", "gap": 2,
                                       "bg": "#05080d9e"})
        self._overlay_panel = panel
        self.engine.gui.append(panel)
        self._update_overlay()

    def _toggle_overlay(self) -> None:
        if self._overlay_panel is None:
            return
        self.overlay_on = not self.overlay_on
        (self.engine.gui.append if self.overlay_on else self.engine.gui.remove)(self._overlay_panel)

    def _update_overlay(self) -> None:
        """Refresh the panel's lines: the mode, the frame, the nodes and each layer's state and cost."""
        if not self.overlay_on or not self.overlay:
            return
        drawn, streets = self._coverage_snapshot()
        where = self.map if self.mode == "map" else self.car
        nature = self.forest.counts()
        height = self.map.h if self.mode == "map" else self.car.y
        lines = [f"stream · {self.mode} · {self.fps:4.0f} fps · {len(drawn)} nodes",
                 f"x {where.x:9.0f}  z {where.z:9.0f}  h {height:8.0f} m",
                 f"M map · G ground · F1 this panel · 1-{len(self.layers.names)} layers",
                 f"{nature['trees']} árboles · {nature['mangroves']} mangles · {nature['grass']} matas",
                 f"LOD {' / '.join(map(str, nature['lod']))} · {nature['leaves']} grupos de hojas · {nature['waiting']} pendientes",
                 f"{sum(streets.values())} street nodes",
                 self.contact_status if self.contact_status != "ready" else "layers"]
        for number, row in enumerate(self.layers.state(), 1):
            lines.append(f"  {number} {row['name']:<10} {'on ' if row['on'] else 'off'} {row['ms']:6.2f} ms")
        for text, line in zip(self.overlay, lines, strict=False):
            text.text = line

    def _publish(self) -> None:
        """What an agent or a bench asks the running app: where it is, what it draws, which layers are on."""
        drawn, street_levels = self._coverage_snapshot()
        by_level: dict[int, int] = {}
        for level, _a, _b in drawn:
            by_level[level] = by_level.get(level, 0) + 1
        self.engine.state.stream = {
            "mode": self.mode, "x": round(self.car.x, 2), "z": round(self.car.z, 2),
            "y": round(self.car.y, 2), "speed": round(self.car.speed, 2), "fps": round(self.fps, 1),
            "nodes": len(drawn), "by_level": {str(k): v for k, v in sorted(by_level.items())},
            "streets": {"available": self.graph is not None, "nodes": sum(street_levels.values()),
                        "by_level": {str(k): v for k, v in sorted(street_levels.items())}},
            "contact": self.contact_status, "contact_version": self.contact_version,
            "gps": None if self.navigation is None else self.navigation.state(),
            "layers": self.layers.state(), "nature": self.forest.counts(), "waiting": self.waiting(),
            "flight": None if self.flight is None else {
                "dest": None if self.flight.dest is None else [round(v, 2) for v in self.flight.dest],
                "done": round(self.flight.s, 3)},
            "map": None if self.map is None else {"x": round(self.map.x, 2), "z": round(self.map.z, 2),
                                                  "h": round(self.map.h, 2)},
        }

    def close(self, _=None) -> None:
        """Stop the streamer's workers and unmap the file, once."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self._coverage is not None:
            self._coverage.close()
        if self._native_sea is not None:
            self._native_sea.close()
        if self.sea is not None:
            self.sea.destroy()
            self.sea = None
        if self.streamer is not None:
            self.streamer.close()
            self.streamer = None
        if self.street_streamer is not None:
            self.street_streamer.close()
            self.street_streamer = None
        if self.building_streamer is not None:
            self.building_streamer.close()
            self.building_streamer = None
        self._clear_street_staging()
        if self.navigation is not None:
            self.navigation.close()
        if self.nav_panel is not None and self.nav_panel in self.engine.gui:
            self.engine.gui.remove(self.nav_panel)
            self.engine.gui.remove(self.nav_cross)
        self.forest.close()
        if self._sea_warmup is not None:
            self._sea_warmup.close()
        if self._contact is not None:
            self._contact.close()
        if self._floor_worker is not None:
            self._floor_worker.close()
        if self._first_map_cover is not None:
            self._first_map_cover.close()
        self.terrain.close()


def _native_session():
    """The native interactive session, imported only when the packed play actually opens one."""
    from contravia.stream.native_session import NativeFreeDrive

    return NativeFreeDrive


def _reference_core() -> bool:
    """Whether `CONTRAVIA_CORE=python` asked for the documented reference engine."""
    return os.environ.get("CONTRAVIA_CORE", "rust").strip().lower() == "python"


def main(data: str = "data/stream", at: tuple[float, float] | None = None, layers: str = "all",
         shot: str | None = None, frames: int = 120, screen: str = "drive", height: float | None = None,
         yaw: float = 0.0, size: tuple[int, int] = (1280, 720)) -> None:
    """Open the streaming island, or with `shot` render it offscreen and save the PNG."""
    import manifoldx as mx

    engine = mx.Engine("contravia", width=size[0], height=size[1])
    engine.background_color = (0.42, 0.62, 0.82)
    if shot is None and screen in ("main", "drive", "map") and not _reference_core():
        if not hasattr(engine, "run_native"):
            raise RuntimeError("packed interactive play requires the native manifoldx engine; "
                               "set CONTRAVIA_CORE=python for the reference path")
        app = _native_session()(engine, data, at=at, layers=layers, screen=screen,
                                height=height, yaw=yaw)
        try:
            app.run()
        finally:
            app.close()
        return
    if screen == "main":
        from contravia.stream.free_drive import FreeDriveApp

        app = FreeDriveApp(engine, data, at=at, layers=layers)
    else:
        app = StreamApp(engine, data, at=at, layers=layers, screen=screen, height=height, yaw=yaw)
    try:
        if shot:
            import time

            from PIL import Image

            started = time.monotonic()
            n = 0
            while n < frames or (screen != "main" and app.waiting() and time.monotonic() - started < 120):
                image = engine.render_frame(supersample=1)
                n += 1
            for _ in range(20):  # a moment for the crossfade and the uploads to land
                image = engine.render_frame(supersample=1)
            Image.fromarray(image).save(shot)
            print(f"{shot}: {n} frames, mode {app.mode}, {len(app.streamer.drawn()) if app.streamer else 0} nodes")
        else:
            engine.run()
    finally:
        app.close()
