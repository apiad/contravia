"""Run the packed game screens and asynchronous preparation around the native desktop policy."""

from concurrent.futures import ThreadPoolExecutor
from math import atan2, pi, radians
from threading import Event, Thread
from time import perf_counter

from manifoldx import _core_native

from contravia import _contravia_frame, collect, curtain, mapview, ui
from contravia.car import CarState
from contravia.clock import parse_at
from contravia.menu import _hints
from contravia.stream import photography
from contravia.stream.building_mesh import capitolio_bounds
from contravia.stream.contact import ResidentContact
from contravia.stream.driving_hud import DRIVING_PAGE, DrivingHud
from contravia.stream.entry import CONTACT_RADIUS, MAP_H, MAP_TOP, RECENTRE
from contravia.stream.free_drive import PAUSE_PAGE, FreeDriveApp
from contravia.stream.layers import BUILDINGS, COVER, STREETS, TERRAIN
from contravia.stream.menu_paint import MAP_PAGE
from contravia.stream.native_drive import NativeDrive
from contravia.stream.native_menu import NativeMenuInput, NativeMenuPresenter

LOADING_PAGE = 5
MAP_VIEW = 3
PAUSE_VIEW = 2
PREPARE_TELEPORT = 6
MAP_PLACE = 7
MAP_FILTER = 8
AIM_PHOTO = 9
CANCEL_PHOTO = 10
PHOTO_PREVIEW_PAGE = 6
PHOTO_CAPTURE_PAGE = 7
PHOTO_REFRAME_PAGE = 8


class NativeFreeDrive(FreeDriveApp):
    """The existing free-drive screens and world producers with a desktop-owned frame policy."""

    def __init__(self, engine, data, at=None, layers="all", *, screen="main", height=None, yaw=0.0):
        if screen not in ("main", "drive", "map"):
            raise ValueError(f"screen must be main, drive or map, got {screen!r}")
        self._requested_at = at
        self._direct_screen = None if screen == "main" else screen
        self._direct_height = height
        self._direct_yaw = radians(yaw)
        self._direct_started = False
        feedback = _core_native._DesktopFeedback()
        super().__init__(engine, data, at=at, layers=layers, desktop_feedback=feedback)
        capitolio = self.places.by_id(collect.MODELLED["Capitolio"])
        bounds = capitolio_bounds(self.data, self.terrain, capitolio.x, capitolio.z)
        if bounds is not None:
            self.places = self.places.with_meshes({"Capitolio": bounds})
            self.hud.set_places(self.places, lambda pid: self.album.has(pid))
        self._feedback = feedback
        self._vehicle_feed = _core_native._DesktopVehicleFeed()
        self._menu_input = NativeMenuInput(_contravia_frame.MenuFeed(), feedback, self.menu.press, self._start_at)
        if self.navigation is not None:
            self.navigation.map_feed = self._menu_input.feed
        self._presenter = NativeMenuPresenter(self.menu, self._hud_feed, self._menu_input, map_page=MAP_PAGE)
        self._size = engine.w, engine.h
        engine.gui.design_height = ui.DESIGN_H
        self._loading = curtain.Panel(engine)
        self._pending_start = None
        self._candidate = None
        self._active = None
        self._next_candidate = None
        self._sequence = 0
        self._checked_placement = 0
        self._view_tick = None
        self._motion_tick = None
        self._stop = Event()
        self._producer = None
        self._failure = None
        self._photo_place = None
        self._selected_place_id = None
        self._photo_job = None
        self._photo_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-photo")
        if self._direct_screen is not None:
            self.menu._first = None
            self.menu.show(None)

    def _prepare_first_map_cover(self):
        from contravia.stream.first_cover import FirstMapCover
        from contravia.stream.street_map import map_style

        if not self.layers.enabled(TERRAIN):
            return None
        at = self._requested_at
        normal_play = self._direct_screen is None
        has_coast = self.terrain._atlas_source is not None
        size = self.engine.w, self.engine.h
        if normal_play:
            # Cover the city around the first driving position while its local cut expands on M.
            if not has_coast:
                return None
            camera = mapview.MapCam(*self._position(at), 7000.0, 0.0)
        elif self._direct_screen == "map":
            centre = self._position(at) if at is not None else self.terrain.centre
            height = MAP_H if self._direct_height is None else float(self._direct_height)
            camera = mapview.MapCam(*centre, height, self._direct_yaw)
        elif at is not None:
            camera = mapview.MapCam(*self._position(at), MAP_TOP, 0.0)
        else:
            return None
        if normal_play or (has_coast and self._direct_screen == "map"
                           and map_style(mapview.metres_per_pixel(camera, size[1])) == 0):
            # At physical street widths, publish ground while the detailed cut and road ribbons build.
            coarse = mapview.MapCam(camera.x, camera.z, 7000.0, camera.yaw)
            return FirstMapCover(self.engine, self.terrain, coarse, size, self.layers.enabled(COVER),
                                 self.street_surface, None, map_only=True)
        if self._sea_warmup is not None:
            self._sea_warmup.focus(camera.x, camera.z)
        street_map = self.street_map if self.layers.enabled(STREETS) else None
        return FirstMapCover(self.engine, self.terrain, camera, size, self.layers.enabled(COVER),
                             self.street_surface if street_map is not None else None, street_map)

    def _prepare_driving_hud(self, _=None):
        self._driving_hud = DrivingHud(self.engine, self._hud_feed, self.graph, self.hud,
                                      self._minimap_name, self._minimap_caption,
                                      native=(self._feedback, self.spec, self.clock, self.navigation),
                                      map_feed=self._menu_input.feed, photo=self._photo_opportunity)
        runtime = self.engine._gui_runtime
        for page in (PAUSE_PAGE, MAP_PAGE):
            runtime.prepare_page(page, [])
        self._presenter._pages.update(pause=PAUSE_PAGE, map=MAP_PAGE)
        self._loading.paint(1.0, *self._size)
        runtime.prepare_page(LOADING_PAGE, self._loading.panels)
        hints = _hints(self._size[0] * ui.DESIGN_H / self._size[1],
                       [("ARRASTRAR", "Encuadrar"), ("RUEDA", "Zoom"), ("ESPACIO", "Tomar foto"), ("ESC", "Volver")])
        runtime.prepare_page(PHOTO_PREVIEW_PAGE, [hints])
        runtime.prepare_page(PHOTO_CAPTURE_PAGE, [])
        reframe = _hints(self._size[0] * ui.DESIGN_H / self._size[1],
                         [("ARRASTRAR", "Encuadra el lugar"), ("RUEDA", "Zoom"), ("ESC", "Volver")])
        runtime.prepare_page(PHOTO_REFRAME_PAGE, [reframe])
        self._presenter.publish(self._size)
        if self._direct_screen is not None and not self._direct_started:
            self._direct_started = True
            self._begin_direct()
        self._producer = Thread(target=self._serve, name="stream-native-session", daemon=True)
        self.engine.manage_stream_producer(self._close_producer)
        self._producer.start()

    def _begin_direct(self):
        """Start the packed session at once, with the same car setup and contact the menu uses."""
        at = self._requested_at
        position = self._position(at)
        heading = 0.0
        if at is None and self.navigation is not None:
            spawn = self.navigation.router.spawn_near(position)
            if spawn is not None:
                position, (dx, dz) = spawn
                heading = atan2(dz, dx)
        self.menu.chosen = self.menu.default_model
        self.in_drive = True
        self.mode = "drive"
        self.clock.resume()
        if self._direct_screen == "map":
            centre = self._position(at) if at is not None else self.terrain.centre
            height = MAP_H if self._direct_height is None else float(self._direct_height)
            self.map = mapview.MapCam(*centre, height, self._direct_yaw)
            self.mode = "map"
            self.clock.pause()
        self._start_rig(self.menu.default_model, None, "moderno", position, heading)
        if self.map is None:
            self._menu_input.select(None, {}, drive=True)
        else:
            self._menu_input.select(None, {}, drive=True,
                                    map_camera=(self.map.x, self.map.z, self.map.h, self.map.yaw))
        self._presenter._selection = (None, True)
        if self.map is not None and self._first_map_cover is not None:
            self._first_map_cover.entered = True
            self._first_map_cover.stage(self.material)

    def _map_ground(self):
        terrain = self.terrain
        store = terrain.store
        for level in range(store.nlevels):
            rows, cols = store.dims(level)
            if rows * cols <= 1_048_576:
                raw = store.window(level, 0, 0, rows, cols)
                self._map_elevation = level, raw.astype("float32") * 0.1
                return (terrain.ox, terrain.oz), terrain.step * (1 << level), (rows, cols), raw.astype("<i2", copy=False).tobytes()
        raise ValueError("packed terrain has no bounded level for map projection")

    def _cartographic_height(self, x, z):
        level, heights = self._map_elevation
        return self.terrain._sample(level, x, z, resident=(0, 0, heights)).clip(min=0)

    def run(self):
        policy = _contravia_frame.frame_policy(driving=self._direct_screen is not None,
                                              pages=(DRIVING_PAGE, PAUSE_PAGE, 0, 0),
                                              menu=self._menu_input.feed, map_page=MAP_PAGE,
                                              prepare_teleport=self.building_streamer is not None,
                                              map_ground=self._map_ground())
        self.engine.run_native(policy, vehicle_feed=self._vehicle_feed, feedback=self._feedback,
                               gui_feed=self._hud_feed, recenter=RECENTRE)
        if self._failure is not None:
            raise RuntimeError(f"native free drive failed: {self._failure}") from self._failure

    def start(self, setup, design, *, from_map=False):
        if from_map and self.map is not None:
            self._start_at((self.map.x, self.map.z), self.map.yaw + pi / 2)
            return
        self._pending_start = setup, design, self.display.worker.submit(self._spawn, setup["at"]), None
        self._begin_loading()

    def _start_at(self, position, yaw):
        self.menu.chosen = self.menu.free["vehicle"].value
        self.menu.show(None)
        self._pending_start = self.menu.free.start(), self.menu.chosen, None, (position, yaw)
        self._begin_loading()

    def drop_curtain(self):
        pending = getattr(self, "_pending_start", None)
        if pending is not None and pending[2] is not None:
            pending[2].cancel()
        self._pending_start = None
        self._next_candidate = None
        candidate = getattr(self, "_candidate", None)
        if candidate is not None:
            staged = candidate[-1]
            if staged is None or not staged._submitted:
                if staged is not None:
                    staged.close()
                self._candidate = None
                self._contact.follow_vehicle()
        super().drop_curtain()

    def _begin_loading(self):
        self.curtain = curtain.Curtain(perf_counter())
        self._menu_input.select(LOADING_PAGE, {})
        self._presenter._selection = None

    def _start_rig(self, model, palette, family, position, yaw):
        if self._candidate is not None:
            self._next_candidate = model, palette, family, position, yaw
            return
        x, z = position
        self._sequence += 1
        self._contact_generation = max(self._contact_generation, self._contact.snapshot.generation) + 1
        self._contact.prepare_placement(self._contact_generation, x, z, yaw, CONTACT_RADIUS)
        self._candidate = model, palette, family, x, z, yaw, None

    def set_vehicle(self, vehicle, palette=None, family=None):
        if self._sequence and family is None:
            family = self.family
        self._start_rig(vehicle, palette, family or "moderno", (self.car.x, self.car.z), self.car.yaw)

    def _advance_start(self):
        if self._pending_start is None:
            return
        setup, design, spawn, placement = self._pending_start
        if spawn is not None and not spawn.done():
            return
        model = self.menu.default_model if design is None else self.menu.builder.want(design)
        if model is None:
            return
        if placement is None:
            position, (dx, dz) = spawn.result()
            placement = position, atan2(dz, dx)
        self._start_rig(model, None if design is None else design.palette(),
                        "moderno" if design is None else design.base, *placement)
        self.clock.set(parse_at(setup["when"]), setup["warp"])
        self.km = 0.0
        self._pending_start = None

    def _clear_position(self, spec, x, z, yaw):
        if not self.layers.enabled(BUILDINGS) or self.building_streamer is None:
            return x, z
        from contravia.stream.building_placement import clear_position

        return clear_position(self.data, self.terrain, self.surface, spec, x, z, yaw)

    def _prepare_teleport(self):
        action = self._feedback.pending_action()
        if action is None or action[1] != PREPARE_TELEPORT:
            return
        serial, _, (x, z, yaw, _) = action
        position = self._clear_position(self.spec, x, z, yaw)
        self._menu_input.feed.publish_placement(serial, position)
        self._feedback.acknowledge_action(serial)

    def _advance_rig(self):
        if self._candidate is None:
            return
        from contravia.rules import handling

        model, palette, family, x, z, yaw, rig = self._candidate
        if rig is None:
            if self._checked_placement != self._sequence:
                spec = handling.spec_for(model.params, family)
                position = self._clear_position(spec, x, z, yaw)
                if position is None:
                    raise RuntimeError("no supported vehicle pose clear of mapped buildings near the start")
                if position != (x, z):
                    x, z = position
                    self._candidate = model, palette, family, x, z, yaw, None
                    self._contact.prepare_placement(self._contact_generation, x, z, yaw, CONTACT_RADIUS)
                self._checked_placement = self._sequence
            snapshot = self._contact.snapshot
            if snapshot.error is not None:
                raise RuntimeError(snapshot.error)
            if snapshot.generation != self._contact_generation or not snapshot.covers(x, z, CONTACT_RADIUS):
                return
            surface = ResidentContact(snapshot)
            spec = handling.spec_for(model.params, family)
            state = CarState(x, z, yaw, 0.0, float(surface.height(x, z)))
            drive = NativeDrive(spec, state, surface, desktop=True)
            rig = drive.stage_desktop_rig(self.engine, model, palette)
            self._candidate = model, palette, family, x, z, yaw, rig
        if rig.install(self._vehicle_feed, self._sequence, (self._contact.feed, CONTACT_RADIUS, 1.0)):
            if self._active is not None:
                self._active.close()
            self._active, self._candidate = rig, None
            self.model, self.family, self.spec = model, family, rig.drive.spec
            self._driving_hud._native = self._feedback, self.spec, self.clock, self.navigation
            self._contact.follow_vehicle()
            self.contact_status = "ready"
            if self._next_candidate is not None:
                next_candidate, self._next_candidate = self._next_candidate, None
                self._start_rig(*next_candidate)

    def _read_motion(self):
        observation = self._feedback.latest_vehicle(self._motion_tick)
        if observation is None:
            return
        self._motion_tick, _, _, _, _, _, motion, _ = observation
        (x, _, z), (qx, qy, qz, qw), (vx, _, vz), gear, rpm, ground = motion
        fx, fz = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qz - qw * qy)
        self.car = CarState(x, z, atan2(fz, fx), vx * fx + vz * fz, ground, gear=gear, rpm=rpm)

    def _read_view(self):
        observation = self._feedback.latest_view(self._view_tick)
        if observation is None:
            return
        self._view_tick, _, _, self._size, _, _, view = observation
        self.engine.w, self.engine.h = self._size
        if view is None or self.curtain is not None:
            return
        mode, projection = view
        if mode == MAP_VIEW:
            if self.menu.current == "card":
                return
            if self.menu.current != "map":
                # The native policy already owns this camera; showing the screen must not start a Python flight.
                self.map = mapview.MapCam(*projection[:4])
                self.menu.show("map")
                self._presenter._selection = MAP_PAGE, id(self.menu.screens["map"].map_page)
            self.map = mapview.MapCam(*projection[:4])
        elif mode == PAUSE_VIEW and self.menu.current in (None, "map") and self.in_drive:
            self.menu.pause()
        elif self.menu.current == "map" and mode == 1:
            self.menu.resume() if self.in_drive else self.menu.to_menu()

    def _photo_opportunity(self, car, aspect):
        routed = None if self.navigation is None else self.navigation.destination_id
        return photography.opportunity(self.places, self.album, self.terrain, car, aspect,
                                       routed or self._selected_place_id, buildings=self.layers.enabled(BUILDINGS))

    def _aim_photo(self):
        if self._photo_place is not None or self._photo_job is not None:
            return
        available = self._photo_opportunity(self.car, self._size[0] / self._size[1])
        if available is not None:
            place, target, fov, corners = available
            if self._menu_input.feed.set_photo_target(((*target, fov), corners.tolist())):
                self._photo_place = place
                self.clock.pause()
                return
        self.hud.note("Detén el carro donde puedas encuadrar el lugar")

    def _map_and_photo_actions(self):
        action = self._feedback.pending_action()
        if action is None:
            return
        serial, kind, data = action
        if kind == MAP_FILTER:
            self.show_places = not self.show_places
        elif kind == MAP_PLACE:
            width = self._size[0] * ui.DESIGN_H / self._size[1]
            mark = self.map_mark(width, mapview.MapCam(*data))
            if mark is not None and len(mark.ids) == 1:
                self._selected_place_id = mark.ids[0]
                self.menu.view_card(self.places.by_id(self._selected_place_id))
        elif kind == AIM_PHOTO:
            self._aim_photo()
        elif kind == CANCEL_PHOTO:
            self._menu_input.feed.set_photo_target(None)
            self._photo_place = None
            self.clock.resume()
        else:
            return
        self._feedback.acknowledge_action(serial)

    def _advance_photo(self):
        result = self._feedback.take_capture()
        if result is not None:
            _, _, _, image, error = result
            place = self._photo_place
            if place is not None:
                self._menu_input.feed.set_photo_target(None)
                if error is not None or image is None:
                    self._photo_place = None
                    self.clock.resume()
                    self.hud.note("La cámara no pudo guardar la foto")
                else:
                    self._photo_job = self._photo_writer.submit(
                        photography.save, self.album.provinces, place.id, self.clock.now().strftime("%H:%M"), image)
        if self._photo_job is not None and self._photo_job.done():
            job, self._photo_job = self._photo_job, None
            place, self._photo_place = self._photo_place, None
            try:
                self.album = job.result()
            except OSError:
                self.clock.resume()
                self.hud.note("No se pudo guardar la foto en el álbum")
            else:
                self.menu.view_card(place, back=None)

    def _serve(self):
        last = perf_counter()
        try:
            while not self._stop.wait(1 / 90):
                now = perf_counter()
                self._menu_input.consume()
                self._prepare_teleport()
                self._read_motion()
                self._read_view()
                self._map_and_photo_actions()
                self._advance_photo()
                self._advance_start()
                self._advance_rig()
                if self._coverage._failure is not None:
                    raise RuntimeError(f"native coverage producer failed: {self._coverage._failure}")
                if self._driving_hud.failure is not None:
                    raise RuntimeError(f"native HUD producer failed: {self._driving_hud.failure}")
                self._menu_input.feed.set_scene_ready(self._coverage_settled())
                if self.curtain is None:
                    self._presenter.update(self._size, min(now - last, 0.05),
                                           drive=self.in_drive and self.mode != "paused")
                elif self._pending_start is None and self._candidate is None and self._active is not None:
                    alpha = self.curtain.step(now, curtain.Waiting(nodes=int(not self._coverage_settled())))
                    self._loading.paint(alpha, *self._size)
                    self.engine._gui_runtime.publish_page(self._hud_feed, LOADING_PAGE, self._loading.panels, self._size)
                    if not self.curtain.up:
                        self.curtain = None
                        self.in_drive = True
                        self.resume()
                        self._presenter.publish(self._size, drive=True)
                last = now
        except Exception as error:
            self._failure = error
            self.engine.quit()

    def _close_producer(self):
        self._stop.set()
        if self._producer is not None:
            self._producer.join()
        self._photo_writer.shutdown(wait=True, cancel_futures=False)
        if self._active is not None:
            self._active.close()
            self._active = None
        if self._candidate is not None and self._candidate[-1] is not None:
            self._candidate[-1].close()
        self._candidate = None
