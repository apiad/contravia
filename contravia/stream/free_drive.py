"""Connect the player menus to the packed island and its single driving session."""

import math
from dataclasses import replace
from random import Random
from time import perf_counter
from typing import ClassVar

import numpy as np

from contravia import album, collect, curtain, flight, mapview, placemarks, ui
from contravia.camera import chase
from contravia.clock import Clock, parse_at
from contravia.hud import MARGIN, MINIMAP_SHOWN, Hud
from contravia.input import Driver
from contravia.menu import (
    CLEAR,
    FreeScreen,
    ListScreen,
    MainScreen,
    Menu,
    OptionsScreen,
    PauseScreen,
    Screen,
    _hints,
    _text,
)
from contravia.rules import handling
from contravia.settings import FreeDrive, Options
from contravia.stream.driving_hud import DRIVING_PAGE, DrivingHud
from contravia.stream.driving_hud import refresh as refresh_hud
from contravia.stream.entry import CAPITOLIO, FAR_DRIVE, MAP_TOP, StreamApp
from contravia.stream.menu_paint import MAIN_PAGE, MAP_PAGE, MapPage, MenuPainter
from contravia.stream.native_drive import NativeDrive
from contravia.stream.street_display import EMPTY_MAP, StreetDisplay, visible_labels

PAUSE_PAGE = 2


class StreamMain(MainScreen):
    def tick(self, dt):
        if self.menu._menu_painter is None:
            super().tick(dt)
        else:
            ListScreen.tick(self, dt)


class StreamPause(PauseScreen):
    def location(self):
        return self.menu.game.area or "Modo libre", ""

    def items(self):
        m = self.menu
        route = [("Quitar ruta", "", lambda: (m.game.gps_clear(), m.resume()))] if m.game.destination else []
        return [("Seguir", "", m.resume), ("Mapa", "", lambda: m.show("map")), *route,
                ("Cambiar vehículo", "", lambda: m.show("garage")),
                ("Álbum", "", lambda: m.show("album")), ("Opciones", "", lambda: m.show("options")),
                ("Menú principal", "", m.to_menu)]


class StreamSetup(FreeScreen):
    def rows(self):
        return [r for r in super().rows() if r.key not in ("traffic", "weather")]


class StreamOptions(OptionsScreen):
    def rows(self):
        return [r for r in super().rows() if r.key in ("units", "minimap", "credits")]


class StreamMap(Screen):
    def build(self, width):
        from manifoldx.gui import Image, Panel

        if self.menu.current_before != "map":
            self.back_to_pause = self.menu.current_before == "pause"
        labels = []
        for _ in range(10):
            text = _text("", ui.BOLD, 15, ui.PAPER)
            panel = Panel([text], anchor="top-left", offset=(-2000, -2000),
                          style_overrides={"padding": "1 5", "bg": ui.alpha(ui.INK, 0.88)})
            labels.append((panel, text))
        places = []
        for _ in range(24):
            icon = Image(placemarks.icon("lugar", False), style_overrides={"width": 24})
            panel = Panel([icon], anchor="top-left", offset=(-2000, -2000), style_overrides=CLEAR)
            places.append((panel, icon))
        arrow = Image(ui.arrow(22), style_overrides={"width": 22})
        marker = Panel([arrow], anchor="top-left", offset=(-2000, -2000), style_overrides=CLEAR)
        cross = Panel([], anchor="center", style_overrides={**CLEAR, "width": 22, "height": 22,
                                                             "border": 3, "border_color": ui.YELLOW})
        notice = _text("", ui.BOLD, 17, ui.PAPER)
        status = Panel([notice], anchor="top-left", offset=(24, 24),
                       style_overrides={"padding": "4 8", "bg": ui.alpha(ui.INK, .88)})
        keys = [("RUEDA", "Zoom"), ("ARRASTRAR", "Mover"), ("Q E", "Girar")]
        if self.menu.game.in_drive and self.menu.game.navigation is not None:
            keys.append(("ENTER", "Trazar ruta"))
        hints = _hints(width, [*keys, ("F", "Ver ficha"), ("TAB", "Lugares"),
                               ("T", "Teletransportarse"), ("ESC", "Volver")])
        self.panels = [*(p for p, _ in labels), *(p for p, _ in places), marker, cross, status, hints]
        self.map_page = MapPage(width, self.panels, labels, arrow, marker, notice, status, places)
        self.menu.game.open_map()

    def key(self, key):
        if key == "back":
            if self.menu.game.in_drive:
                self.menu.game.return_from_map(self.back_to_pause)
            else:
                self.menu.to_menu()
        elif key == "enter":
            g = self.menu.game
            mark = g.map_mark(self.map_page.width, g.map)
            g.gps_to(*(mark.at if mark is not None and len(mark.ids) == 1 else (g.map.x, g.map.z)))
        elif key == "f":
            g = self.menu.game
            mark = g.map_mark(self.map_page.width, g.map)
            if mark is not None and len(mark.ids) == 1:
                self.menu.view_card(g.places.by_id(mark.ids[0]))
        elif key == "tab":
            self.menu.game.show_places = not self.menu.game.show_places

    def tick(self, dt):
        game = self.menu.game
        camera = game.map
        if camera is None:
            return
        status = game.route_status or ("Elige un destino" if game.navigation and game.in_drive else "Mapa de Cuba")
        car = (game.car.x, game.car.z, game.car.yaw) if game.in_drive and not self.menu.hosted else None
        painter = self.menu._menu_painter
        if painter is None:
            width = self.map_page.width
            marks = game.map_places(width, camera)
            mark = placemarks.under_cross(marks, width, ui.DESIGN_H)
            self.map_page.paint(camera, mark.label if mark else status, car, game.map_labels(width, camera), marks)
            return
        if not self.menu._map_declared:
            self.menu.engine._gui_runtime.prepare_page(MAP_PAGE, self.panels)
            self.menu._map_declared = True
        viewport = self.menu.engine.w, self.menu.engine.h
        painter.map(self.map_page, viewport, camera, status, car, game.map_labels, game.map_places)


class StreamMenu(Menu):
    screen_types: ClassVar = {**Menu.screen_types, "main": StreamMain, "pause": StreamPause,
                    "options": StreamOptions, "free": StreamSetup, "map": StreamMap}

    _menu_painter = None
    _main_declared = False
    _map_declared = False
    _main_view = None
    _main_elapsed = 0.0
    _pause_view = None
    _pause_declared = False

    def show(self, name):
        self._main_view = None
        if self._menu_painter is not None:
            self._menu_painter.request = None
        super().show(name)
        self._prepare_main_page(0.0)
        self._pause_view = None
        self._prepare_pause_page()

    def _prepare_main_page(self, dt):
        if self.current != "main" or self._menu_painter is None:
            return
        screen = self.screens["main"]
        viewport = self.engine.w, self.engine.h
        view = (viewport, screen.index, screen.note.text)
        runtime = self.engine._gui_runtime
        if view != self._main_view:
            foreground = screen.panels[len(screen.backdrop.panels):]
            self._main_foreground = runtime.page_fragment(foreground, viewport)
            self._main_view = view
        if not self._main_declared:
            runtime.prepare_page(MAIN_PAGE, screen.panels)
            self._main_declared = True
        self._main_elapsed += dt
        self._menu_painter.main(screen.backdrop, self._main_foreground, viewport, self._main_elapsed)

    def _prepare_pause_page(self):
        if self.hosted or self.current != "pause" or self.game._driving_hud is None:
            return
        screen = self.screens["pause"]
        view = (screen.index, screen.note.text)
        if view == self._pause_view:
            return
        runtime = self.engine._gui_runtime
        if not self._pause_declared:
            runtime.prepare_page(PAUSE_PAGE, screen.panels)
            self._pause_declared = True
        elif not runtime.publish_page(self.game._hud_feed, PAUSE_PAGE, screen.panels,
                                      (self.engine.w, self.engine.h)):
            return
        self._pause_view = view

    def view_card(self, place, back="map"):
        if place.id == collect.MODELLED["Capitolio"]:
            place = replace(place, text=(
                "Desde el Paseo del Prado se ven la escalinata y la cúpula del Capitolio. "
                "El edificio abrió en 1929 y alberga la Asamblea Nacional del Poder Popular. "
                "Fuente histórica: guía oficial de La Habana, Cuba Travel. "
                "Huella: colaboradores de OpenStreetMap (relación 12639209, ODbL). "
                "Modelo: Contravía."
            ))
        else:
            place = replace(place, text=f"{place.municipio}, {place.province}. Ubicación: colaboradores de OpenStreetMap.")
        super().view_card(place, back)

    def open_place(self):
        # The packed world has no legacy province to open.
        pass

    def start_free(self):
        self.chosen = self.free["vehicle"].value
        self.show(None)
        self.game.start(self.free.start(), self.chosen)

    def open_map(self):
        self.show("map")

    def press(self, key):
        if self.current is None and key in ("m", "Escape") and self.game.mode == "drive":
            if key == "m":
                self.show("map")
            else:
                self.pause()
        elif self.current is not None or self.game.curtain is not None:
            super().press(key)

    def update(self, query, dt):
        if self.current is None and self.game.curtain is None and self.engine.input.just_pressed("m"):
            self.press("m")
            return
        super().update(query, dt)
        self._prepare_main_page(dt)
        self._prepare_pause_page()


class FreeDriveApp(StreamApp):
    """Player-facing controls and UI around the same car, world and router used by direct drive."""

    def __init__(self, engine, data, at=None, layers="all", *, desktop_feedback=None):
        super().__init__(engine, data, at=CAPITOLIO if at is None else at, layers=layers,
                         host_terrain=True, desktop_feedback=desktop_feedback)
        self.clock = Clock(at=parse_at("10:00"))
        self.clock.pause()
        self.curtain = self._curtain_panel = self.pending = None
        self.family, self.photo, self.area, self.km = "moderno", None, "", 0.0
        self.in_drive = False
        self._land_car = False
        self._pending_descent = False
        self._driving_hud = None
        self._hud_elapsed = 0.0
        self._hud_feed = None
        if hasattr(engine, "host_gui_feed"):
            from manifoldx._core_native import _DesktopGuiFeed

            self._hud_feed = _DesktopGuiFeed()
            engine.host_gui_feed(self._hud_feed)
        self.display = StreetDisplay(self.graph)
        self._display_result = None
        self._labels_key, self._labels = None, []
        self._session = 0
        self._rng = Random()
        self.overlay_on = False
        self.hud = Hud(engine, minimap_image=EMPTY_MAP)
        self.places = collect.Places.load()
        self.album = album.Album.load({p.id: p.province for p in self.places})
        self.show_places = True
        self.hud.set_places(self.places, lambda pid: self.album.has(pid))
        engine.on("startup")(self._place_minimap_caption)
        free = FreeDrive.from_flags(at=(0.0, 0.0) if at is None else self._position(at))
        self.menu = StreamMenu(engine, self, free, Options.load(), register_update=False,
                               hosted=desktop_feedback is not None)
        engine.on("startup")(self._prepare_driving_hud)

    def _started(self, _=None):
        if getattr(self.engine, "_desktop_ran", False) and self.forest._native is not None:
            from contravia.stream.forest import ForestPublisher

            self.forest = ForestPublisher(self.forest)
        if self._host_terrain and self.engine._desktop_ran and hasattr(self.engine, "manage_stream_producer"):
            from contravia.stream.coverage import CoverageProducer

            self._coverage = CoverageProducer(self)
            self.engine.manage_stream_producer(self._coverage.close)
        from contravia.stream.materials import upload_ground_tiles

        upload_ground_tiles(self.engine, self.material.baked)
        self.engine.gui.design_height = ui.DESIGN_H
        self._curtain_panel = curtain.Panel(self.engine)

    def _place_minimap_caption(self, _=None):
        from manifoldx.gui import Panel

        self._minimap_name = _text("", ui.BOLD, 15, ui.PAPER)
        self._minimap_caption = Panel([self._minimap_name], anchor="top-right",
                                      offset=(MARGIN, MARGIN + MINIMAP_SHOWN + 7),
                                      style_overrides={"padding": "1 5", "bg": ui.alpha(ui.INK, 0.88)})
        self.hud.minimap.append(self._minimap_caption)

    def _prepare_driving_hud(self, _=None):
        if self._hud_feed is None or not self.engine._desktop_ran or self.engine._debug_hud:
            return
        self._driving_hud = DrivingHud(self.engine, self._hud_feed, self.graph, self.hud,
                                      self._minimap_name, self._minimap_caption)
        self.menu._menu_painter = MenuPainter(self.engine._gui_runtime, self._hud_feed)
        self.engine.manage_stream_producer(self.menu._menu_painter.close)
        self.menu._prepare_main_page(0.0)
        if self.menu.current == "main":
            self.engine.select_host_gui_page(MAIN_PAGE)

    def _show_driving_hud(self, show):
        if self._driving_hud is None:
            self.hud.show(show)
        else:
            page = {"main": MAIN_PAGE, "pause": PAUSE_PAGE,
                    "map": MAP_PAGE if self.menu._map_declared else None}.get(self.menu.current)
            self.engine.select_host_gui_page(DRIVING_PAGE if show else page)
            if not show:
                self._driving_hud.request = None

    def apply_options(self, options, quality=False):
        hud_options = options["units"].value, options["minimap"].value
        if self._driving_hud is None:
            self.hud.configure(*hud_options)
        else:
            self._driving_hud.options = hud_options
        _, q = options.quality()
        self.hud.configure_quality(q)

    @property
    def destination(self):
        return self.navigation.destination if self.navigation else None

    @property
    def route_status(self):
        if self.navigation is None:
            return ""
        return {"searching": "Buscando ruta…", "ready": "Ruta trazada", "unreachable": "No hay ruta",
                "search limit": "No se pudo trazar la ruta"}.get(self.navigation.status, "")

    def gps_to(self, x, z):
        if self.navigation is None or not self.in_drive:
            return False
        self.navigation.request((self.car.x, self.car.z), (x, z))
        return True

    def gps_clear(self):
        if self.navigation is not None:
            self.navigation.clear()

    def _map_actions(self, inp):
        if inp.just_pressed("m"):
            self.menu.screens["map"].key("back")
            return True
        if inp.just_pressed("t"):
            self.menu.show(None)
            self._land_car = True
            if self.in_drive:
                self._session += 1
                self.gps_clear()
                self._clear_location_hud()
                self._fly_down(start=(self.eye.copy(), self.target.copy()))
                if not self._pending_descent:
                    self.resume()
            else:
                self.menu.chosen = self.menu.free["vehicle"].value
                self.flight = None
                self.start(self.menu.free.start(), self.menu.chosen, from_map=True)
            return True
        if inp.just_pressed("p"):
            self.menu.screens["map"].key("enter")
        if inp.just_pressed("Delete"):
            self.gps_clear()
        return False

    def open_map(self):
        self.clock.pause()
        if self.map is None:
            if self.in_drive:
                self._fly_up()
            else:
                self.map = mapview.MapCam(self.car.x, self.car.z, MAP_TOP, 0.0)

    def return_from_map(self, paused):
        self._land_car = False
        # Start from the displayed pose even when the climb is interrupted.
        _, eye, target = chase(None, self.car, 0.0, self.surface)
        self.flight = flight.down((self.eye.copy(), self.target.copy()), (eye, target),
                                  (self.car.x, self.car.z))
        if paused:
            self.map = None
            self.menu.show("pause")
        else:
            self.menu.resume()

    def open_garage(self):
        self.mode = "garage"
        self.clock.pause()

    def pause(self):
        self.mode = "paused"
        self.clock.pause()

    def resume(self):
        self.mode, self.map, self.photo = "drive", None, None
        self.clock.resume()
        self.rig = None
        self.driver = Driver()

    def to_menu(self):
        self._pending_descent = False
        self.mode, self.map, self.photo, self.in_drive = "menu", None, None, False
        self.clock.pause()
        self.gps_clear()
        self.drop_curtain()

    def drop_curtain(self):
        if self.pending is not None and self.pending[2] is not None:
            self.pending[2].cancel()
        self.curtain, self.pending = None, None
        if self._curtain_panel is not None:
            self._curtain_panel.show(0.0)

    def start(self, setup, design, *, from_map=False):
        self._session += 1
        if from_map:
            # Keep displaying the map while the selected vehicle is being prepared.
            self.pending = setup, design, None
        else:
            self.curtain = curtain.Curtain(perf_counter())
            self._curtain_panel.show(1.0)
            self.pending = setup, design, self.display.worker.submit(self._spawn, setup["at"])

    def _spawn(self, at):
        if at is None and self.graph is not None:
            for ref in self._rng.sample(range(1, len(self.graph.edges) + 1), min(20, len(self.graph.edges))):
                curve = self.graph.alignment(ref)
                point, _ = curve.sample([curve.length / 2])
                spawn = self.navigation.router.spawn_near(point[0])
                if spawn is not None:
                    return spawn
        x, z = self._position(None) if at is None else at
        spawn = self.navigation.router.spawn_near((x, z)) if self.navigation is not None else None
        return spawn if spawn is not None else ((x, z), (1.0, 0.0))

    def set_vehicle(self, vehicle, palette=None, family=None):
        from manifoldx.modeling.assets.car import spawn_car

        for handles in (self.handles or {}).values():
            for h in handles:
                h.destroy()
        self.model, self.family = vehicle, family or self.family
        self.handles = spawn_car(self.engine, vehicle, palette=palette)
        car = self.car
        self.spec = handling.spec_for(vehicle.params, self.family)
        if self.driven is not None:
            self.driven.close()
        self.driven = None
        self._place_car(car.x, car.z, car.yaw, car.y, reset=False)

    def _new_drive(self, state, surface):
        return NativeDrive(self.spec, state, surface)

    def _finish_start(self):
        setup, design, spawn = self.pending
        if spawn is not None and not spawn.done():
            return
        if design is not None and self.menu.builder.want(design) is None:
            return
        start_pose = (self.eye.copy(), self.target.copy()) if spawn is None else None
        self.menu._put(design)
        if spawn is None:
            self._fly_down(start=start_pose)
            self.clock.resume()
        else:
            (x, z), (dx, dz) = spawn.result()
            self._place_car(float(x), float(z), math.atan2(dz, dx))
        self.km = 0.0
        self.clock.set(parse_at(setup["when"]), setup["warp"])
        self.mode = "map" if self._pending_descent else "drive"
        self.in_drive, self.pending = True, None
        self.rig = None
        self.driver = Driver()
        self.hud.height = None
        self._clear_location_hud()

    def _clear_location_hud(self):
        self.area = ""
        if self._driving_hud is not None:
            self._driving_hud.request = None
            return
        self.hud.set_address("", "", "")
        self._minimap_name.text = ""
        self.hud.disc_image.svg = EMPTY_MAP

    def _step_view(self, dt):
        if self._pending_descent:
            self._fly_down(start=(self.eye.copy(), self.target.copy()))
            if not self._pending_descent:
                self.resume()
        if self.flight is not None and self.map is None:
            self._show_driving_hud(False)
            self._flight_frame(dt, move_car=self._land_car)
            return
        previous = self.mode
        self.menu.update(None, dt)
        self._show_driving_hud(self.mode == "drive" and self.curtain is None and self.flight is None)
        if self.flight is not None:
            if previous == self.mode == "map":
                self._map_frame(dt)
            if self.flight is not None:
                self._flight_frame(dt, move_car=self._land_car)
            return
        if self.mode != previous and self.mode != "drive":
            return
        if self.pending is not None:
            self._finish_start()
            if self.flight is not None:
                return
        if self.mode == "drive":
            if self.curtain is None and previous == "drive":
                x, z = self.car.x, self.car.z
                self._drive_frame(dt)
                self.km += math.hypot(self.car.x - x, self.car.z - z) / 1000
            else:
                self._still_view()
            self._update_hud(dt)
        elif self.mode == "map" and previous == "map":
            self._map_frame(dt)
        elif self.mode == "garage":
            self._garage_view()
        if self.curtain is not None:
            if self.pending is None:
                self._curtain_panel.show(self.curtain.step(perf_counter(), curtain.Waiting(nodes=int(self.waiting()))))
                if not self.curtain.up:
                    self.drop_curtain()
                    self.clock.resume()
            else:
                self._curtain_panel.show(1.0)

    def _still_view(self):
        if not self._complete_pending_place():
            return
        surface = self._resident(self.car.x, self.car.z, self.car.yaw)
        self.rig, eye, target = chase(None, self.car, 0.0, surface)
        self._place_camera(eye, target, FAR_DRIVE)
        self.engine.camera.vertical_scale = 1.0
        self._focus(self.car.x, self.car.z, self.car.y)

    def _garage_view(self):
        yaw, pitch, radius = self.photo or (self.car.yaw + 2.4, .22, 9.0)
        aim = np.array([self.car.x, self.car.y + 1, self.car.z])
        eye = aim + radius * np.array([math.cos(yaw) * math.cos(pitch), math.sin(pitch),
                                       math.sin(yaw) * math.cos(pitch)])
        self._place_camera(eye, aim, FAR_DRIVE)
        self.engine.camera.vertical_scale = 1.0
        self._focus(self.car.x, self.car.z, self.car.y)

    def _update_hud(self, dt):
        engine = self.spec.engine
        nav = self.navigation
        sample = (self.car, self.o, (engine.idle_rpm, engine.peak_power_rpm * 1.15),
                  nav.points if nav is not None else None, self.destination, self.clock.now(),
                  getattr(self, "weather_state", None), dt)
        if self._driving_hud is None:
            self.area = refresh_hud(self.hud, self.display, self._minimap_name, self._minimap_caption,
                                    self._session, *sample)
        elif self.curtain is None:
            if self._driving_hud.failure is not None:
                raise RuntimeError("could not publish the driving HUD") from self._driving_hud.failure
            self._hud_elapsed += dt
            self._driving_hud.request = (self._session, (self.engine.w, self.engine.h),
                                         self._hud_elapsed, *sample)
            session, name = self._driving_hud.result
            if session == self._session:
                self.area = name

    def map_places(self, width, camera):
        if not self.show_places or camera is None:
            return []
        elevation = getattr(self, "_cartographic_height", None)
        marks = placemarks.on_map(self.places, self.album.has, camera, width, ui.DESIGN_H,
                                  elevation=elevation, provinces=camera.h >= 120_000)
        modelled = collect.MODELLED.values()
        return sorted(marks, key=lambda mark: (not any(pid in modelled for pid in mark.ids),
                                               not mark.got, -len(mark.ids), mark.label))

    def map_mark(self, width, camera):
        return placemarks.under_cross(self.map_places(width, camera), width, ui.DESIGN_H)

    def map_destination(self, camera, size, x, z):
        width = size[0] * ui.DESIGN_H / size[1]
        mark = self.map_mark(width, replace(camera, x=x, z=z))
        if mark is not None and len(mark.ids) == 1:
            return mark.at, mark.ids[0]
        return (x, z), None

    def map_labels(self, width, cam=None):
        cam = self.map if cam is None else cam
        if cam is None or cam.h > 950:
            return []
        side = 256 if cam.h < 450 else 512
        tile = math.floor(cam.x / side), math.floor(cam.z / side), side
        result = self.display.request(("map", *tile), self.display.anchors, *tile)
        if result is not None and result[0][0] == "map":
            self._display_result = result
        if self._display_result is None:
            return []
        shown, anchors = self._display_result
        key = (shown, round(cam.x / 2), round(cam.z / 2), round(cam.h / 2), round(cam.yaw / .01), width)
        if key != self._labels_key:
            self._labels_key = key
            self._labels = visible_labels(cam, width, *anchors)
        return self._labels

    def close(self, _=None):
        if getattr(self, "_closed", False):
            return
        if self.menu._menu_painter is not None:
            self.menu._menu_painter.close()
        if self._driving_hud is not None:
            self._driving_hud.close()
        self.display.close()
        if self.driven is not None:
            self.driven.close()
        super().close()
