"""Prepare the free-drive HUD away from the desktop frame owner."""

from math import atan2, hypot
from threading import Event, Thread

import numpy as np
from manifoldx.gui._native import _NativeGui
from manifoldx.vehicles.assists import ASSISTS

from contravia import collect, ui
from contravia.car import CarState
from contravia.hud import MINIMAP_LOW
from contravia.stream.street_display import EMPTY_MAP, StreetDisplay

DRIVING_PAGE = 1
DRIVE_VIEW = 1


def refresh(hud, display, name_text, caption, session, car, origin, rpm, route, destination, time, weather, dt,
            *, map_feed=None):
    hud.set_time(time, weather)
    hud.update(car, origin, rpm, dt=dt)
    height = hud.height or MINIMAP_LOW
    path = None if route is None else route[:, (0, 2)]
    if map_feed is None:
        key = ("drive", session, round(car.x / 2), round(car.z / 2), round(car.yaw / .035),
               round(height / 8), id(route), destination)
        result = display.request(key, display.driving, car.x, car.z, car.yaw, height, path, destination)
    else:
        key = ("drive", session, round(car.x / 20), round(car.z / 20), round(car.yaw / .2), id(route), destination)
        result = display.request(key, display.driving_geometry, car.x, car.z, car.yaw, path)
    if result is None or result[0][:2] != key[:2]:
        return name_text.text
    _, (name, *geometry) = result
    if map_feed is not None:
        if result[0][-2:] != key[-2:]:
            return name_text.text
        if not map_feed.publish_minimap(hud.minimap_on, *geometry):
            raise RuntimeError("could not publish bounded minimap geometry")
    else:
        image, = geometry
        if hud.disc_image.svg != image:
            hud.disc_image.svg = image
    hud.set_address(name, "", "")
    if name_text.text != name:
        name_text.text = name
        ui.refit(caption)
    return name


class DrivingHud:
    def __init__(self, engine, feed, graph, hud, name_text, caption, *, native=None, map_feed=None):
        self.engine = engine
        self.feed = feed
        self.hud = hud
        self.display = StreetDisplay(graph)
        self.name_text, self.caption = name_text, caption
        self.gui = _NativeGui(engine)
        self.map_feed = map_feed
        self.gui.prepare_page(DRIVING_PAGE, self._panels())
        self.result = (-1, "")
        self.request = None
        self._native = native
        self._native_tick = None
        self._photo_hint_at = float("-inf")
        self.options = None
        self.failure = None
        self._stop = Event()
        self._thread = Thread(target=self._publish_frames, name="free-drive-hud", daemon=True)
        self._thread.start()

    def _panels(self):
        minimap = self.hud.minimap if self.hud.minimap_on else []
        if self.map_feed is not None and minimap:
            # Keep the disc, place icons and caption. The desktop policy paints the car and compass.
            minimap = [panel for panel in minimap if panel is not self.hud.north
                       and panel is not self.hud.minimap[2 + len(self.hud.marks)]]
        hint = [self.hud.spot_panel] if self.map_feed is not None and self.hud._spot else []
        return self.hud.panels + minimap + hint

    def _publish_frames(self):
        try:
            self._run()
        except Exception as error:
            self.failure = error

    def _native_request(self):
        feedback, spec, clock, navigation = self._native
        snapshot = feedback.latest_vehicle(self._native_tick)
        if snapshot is None:
            return None
        self._native_tick, elapsed, origin, viewport, tag, session, motion, lamps = snapshot
        if tag != DRIVE_VIEW:
            return None
        (x, _, z), (qx, qy, qz, qw), (vx, _, vz), gear, rpm, ground = motion
        fx, fz = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qz - qw * qy)
        car = CarState(x, z, atan2(fz, fx), vx * fx + vz * fz, ground, gear=gear, rpm=rpm,
                       telemetry={"lit": dict(zip(ASSISTS, lamps, strict=True))})
        limits = (spec.engine.idle_rpm, spec.engine.peak_power_rpm * 1.15)
        if elapsed - self._photo_hint_at >= 0.4 and self.hud.places is not None:
            self._photo_hint_at = elapsed
            available = (p for p in self.hud.places.near(x, z, collect.REACH_MAX)
                         if not self.hud.has(p.id) and collect.in_reach(p, x, z))
            place = min(available, key=lambda p: hypot(p.x - x, p.z - z), default=None)
            self.hud.set_spot(place.title if place is not None and abs(car.speed) <= 3.0 else "")
        route = navigation.points if navigation is not None else None
        destination = navigation.destination if navigation is not None else None
        ox, oz = origin
        return (session, viewport, elapsed, car, np.array([ox, 0.0, oz]), limits,
                route, destination, clock.now(), None, 0.0)

    def _run(self):
        previous = None
        session = -1
        pending = False
        viewport = None
        last_elapsed = None
        while not self._stop.wait(1 / 30):
            request = self.request if self._native is None else self._native_request()
            if request is None:
                continue
            if request is not previous:
                current, viewport, elapsed, *sample = request
                if session != current:
                    self.hud.set_address("", "", "")
                    self.hud.disc_image.svg = EMPTY_MAP
                    self.name_text.text = ""
                    ui.refit(self.caption)
                    session = current
                    last_elapsed = None
                if last_elapsed is not None:
                    sample[-1] = max(0.0, elapsed - last_elapsed)
                last_elapsed = elapsed
                options = self.options
                if options is not None:
                    was_visible = self.hud.minimap_on
                    self.hud.configure(*options)
                    if self.map_feed is not None and was_visible != self.hud.minimap_on:
                        self.map_feed.publish_minimap(False, [], [])
                        self.display.key = None
                name = refresh(self.hud, self.display, self.name_text, self.caption, current, *sample,
                               map_feed=self.map_feed)
                self.result = current, name
                previous = request
                pending = True
            if pending:
                pending = not self.gui.publish_page(self.feed, DRIVING_PAGE, self._panels(), viewport)

    def close(self):
        self._stop.set()
        self._thread.join()
        self.display.close()
