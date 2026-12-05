"""Publish the animated main menu and map overlays outside the desktop frame."""

import math
from dataclasses import dataclass
from threading import Event, Thread

from contravia import ui
from contravia.stream.street_display import map_pixel

MAIN_PAGE = 3
MAP_PAGE = 4


@dataclass
class MapPage:
    width: float
    panels: list
    labels: list
    arrow: object
    marker: object
    notice: object
    status: object

    def paint(self, cam, status, car, names):
        if self.notice.text != status:
            self.notice.text = status
            ui.refit(self.status)
        position = None if car is None else map_pixel(cam, car[0], car[1], self.width)
        if position is None:
            self.marker.offset = (-2000, -2000)
        else:
            x, y = position
            self.marker.offset = (round(x - 11), round(y - 11))
            car_x, car_z, yaw = car
            tip = map_pixel(cam, car_x + math.cos(yaw), car_z + math.sin(yaw), self.width)
            if tip is not None:
                angle = round(math.degrees(math.atan2(tip[0] - x, y - tip[1])) / 5) * 5
                arrow = ui.arrow(22, angle)
                if self.arrow.svg != arrow:
                    self.arrow.svg = arrow
        for i, (panel, text) in enumerate(self.labels):
            if i < len(names):
                name, x, y = names[i]
                if text.text != name:
                    text.text = name
                    ui.refit(panel)
                panel.offset = (round(x), round(y))
            else:
                panel.offset = (-2000, -2000)


class MenuPainter:
    def __init__(self, runtime, feed):
        self._runtime = runtime
        self._feed = feed
        self.request = None
        self.failure = None
        self._wake = Event()
        self._stop = False
        self._thread = Thread(target=self._run, name="stream-menu-paint", daemon=True)
        self._thread.start()

    def main(self, backdrop, foreground, viewport, elapsed):
        self._submit(MAIN_PAGE, backdrop, viewport, (foreground, elapsed))

    def map(self, view, viewport, camera, status, car, map_labels):
        self._submit(MAP_PAGE, view, viewport, (camera, status, car, map_labels))

    def _submit(self, page, view, viewport, payload):
        if self.failure is not None:
            raise RuntimeError(f"could not publish a menu page: {self.failure}") from self.failure
        self.request = page, view, viewport, payload
        self._wake.set()

    def _run(self):
        previous = None
        elapsed = 0.0
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                if self._stop:
                    return
                request = self.request
                if request is None:
                    previous = None
                    continue
                page, view, viewport, payload = request
                if page == MAIN_PAGE:
                    foreground, now = payload
                    if view is previous:
                        view.tick(max(0.0, now - elapsed))
                    elapsed = now
                    fragments = self._runtime.page_fragment(view.panels, viewport), foreground
                else:
                    camera, status, car, map_labels = payload
                    view.paint(camera, status, car, map_labels(view.width, camera))
                    fragments = (self._runtime.page_fragment(view.panels, viewport),)
                previous = view
                current = self.request
                if current is None or current[1] is not view:
                    continue
                if page == MAIN_PAGE and current[3][0] is not foreground:
                    continue
                self._runtime.publish_page_fragments(self._feed, page, fragments)
        except Exception as error:
            self.failure = error

    def close(self):
        if self._stop:
            return
        self._stop = True
        self._wake.set()
        self._thread.join()
