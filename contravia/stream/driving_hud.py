"""Prepare the free-drive HUD away from the desktop frame owner."""

from threading import Event, Thread

from manifoldx.gui._native import _NativeGui

from contravia import ui
from contravia.hud import MINIMAP_LOW
from contravia.stream.street_display import EMPTY_MAP, StreetDisplay


DRIVING_PAGE = 1


def refresh(hud, display, name_text, caption, session, car, origin, rpm, route, destination, time, weather, dt):
    hud.set_time(time, weather)
    hud.update(car, origin, rpm, dt=dt)
    height = hud.height or MINIMAP_LOW
    key = ("drive", session, round(car.x / 2), round(car.z / 2), round(car.yaw / .035),
           round(height / 8), id(route), destination)
    result = display.request(key, display.driving, car.x, car.z, car.yaw, height,
                             None if route is None else route[:, (0, 2)], destination)
    if result is None or result[0][:2] != key[:2]:
        return name_text.text
    _, (name, image) = result
    hud.set_address(name, "", "")
    if name_text.text != name:
        name_text.text = name
        ui.refit(caption)
    if hud.disc_image.svg != image:
        hud.disc_image.svg = image
    return name


class DrivingHud:
    def __init__(self, engine, feed, graph, hud, name_text, caption):
        self.engine = engine
        self.feed = feed
        self.hud = hud
        self.display = StreetDisplay(graph)
        self.name_text, self.caption = name_text, caption
        self.gui = _NativeGui(engine)
        self.gui.prepare_page(DRIVING_PAGE, self._panels())
        self.result = (-1, "")
        self.request = None
        self.options = None
        self.failure = None
        self._stop = Event()
        self._thread = Thread(target=self._publish_frames, name="free-drive-hud", daemon=True)
        self._thread.start()

    def _panels(self):
        return self.hud.panels + (self.hud.minimap if self.hud.minimap_on else [])

    def _publish_frames(self):
        try:
            self._run()
        except Exception as error:
            self.failure = error

    def _run(self):
        previous = None
        session = -1
        pending = False
        viewport = None
        last_elapsed = None
        while not self._stop.wait(1 / 30):
            request = self.request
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
                    self.hud.configure(*options)
                name = refresh(self.hud, self.display, self.name_text, self.caption, current, *sample)
                self.result = current, name
                previous = request
                pending = True
            if pending:
                pending = not self.gui.publish_page(self.feed, DRIVING_PAGE, self._panels(), viewport)

    def close(self):
        self._stop.set()
        self._thread.join()
        self.display.close()
