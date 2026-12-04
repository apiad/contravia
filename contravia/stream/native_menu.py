"""Deliver a native screen's discrete input to the existing game menu actions."""

MENU_CLICK = 3
MENU_KEY = 4
START_FROM_MAP = 5
MENU_KEYS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Enter", "Escape",
             "q", "e", "Tab", "g", "r", "z", "Delete", "Space", "f")


class NativeMenuInput:
    def __init__(self, feed, feedback, press, start_at=None):
        self.feed = feed
        self._feedback = feedback
        self._press = press
        self._start_at = start_at
        self._revision = 0
        self._actions = ()

    def select(self, page, widgets, *, drive=False, map_camera=None, orbit=None):
        actions = tuple((identifier, widget.on_click) for identifier, widget in widgets.items()
                        if callable(getattr(widget, "on_click", None)))
        revision = self._revision + 1
        if not self.feed.publish(revision, page, drive, [identifier for identifier, _ in actions], map_camera, orbit):
            raise RuntimeError("could not declare native menu actions")
        self._revision = revision
        self._actions = actions

    def consume(self):
        action = self._feedback.pending_action()
        if action is not None and action[1] == START_FROM_MAP and self._start_at is not None:
            serial, _, (x, z, yaw, _) = action
            self._start_at((x, z), yaw)
            self._feedback.acknowledge_action(serial)
            return
        if action is None or action[1] not in (MENU_CLICK, MENU_KEY):
            return
        serial, kind, (revision, index, _, _) = action
        if int(revision) == self._revision:
            index = int(index)
            if kind == MENU_CLICK:
                self._actions[index][1]()
            else:
                self._press(MENU_KEYS[index])
        self._feedback.acknowledge_action(serial)


class NativeMenuPresenter:
    """Publish the existing screen tree and reduce its discrete actions on a producer."""

    def __init__(self, menu, feed, input_bridge, map_page=None):
        self.menu = menu
        self.feed = feed
        self.input = input_bridge
        self.runtime = menu.engine._gui_runtime
        self._map_page = map_page
        self._pages = {}
        self._selection = None

    def publish(self, size, *, drive=False):
        name = self.menu.current
        if name is None:
            selection = None, drive
            if selection != self._selection:
                self.input.select(None, {}, drive=drive)
                self._selection = selection
            return
        self.menu.presentation_size = size
        if self.menu._size != size:
            self.menu.show(name)
        screen = self.menu.screens[name]
        if name not in self._pages:
            page = self._map_page if name == "map" and self._map_page is not None else 16 + len(self._pages)
            self.runtime.prepare_page(page, screen.panels)
            self._pages[name] = page
        else:
            page = self._pages[name]
            if not self.runtime.publish_page(self.feed, page, screen.panels, size):
                return
        if name == "map" and self._map_page is not None:
            selection = page, id(screen.map_page)
            if self._selection != selection:
                cam = self.menu.game.map
                self.input.select(None, {}, drive=drive, map_camera=(cam.x, cam.z, cam.h, cam.yaw))
                self._selection = selection
            return
        widgets = self.runtime._native_pages[page][0]
        orbit = None
        if name in ("garage", "design") and self.menu.game.photo is not None:
            orbit = self.menu.game.photo[1:]
        selection = page, tuple(identifier for identifier, widget in widgets.items()
                                if callable(getattr(widget, "on_click", None))), orbit
        if self._selection != selection:
            self.input.select(page, widgets, orbit=orbit)
            self._selection = selection

    def update(self, size, dt, *, drive=False):
        if self.menu.current is not None:
            self.menu.screens[self.menu.current].tick(min(dt, 0.1))
        self.publish(size, drive=drive)
