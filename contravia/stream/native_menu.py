"""Deliver a native screen's discrete input to the existing game menu actions."""

MENU_CLICK = 3
MENU_KEY = 4
MENU_KEYS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Enter", "Escape",
             "q", "e", "Tab", "g", "r", "z", "Delete", "Space", "f")


class NativeMenuInput:
    def __init__(self, feed, feedback, press):
        self.feed = feed
        self._feedback = feedback
        self._press = press
        self._revision = 0
        self._actions = ()

    def select(self, page, widgets, *, drive=False):
        actions = tuple((identifier, widget.on_click) for identifier, widget in widgets.items()
                        if callable(getattr(widget, "on_click", None)))
        revision = self._revision + 1
        if not self.feed.publish(revision, page, drive, [identifier for identifier, _ in actions]):
            raise RuntimeError("could not declare native menu actions")
        self._revision = revision
        self._actions = actions

    def consume(self):
        action = self._feedback.pending_action()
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
