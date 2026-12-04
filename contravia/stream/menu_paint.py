"""Publish the existing main-menu backdrop behind event-driven foreground rows."""

from threading import Event, Thread

MAIN_PAGE = 3


class MainMenuPainter:
    def __init__(self, runtime, feed):
        self._runtime = runtime
        self._feed = feed
        self.request = None
        self.failure = None
        self._wake = Event()
        self._stop = False
        self._thread = Thread(target=self._run, name="stream-main-menu", daemon=True)
        self._thread.start()

    def update(self, backdrop, foreground, viewport, elapsed):
        if self.failure is not None:
            raise RuntimeError(f"could not publish the main menu: {self.failure}") from self.failure
        self.request = backdrop, foreground, viewport, elapsed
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
                backdrop, foreground, viewport, now = request
                if backdrop is previous:
                    backdrop.tick(max(0.0, now - elapsed))
                elapsed, previous = now, backdrop
                background = self._runtime.page_fragment(backdrop.panels, viewport)
                current = self.request
                if current is not None and current[0] is backdrop and current[1] is foreground:
                    self._runtime.publish_page_fragments(self._feed, MAIN_PAGE, (background, foreground))
        except Exception as error:
            self.failure = error

    def close(self):
        if self._stop:
            return
        self._stop = True
        self._wake.set()
        self._thread.join()
