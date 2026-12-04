"""Keep terrain and street coverage coordinated off the desktop frame lane."""

from queue import Empty, SimpleQueue
from threading import Event, Thread


class CoverageProducer:
    def __init__(self, app):
        self._app = app
        self._generation = 0
        self._request = None
        self._result = (-1, False, frozenset(), {})
        self._changes = SimpleQueue()
        self._wake = Event()
        self._stop = False
        self._failure = None
        self._thread = Thread(target=self._run, name="stream-coverage", daemon=True)
        self._thread.start()

    def focus(self, x, z, height, map_scale):
        if self._failure is not None:
            raise RuntimeError(f"could not publish terrain and street coverage: {self._failure}") from self._failure
        self._request = self._generation, (x, z, height, map_scale)
        self._wake.set()

    def change(self, apply):
        self._generation += 1
        self._changes.put((self._generation, apply))
        self._wake.set()

    def _run(self):
        generation = 0
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                if self._stop:
                    return
                while True:
                    try:
                        generation, apply = self._changes.get_nowait()
                    except Empty:
                        break
                    apply()
                request = self._request
                if request is not None and request[0] == generation:
                    self._app._focus_coverage(*request[1])
                settled = self._app._streams_settled()
                drawn, streets = self._app._stream_snapshot()
                self._result = generation, settled, frozenset(drawn), streets
        except Exception as error:
            self._failure = error

    @property
    def settled(self):
        generation, settled, _, _ = self._result
        return generation == self._generation and settled

    def snapshot(self):
        _, _, drawn, streets = self._result
        return drawn, streets

    def close(self):
        if self._stop:
            return
        self._stop = True
        self._wake.set()
        self._thread.join()
