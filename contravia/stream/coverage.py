"""Keep terrain and street coverage coordinated off the desktop frame lane."""

from queue import Empty, SimpleQueue
from threading import Event, Thread

from contravia.mapview import MapCam
from contravia.stream.layers import NATURE, TERRAIN


class CoverageProducer:
    def __init__(self, app, feedback=None):
        self._app = app
        self._feedback = feedback
        self._observed = None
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

    def _observe(self, generation):
        sample = self._feedback.latest_view(self._observed)
        if sample is None:
            return None, None
        self._observed, eye, target, size, origin, focus, application_view = sample
        navigation = self._app.navigation
        if navigation is not None:
            view = None if application_view is None or application_view[0] != 3 else MapCam(*application_view[1][:4])
            resolver = getattr(self._app, "map_destination", None)
            select = None if view is None or resolver is None else lambda x, z: resolver(view, size, x, z)
            navigation.consume_native_action(self._feedback, select)
            navigation.update(view, viewport=(origin, size[1]))
        cover = self._app._first_map_cover
        if cover is not None and application_view is not None:
            tag = application_view[0]
            if not self._app.layers.enabled(TERRAIN) or (tag == 1 and cover.entered):
                cover.release(self._app._native_sea)
            elif tag in (1, 3, 4):
                if tag in (3, 4):
                    cover.entered = True
                cover.reveal(self._app.material, self._app._native_sea, driving=tag == 1)
                if cover.visible:
                    cover.retire_covered(self._app.streamer, self._app.street_streamer)
        if focus is None:
            return None, eye
        x, z, height, fov, far = focus
        scale = 0.0 if application_view is None else application_view[1][-1]
        forward = tuple(b - a for a, b in zip(eye, target, strict=True))
        return (generation, (x, z, height, scale, (fov, far, size, forward))), eye

    def _run(self):
        generation = 0
        try:
            while True:
                self._wake.wait(None if self._feedback is None else 0.008)
                self._wake.clear()
                if self._stop:
                    return
                while True:
                    try:
                        generation, apply = self._changes.get_nowait()
                    except Empty:
                        break
                    apply()
                eye = None
                if self._feedback is None:
                    request = self._request
                else:
                    request, eye = self._observe(generation)
                if request is not None and request[0] == generation:
                    self._app._focus_coverage(*request[1])
                settled = self._app._streams_settled()
                drawn, streets = self._app._stream_snapshot()
                self._result = generation, settled, frozenset(drawn), streets
                if eye is not None:
                    self._app.forest.update(drawn if self._app.layers.enabled(NATURE) else (), eye)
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
