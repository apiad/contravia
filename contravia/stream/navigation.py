"""Run requests off the frame thread and draw the accepted route on the map."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np

from contravia.stream.routing import Router, SearchLimit

ROUTE = "stream-route"
CASING = "stream-route-casing"
MARK = "stream-route-mark"
INK = (0.03, 0.06, 0.10, 1.0)
BLUE = (0.04, 0.57, 1.0, 1.0)


class Navigation:
    def __init__(self, engine, terrain, graph, surface):
        self.engine, self.terrain, self.surface = engine, terrain, surface
        self.router = Router(graph)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="street-route")
        self.job = self.cancelled = self.points = self.destination = self.drawn = None
        self.status = "idle"

    def _height(self, ref, stations, points):
        grade = self.surface.route_height(ref, stations, points)
        if self.router.graph.profile(ref)["structure"] == "tunnel":
            # Keep underground portions readable from above the terrain.
            for i in range(0, len(points), 128):
                part = points[i:i + 128]
                ground = self.terrain.height(part[:, 0], part[:, 1])
                grade[i:i + len(part)] = np.maximum(grade[i:i + len(part)], ground)
        return grade + 3.0

    def _route(self, start, destination, cancelled):
        return self.router.route(start, destination, cancelled.is_set, height=self._height)

    def request(self, start, destination):
        self.clear()
        self.destination, self.status = destination, "searching"
        self.cancelled = Event()
        self.job = self.worker.submit(self._route, start, destination, self.cancelled)

    def update(self, map_cam):
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            try:
                self.points = job.result()
                self.status = "ready" if self.points is not None else "unreachable"
            except SearchLimit:
                self.status = "search limit"
        if map_cam is None or self.points is None:
            self.hide()
            return
        from contravia.mapview import metres_per_pixel

        ox, oz = self.engine.origin
        mpp = metres_per_pixel(map_cam, self.engine.h)
        key = ox, oz, round(mpp, 1)
        if self.drawn == key:
            return
        self.drawn = key
        p = self.points - (ox, 0, oz)
        lines = self.engine.lines
        lines.set(CASING, p[:-1], p[1:], INK, 7)
        lines.set(ROUTE, p[:-1], p[1:], BLUE, 4)
        mark = np.array([[1, 0, 1], [1, 0, -1]]) * mpp * 5
        lines.set(MARK, p[-1] - mark, p[-1] + mark, BLUE, 4)

    def hide(self):
        if self.drawn is not None:
            for key in (CASING, ROUTE, MARK):
                self.engine.lines.remove(key)
            self.drawn = None

    def clear(self):
        if self.job is not None:
            self.cancelled.set()
            self.job.cancel()
        self.job = self.cancelled = self.points = self.destination = None
        self.status = "idle"
        self.hide()

    def state(self):
        return {"status": self.status, "destination": self.destination,
                "segments": 0 if self.points is None else len(self.points) - 1,
                "visible": self.drawn is not None}

    def close(self):
        self.clear()
        self.worker.shutdown(wait=True, cancel_futures=True)
