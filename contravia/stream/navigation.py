"""Run requests off the frame thread and draw the accepted route on the map."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock, Thread

import numpy as np

from contravia.stream.routing import Router, SearchLimit

ROUTE = "stream-route"
CASING = "stream-route-casing"
MARK = "stream-route-mark"
INK = (0.03, 0.06, 0.10, 1.0)
BLUE = (0.04, 0.57, 1.0, 1.0)
REQUEST_ROUTE = 1
REMOVE_ROUTE = 2


class Navigation:
    def __init__(self, engine, terrain, graph, surface, *, host_lines=False):
        self.engine, self.terrain, self.surface = engine, terrain, surface
        self.router = Router(graph)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="street-route")
        self.job = self.cancelled = self.points = self.destination = self.drawn = None
        self.status = "idle"
        self.destination_id = None
        self._revision = 0
        self.map_feed = None
        self._jobs_lock = RLock()
        self._line_thread = None
        self._line_request = (None, None)
        graphics = getattr(engine, "_graphics", None)
        self._line_graphics = graphics if host_lines and hasattr(graphics, "host_lines") else None
        if self._line_graphics is not None:
            self._line_graphics.host_lines()
            self._line_wake = Event()
            self._line_stop = False
            self._line_failure = None
            self._line_thread = Thread(target=self._publish_lines, name="stream-route-lines", daemon=True)
            self._line_thread.start()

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

    def request(self, start, destination, destination_id=None):
        with self._jobs_lock:
            self._cancel_request()
            if (self.map_feed is not None and self.points is not None
                    and (destination, destination_id) != (self.destination, self.destination_id)):
                # Only a recalculation for the same destination can keep the accepted line.
                self.points = None
                self.hide()
                self._publish_route()
            self.destination, self.status = destination, "searching"
            self.destination_id = destination_id
            self.cancelled = Event()
            self.job = self._revision, self.worker.submit(self._route, start, destination, self.cancelled)

    def consume_native_action(self, feedback, select=None):
        """Consume a policy request from the asynchronous scene producer."""
        action = feedback.pending_action()
        if action is None:
            return
        serial, kind, (x, z, target_x, target_z) = action
        if kind == REQUEST_ROUTE:
            destination, ident = ((target_x, target_z), None) if select is None else select(target_x, target_z)
            self.request((x, z), destination, ident)
        elif kind == REMOVE_ROUTE:
            self.clear()
        else:
            return
        feedback.acknowledge_action(serial)

    def update(self, map_cam, *, viewport=None):
        with self._jobs_lock:
            self._update(map_cam, viewport)

    def _update(self, map_cam, viewport):
        if self.job is not None and self.job[1].done():
            (revision, job), self.job = self.job, None
            if revision == self._revision:
                try:
                    points = job.result()
                    empty = points is not None and len(points) < 2
                    if empty:
                        points = None  # a route from a point to itself has no line to draw
                    self.points = points
                    status = "ready" if points is not None or empty else "unreachable"
                except SearchLimit:
                    self.points = None
                    status = "search limit"
                if self.map_feed is None:
                    self.hide()
                self._publish_route()
                self.status = status
        if self.map_feed is not None:
            self.drawn = ("overlay",) if map_cam is not None and self.points is not None else None
            return
        if map_cam is None or self.points is None:
            self.hide()
            return
        from contravia.mapview import metres_per_pixel

        if viewport is None:
            viewport = self.engine.origin, self.engine.h
        (ox, oz), height = viewport
        mpp = metres_per_pixel(map_cam, height)
        key = ox, oz, round(mpp, 1)
        if self.drawn == key:
            return
        self.drawn = key
        if self._using_hosted_lines():
            self._request_lines(self.points, (ox, oz, mpp))
        else:
            self._draw(self.engine.lines, self.points, (ox, oz, mpp))

    def _publish_route(self):
        if self.map_feed is None:
            return
        points = self.points
        if points is None or len(points) < 2:
            self.map_feed.publish_route([])
            return
        import shapely

        path = shapely.LineString(points[:, (0, 2, 1)])
        tolerance = 0.75
        detail = shapely.get_coordinates(shapely.simplify(path, tolerance), include_z=True)
        while len(detail) > 1801:
            tolerance *= 2
            detail = shapely.get_coordinates(shapely.simplify(path, tolerance), include_z=True)
        if not self.map_feed.publish_route(detail.tolist()):
            raise RuntimeError("could not publish bounded route geometry")

    def _using_hosted_lines(self):
        return self._line_thread is not None and self.engine._desktop_ran

    @staticmethod
    def _draw(lines, points, key):
        if points is None or len(points) < 2:
            return
        ox, oz, mpp = key
        p = points - (ox, 0, oz)
        lines.set(CASING, p[:-1], p[1:], INK, 7)
        lines.set(ROUTE, p[:-1], p[1:], BLUE, 4)
        mark = np.array([[1, 0, 1], [1, 0, -1]]) * mpp * 5
        lines.set(MARK, p[-1] - mark, p[-1] + mark, BLUE, 4)

    def _request_lines(self, points, key):
        if self._line_failure is not None:
            raise RuntimeError("could not publish navigation lines") from self._line_failure
        self._line_request = (points, key)
        self._line_wake.set()

    def _publish_lines(self):
        from manifoldx.lines import Lines

        published = None
        try:
            while True:
                self._line_wake.wait()
                self._line_wake.clear()
                if self._line_stop:
                    return
                request = self._line_request
                if request is published:
                    continue
                points, key = request
                lines = Lines()
                if points is not None:
                    self._draw(lines, points, key)
                layers = [(name, (1.0, 1.0), rows.tolist()) for name, rows in lines.layers.items()]
                if request is self._line_request:
                    origin = None if key is None else key[:2]
                    self._line_graphics.publish_lines(lines.visible, lines.bias, lines.feather, layers, origin)
                    published = request
        except Exception as error:
            self._line_failure = error

    def hide(self):
        if self.drawn is not None:
            if self.map_feed is not None:
                self.drawn = None
                return
            if self._using_hosted_lines():
                self._request_lines(None, None)
            else:
                for key in (CASING, ROUTE, MARK):
                    self.engine.lines.remove(key)
            self.drawn = None

    def _cancel_request(self):
        self._revision += 1
        if self.job is not None:
            self.cancelled.set()
            self.job[1].cancel()
        self.job = self.cancelled = None

    def clear(self):
        with self._jobs_lock:
            self._cancel_request()
            self.points = self.destination = self.destination_id = None
            self.status = "idle"
            self.hide()
            self._publish_route()

    def state(self):
        return {"status": self.status, "destination": self.destination,
                "destination_id": self.destination_id,
                "segments": 0 if self.points is None else max(0, len(self.points) - 1),
                "visible": self.drawn is not None}

    def close(self):
        if self._using_hosted_lines():
            self.drawn = None
        if self._line_thread is not None:
            self._line_stop = True
            self._line_wake.set()
            self._line_thread.join()
            self._line_thread = None
        self.clear()
        self.worker.shutdown(wait=True, cancel_futures=True)
