"""Read the streaming graph for the HUD and maps, independently of contact and mesh queues."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import pairwise
from threading import Lock

import numpy as np

from contravia import mapview, ui
from contravia.hud import MINIMAP_CAR, MINIMAP_SPAN

EMPTY_MAP = '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240"><circle cx="120" cy="120" r="120" fill="#222b29"/></svg>'


def road_name(roads, point, heading):
    """Match the car to a road before reading its name, including unnamed roads."""
    best = (math.inf, "")
    for name, width, points in roads:
        delta = np.diff(points, axis=0)
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
        tangent = delta / length[:, None]
        along = np.clip(np.sum((point - points[:-1]) * tangent, axis=1), 0, length)
        distance = np.linalg.norm(points[:-1] + tangent * along[:, None] - point, axis=1)
        # Through a junction the tangent distinguishes the continuing road from a crossing road.
        score = distance + 8 * (1 - np.abs(tangent @ heading))
        score[distance > width / 2 + 1.5] = np.inf
        index = score.argmin()
        if score[index] < best[0]:
            best = (score[index], name)
    return best[1]


def minimap_svg(roads, point, heading, height, route, destination):
    """Draw the graph in the same car-relative projection as the HUD's compass and place icons."""
    metres = height * MINIMAP_SPAN
    centre = point + heading * (MINIMAP_CAR * metres)
    right = (-heading[1], heading[0])

    def project(points):
        offset = (np.asarray(points) - centre) * (120 / metres)
        return np.column_stack((120 + offset @ right, 120 - offset @ heading))

    def line(points, colour, width):
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in project(points))
        return f'<polyline points="{coords}" stroke="{colour}" stroke-width="{width:.1f}"/>'

    ink = [line(points, "#999782", max(1.0, min(5.0, width * 120 / metres)))
           for _, width, points in roads]
    if route is not None:
        projected = project(route)
        inside = np.max(np.abs(projected - 120), axis=1) < 150
        for i in np.flatnonzero(inside[:-1] | inside[1:]):
            a, b = projected[i:i + 2]
            ink.append(f'<path d="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}" stroke="#38baff" stroke-width="4"/>')
    if destination is not None:
        (x, y), = project([destination])
        ink.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#38baff"/>')
    return (EMPTY_MAP[:-6] + '<defs><clipPath id="disc"><circle cx="120" cy="120" r="120"/></clipPath></defs>'
            '<g fill="none" stroke-linecap="round" clip-path="url(#disc)">' + "".join(ink) + '</g></svg>')


def map_pixel(cam, x, z, width):
    """Project a ground point onto the same perspective view as the streamed map."""
    tilt = math.radians(mapview.PITCH_DEG)
    dx, dz = x - cam.x, z - cam.z
    along = -math.sin(cam.yaw) * dx - math.cos(cam.yaw) * dz
    depth = cam.h / math.sin(tilt) + along * math.cos(tilt)
    if depth <= 0:
        return None
    scale = ui.DESIGN_H / (2 * math.tan(math.radians(mapview.FOV_DEG / 2)) * depth)
    right = math.cos(cam.yaw) * dx - math.sin(cam.yaw) * dz
    return width / 2 + right * scale, ui.DESIGN_H / 2 - along * math.sin(tilt) * scale


def visible_labels(cam, width, names, anchors):
    """Project cached map anchors and choose the closest non-overlapping labels."""
    tilt = math.radians(mapview.PITCH_DEG)
    dx, dz = (anchors - (cam.x, cam.z)).T
    sine, cosine = math.sin(cam.yaw), math.cos(cam.yaw)
    along = -sine * dx - cosine * dz
    depth = cam.h / math.sin(tilt) + along * math.cos(tilt)
    scale = ui.DESIGN_H / (2 * math.tan(math.radians(mapview.FOV_DEG / 2)) * np.maximum(depth, 1))
    x = width / 2 + (cosine * dx - sine * dz) * scale
    y = ui.DESIGN_H / 2 - along * math.sin(tilt) * scale
    visible = np.flatnonzero((depth > 0) & (x > 25) & (x < width - 80) & (y > 70) & (y < ui.DESIGN_H - 70))
    order = np.argsort((x[visible] - width / 2)**2 + (y[visible] - ui.DESIGN_H / 2)**2)
    labels, shown = [], set()
    for i in visible[order]:
        name, px, py = names[i], round(x[i]), round(y[i])
        span = max(85, 8 * len(name))
        if name in shown or px + span > width:
            continue
        if any(abs(px - xx) < max(span, 8 * len(other)) and abs(py - yy) < 24 for other, xx, yy in labels):
            continue
        labels.append((name, px, py))
        shown.add(name)
        if len(labels) == 10:
            break
    return labels


class StreetDisplay:
    """One bounded job at a time, with road samples cached by world tile."""

    def __init__(self, graph):
        self.graph = graph
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="street-display")
        self.roads = lru_cache(maxsize=24)(self._roads)
        self.job = self.key = None
        self._request_lock = Lock()

    def _roads(self, a, b, side):
        if self.graph is None:
            return []
        bounds = (a - 1) * side, (b - 1) * side, (a + 2) * side, (b + 2) * side
        roads = []
        for ref in self.graph.query(bounds):
            profile = self.graph.profile(ref)
            name = profile["osm"].get("name", "").strip()
            alignment = self.graph.alignment(ref)
            for lo, hi in alignment.spans(bounds):
                points, _ = alignment.sample(alignment.stations(4, lo, hi))
                if len(points) > 1:
                    roads.append((name, profile["width_m"], np.asarray(points)))
        return roads

    def request(self, key, work, *args):
        """Return a finished result and schedule the newest view when the worker is available."""
        with self._request_lock:
            result = None
            if self.job is not None and self.job.done():
                result, self.job = (self.key, self.job.result()), None
            if self.job is None and key != self.key:
                self.key = key
                self.job = self.worker.submit(work, *args)
            return result

    def driving(self, x, z, yaw, height, route, destination):
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        point = np.array([x, z])
        side = 256
        roads = self.roads(math.floor(x / side), math.floor(z / side), side)
        name = road_name(roads, point, heading)
        reach = height * MINIMAP_SPAN * 1.6
        visible = [r for r in roads if np.any(np.max(np.abs(r[2] - point), axis=1) < reach)]
        return name, minimap_svg(visible, point, heading, height, route, destination)

    def driving_geometry(self, x, z, yaw, route):
        """Prepare bounded world-space strokes for the frame policy's moving minimap."""
        import shapely

        side = 256
        roads = self.roads(math.floor(x / side), math.floor(z / side), side)
        point = np.array([x, z])
        heading = np.array([math.cos(yaw), math.sin(yaw)])
        name = road_name(roads, point, heading)
        nearby = []
        for _, width, points in roads:
            distance = np.min(np.max(np.abs(points - point), axis=1))
            nearby.append((distance, width, points))
        strokes = []
        for _, width, points in sorted(nearby, key=lambda row: (row[0] // 90, -row[1], row[0])):
            simplified = shapely.get_coordinates(shapely.simplify(shapely.LineString(points), 1.4))
            priority = 2 if width >= 8.0 else 1
            strokes.extend((*a, *b, priority) for a, b in pairwise(simplified))
            if len(strokes) >= 1800:
                break
        navigation = []
        if route is not None and len(route) > 1:
            path = shapely.get_coordinates(shapely.simplify(shapely.LineString(route), 1.7))
            near = np.max(np.abs(path - point), axis=1) < 850
            for i in np.flatnonzero(near[:-1] | near[1:])[:1800]:
                navigation.append((*path[i], *path[i + 1], 0))
        return name, strokes[:1800], navigation

    def anchors(self, a, b, side):
        """Cache several label anchors on long roads so their names survive zooming in."""
        names, anchors = [], []
        for name, _, points in self.roads(a, b, side):
            if name:
                samples = points[len(points) % 12 // 2::12]
                names.extend([name] * len(samples))
                anchors.extend(samples)
        return names, np.asarray(anchors).reshape(-1, 2)

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.roads.cache_clear()
