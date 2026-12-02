"""Route over the streamed graph's signed streets and resolved turns on demand."""

from collections import defaultdict
from functools import cached_property, lru_cache
from heapq import heappop, heappush
from itertools import count, pairwise
from math import dist

import numpy as np

DENIED = {"no", "private", "destination", "customers", "delivery", "permit", "agricultural", "forestry"}
BARRIERS = {"block", "bollard", "bus_trap", "cycle_barrier", "jersey_barrier", "wall"}
SEARCH_LIMIT = 150_000
NODE_SNAP = 0.05  # metres, for a destination placed at a junction mouth


class SearchLimit(Exception):
    """The route search exhausted its budget."""


def _allows_node(node):
    tags = node.get("osm", {})
    access = next((tags[k] for k in ("motorcar", "motor_vehicle", "vehicle", "access") if k in tags), None)
    if access is not None:
        return access not in DENIED
    return tags.get("barrier") not in BARRIERS


class Router:
    """Search locally from two snapped positions, preserving the incoming signed edge at each junction."""

    def __init__(self, graph):
        self.graph = graph

    @cached_property
    def rules(self):
        """Index rule references lazily and retain the original unresolved diagnostics in the graph."""
        index = defaultdict(lambda: (set(), set()))
        for rule in self.graph.turn_rules:
            if rule["status"] == "resolved":
                forbid, only = index[rule["via"], rule["arrival"]]
                (only if rule["effect"] == "only" else forbid).add(rule["departure"])
        return dict(index)

    @cached_property
    def path_rules(self):
        starts = defaultdict(list)
        for rule in self.graph.turn_rules:
            if rule["status"] == "path":
                paths = defaultdict(list)
                for path in rule["paths"]:
                    paths[path[0]].append(tuple(path[1:]))
                for ref, tails in paths.items():
                    starts[ref].append((rule["effect"], tuple(tails)))
        return dict(starts)

    def _advance(self, active, ref):
        next_active = []
        for effect, tails in active:
            matches = tuple(tail[1:] for tail in tails if tail[0] == ref)
            if effect == "forbid":
                if () in matches:
                    return None
            elif not matches:
                return None
            elif () in matches:
                continue
            if matches:
                next_active.append((effect, matches))
        return tuple(sorted(set(next_active + self.path_rules.get(ref, []))))

    def _directions(self, ref):
        profile = self.graph.profile(ref)
        if profile["general_access"]:
            if profile["forward"]:
                yield ref
            if profile["backward"]:
                yield -ref

    def _node(self, ref, arrival):
        return self.graph.edge(ref)["b" if (ref > 0) == arrival else "a"]

    def _length(self, ref):
        edge = self.graph.edge(ref)
        nodes = self.graph.nodes
        points = [nodes[edge["a"]]["xz"], *edge["knots"], nodes[edge["b"]]["xz"]]
        return sum(dist(a, b) for a, b in pairwise(points))

    def _nearest(self, point, *, through_only=False):
        x, z = point
        for radius in (25, 100, 400, 1600):
            best = (float(radius),)
            bounds = x - radius, z - radius, x + radius, z + radius
            for ref in self.graph.query(bounds, 0):
                if through_only:
                    profile = self.graph.profile(ref)
                    if profile["osm"]["highway"] == "service" or profile["structure"] != "none":
                        continue
                directions = tuple(self._directions(ref))
                if not directions:
                    continue
                alignment = self.graph.alignment(ref)
                for lo, hi in alignment.spans(bounds):
                    ss = np.asarray(alignment.stations(4, lo, hi))
                    if len(ss) < 2:
                        continue
                    points, _ = alignment.sample(ss)
                    delta = np.diff(points, axis=0)
                    u = np.einsum("ij,ij->i", delta, np.asarray(point) - points[:-1])
                    u /= np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-12)
                    u = np.clip(u, 0, 1)
                    ds = np.linalg.norm(points[:-1] + u[:, None] * delta - point, axis=1)
                    i = int(ds.argmin())
                    if ds[i] < best[0]:
                        station = ss[i] + u[i] * (ss[i + 1] - ss[i])
                        best = (ds[i], directions, station, alignment.length)
            if len(best) > 1:
                return best[1:]
        return None

    def spawn_near(self, point):
        """Find a public surface road near the default spawn and face a permitted direction."""
        snap = self._nearest(point, through_only=True)
        if snap is None:
            return None
        directions, station, _ = snap
        ref = directions[0]
        points, tangents = self.graph.alignment(ref).sample([station])
        return points[0], tangents[0] * (1 if ref > 0 else -1)

    def _snap(self, point, arrival):
        snap = self._nearest(point)
        if snap is None:
            return {}
        directions, station, length = snap
        if min(station, length - station) <= NODE_SNAP:
            ref = abs(directions[0])
            node_id = self._node(ref, station > length / 2)
            node = self.graph.nodes[node_id]
            if _allows_node(node):
                return self._snap_node(node, arrival)
        return {ref: (station, length) for ref in directions}

    def _snap_node(self, node, arrival):
        snaps = {}
        for outward in node["mouths"]:
            ref = -outward if arrival else outward
            if ref in self._directions(abs(ref)):
                length = self.graph.alignment(ref).length
                snaps[ref] = (0 if outward > 0 else length, length)
        return snaps

    def _outgoing(self, incoming):
        node_id = self._node(incoming, True)
        node = self.graph.nodes[node_id]
        if not _allows_node(node):
            return
        junction = node.get("junction")
        if junction is not None:
            yield from sorted({move[2] for move in junction["movements"]
                               if move[0] == incoming and (len(move) < 7 or move[6] is None)})
            return
        if getattr(self.graph, "road_rules", 0):
            return
        forbid, only = self.rules.get((node_id, incoming), ((), ()))
        for ref in node["mouths"]:
            if ref not in forbid and (not only or ref in only) and ref in self._directions(abs(ref)):
                yield ref

    def route(self, start, end, cancelled=lambda: False, *, height=None):
        """Sample a public motor route in XZ, or in XYZ with the supplied edge height sampler."""
        starts, ends = self._snap(start, arrival=False), self._snap(end, arrival=True)
        if not starts or not ends or cancelled():
            return None
        end_ref, (end_station, _) = next(iter(ends.items()))
        destination, _ = self.graph.alignment(end_ref).sample([end_station])
        destination = destination[0]
        edge_length = lru_cache(maxsize=8192)(self._length)
        frontier, costs, previous = [], {}, {}
        serial = count()
        best, finish, last = float("inf"), None, None

        def partial(ref, snap, from_start):
            station, length = snap[ref]
            return station if (ref > 0) == from_start else length - station

        def push(ref, active, cost, parent):
            state = (ref, active)
            if cost < costs.get(state, float("inf")):
                costs[state], previous[state] = cost, parent
                node = self.graph.nodes[self._node(ref, True)]
                heappush(frontier, (cost + dist(node["xz"], destination), next(serial), cost, state))

        for ref in starts:
            if ref in ends:
                delta = (ends[ref][0] - starts[ref][0]) * (1 if ref > 0 else -1)
                if 0 <= delta < best:
                    best, last = delta, ref
            push(ref, self._advance((), ref), partial(ref, starts, False), None)

        visited = 0
        while frontier:
            estimate, _, cost, state = heappop(frontier)
            ref, active = state
            if estimate >= best or cancelled():
                break
            if cost != costs[state]:
                continue
            visited += 1
            if visited > SEARCH_LIMIT:
                raise SearchLimit
            for outgoing in self._outgoing(ref):
                continuation = self._advance(active, outgoing)
                if continuation is None:
                    continue
                if outgoing in ends:
                    total = cost + partial(outgoing, ends, True)
                    if total < best:
                        best, finish, last = total, state, outgoing
                push(outgoing, continuation, cost + edge_length(abs(outgoing)), state)

        if last is None or cancelled():
            return None
        refs = [last]
        while finish is not None:
            refs.append(finish[0])
            finish = previous[finish]
        refs.reverse()
        sections = []
        for i, ref in enumerate(refs):
            if cancelled():
                return None
            alignment = self.graph.alignment(ref)
            a = starts[ref][0] if i == 0 else (0 if ref > 0 else alignment.length)
            b = ends[ref][0] if i == len(refs) - 1 else (alignment.length if ref > 0 else 0)
            stations = np.asarray(alignment.stations(8, min(a, b), max(a, b)))
            points, _ = alignment.sample(stations)
            if height is not None:
                points = np.column_stack((points[:, 0], height(ref, stations, points), points[:, 1]))
            sections.append(points if ref > 0 else points[::-1])
        return np.concatenate(sections)
