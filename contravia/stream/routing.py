"""Route over the streamed graph's signed streets and resolved turns on demand."""

from collections import defaultdict
from functools import cached_property, lru_cache
from heapq import heappop, heappush
from itertools import count, pairwise
from math import dist

import numpy as np

from contravia.stream.road_validation import fits_posted_limits, fleet_envelopes, stock_car

DENIED = {"no", "private", "destination", "customers", "delivery", "permit", "agricultural", "forestry"}
BARRIERS = {"block", "bollard", "bus_trap", "cycle_barrier", "jersey_barrier", "wall"}
SEARCH_LIMIT = 150_000
NODE_SNAP = 0.05  # metres, for a destination placed at a junction mouth


class SearchLimit(Exception):
    """The route search exhausted its budget."""


def _access(tags, vehicle_class):
    modes = ("bus", "psv") if vehicle_class == "bus" else (vehicle_class,)
    return next((tags[key] for key in (*modes, "motor_vehicle", "vehicle", "access") if key in tags), None)


def _allows_node(node, vehicle_class="motorcar"):
    tags = node.get("osm", {})
    access = _access(tags, vehicle_class)
    if access is not None:
        return access not in DENIED
    return tags.get("barrier") not in BARRIERS


def _allows_profile(profile, vehicle_class):
    if vehicle_class == "motorcar":
        return profile.get("general_access", True)
    return _access(profile["osm"], vehicle_class) not in DENIED


def _excepted(rule, vehicle_class):
    tags = rule["source"]["tags"]
    exceptions = {mode.strip() for mode in tags.get("except", "").split(";")}
    return vehicle_class == "bus" and bool(exceptions & {"psv", "bus"})


class Router:
    """Search locally from two snapped positions, preserving the incoming signed edge at each junction."""

    def __init__(self, graph, vehicle_class="motorcar"):
        self.graph = graph
        self.vehicle_class = vehicle_class
        if vehicle_class != "motorcar":
            if vehicle_class not in getattr(graph, "vehicle_classes", ()):
                raise ValueError(f"{vehicle_class!r} eligibility is absent from the street pack")
            self.envelope = fleet_envelopes()[vehicle_class]
        else:
            self.envelope = stock_car()

    @cached_property
    def rules(self):
        """Index rule references lazily and retain the original unresolved diagnostics in the graph."""
        index = defaultdict(lambda: (set(), set()))
        for rule in self.graph.turn_rules:
            if rule["status"] == "resolved" and not _excepted(rule, self.vehicle_class):
                forbid, only = index[rule["via"], rule["arrival"]]
                (only if rule["effect"] == "only" else forbid).add(rule["departure"])
        return dict(index)

    @cached_property
    def path_rules(self):
        starts = defaultdict(list)
        for rule in self.graph.turn_rules:
            if rule["status"] == "path" and not _excepted(rule, self.vehicle_class):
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
        if _allows_profile(profile, self.vehicle_class) and fits_posted_limits(profile["osm"], self.envelope):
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

    def _nearest(self, point, *, through_only=False, preserve_anchor=False):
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
                if not directions and not preserve_anchor:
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
                        best = (ds[i], ref, directions, station, alignment.length)
            if len(best) > 1:
                return best[1:]
        return None

    def spawn_near(self, point):
        """Find a public surface road near the default spawn and face a permitted direction."""
        snap = self._nearest(point, through_only=True)
        if snap is None:
            return None
        _, directions, station, _ = snap
        ref = directions[0]
        points, tangents = self.graph.alignment(ref).sample([station])
        return points[0], tangents[0] * (1 if ref > 0 else -1)

    def _snap(self, point, arrival):
        snap = self._nearest(point, preserve_anchor=True)
        if snap is None:
            return {}
        ref, directions, station, length = snap
        if min(station, length - station) <= NODE_SNAP:
            node_id = self._node(ref, station > length / 2)
            node = self.graph.nodes[node_id]
            if _allows_node(node, self.vehicle_class) and fits_posted_limits(node.get("osm", {}), self.envelope):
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
        """Return permitted signed exits without imposing an arrival lane."""
        return sorted({ref for ref, _ in self._steps(incoming)})

    def _steps(self, incoming, lane=None):
        node_id = self._node(incoming, True)
        node = self.graph.nodes[node_id]
        if (not _allows_node(node, self.vehicle_class)
                or not fits_posted_limits(node.get("osm", {}), self.envelope)):
            return
        junction = node.get("junction")
        if junction is not None:
            choices = set()
            for move in self._junction_movements(junction):
                if move[0] != incoming or (len(move) >= 7 and move[6] is not None):
                    continue
                if lane is not None and move[1] != lane:
                    continue
                out = move[2]
                internal = "compound_owner" in node and "compound_owner" in self.graph.edge(out)
                choices.add((out, move[3] if internal else None))
            yield from sorted(choices)
            return
        if getattr(self.graph, "road_rules", 0):
            return
        forbid, only = self.rules.get((node_id, incoming), ((), ()))
        for ref in node["mouths"]:
            if ref not in forbid and (not only or ref in only) and ref in self._directions(abs(ref)):
                yield ref, None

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
        last_lane = None

        def partial(ref, snap, from_start):
            station, length = snap[ref]
            return station if (ref > 0) == from_start else length - station

        def push(ref, active, lane, cost, parent):
            state = (ref, active, lane)
            if cost < costs.get(state, float("inf")):
                costs[state], previous[state] = cost, parent
                node = self.graph.nodes[self._node(ref, True)]
                heappush(frontier, (cost + dist(node["xz"], destination), next(serial), cost, state))

        for ref in starts:
            if ref in ends:
                delta = (ends[ref][0] - starts[ref][0]) * (1 if ref > 0 else -1)
                if 0 <= delta < best:
                    best, last = delta, ref
            push(ref, self._advance((), ref), None, partial(ref, starts, False), None)

        visited = 0
        while frontier:
            estimate, _, cost, state = heappop(frontier)
            ref, active, lane = state
            if estimate >= best or cancelled():
                break
            if cost != costs[state]:
                continue
            visited += 1
            if visited > SEARCH_LIMIT:
                raise SearchLimit
            for outgoing, next_lane in self._steps(ref, lane):
                continuation = self._advance(active, outgoing)
                if continuation is None:
                    continue
                if outgoing in ends:
                    total = cost + partial(outgoing, ends, True)
                    if total < best:
                        best, finish, last, last_lane = total, state, outgoing, next_lane
                push(outgoing, continuation, next_lane, cost + edge_length(abs(outgoing)), state)

        if last is None or cancelled():
            return None
        refs, lanes = [last], [last_lane]
        while finish is not None:
            refs.append(finish[0])
            lanes.append(finish[2])
            finish = previous[finish]
        refs.reverse()
        lanes.reverse()
        return self._sample_route(refs, starts[refs[0]][0], ends[refs[-1]][0], height, cancelled, lanes)

    def _junction_movements(self, junction):
        if self.vehicle_class == "motorcar":
            return junction["movements"]
        return junction.get("vehicle_movements", {}).get(self.vehicle_class, ())

    def _joins(self, refs, start, end, lanes):
        """Read the selected physical movement and the cut station on each leg."""
        joins = []
        lane = None
        for i, (arrival, departure) in enumerate(pairwise(refs)):
            node = self.graph.nodes[self._node(arrival, True)]
            junction = node.get("junction")
            if not junction:
                joins.append(None)
                lane = None
                continue
            candidates = [move for move in self._junction_movements(junction)
                          if move[0] == arrival and move[2] == departure
                          and (len(move) < 7 or move[6] is None)
                          and (lanes[i] is None or move[1] == lanes[i])
                          and (lanes[i + 1] is None or move[3] == lanes[i + 1])]
            mouths = {ref: station for ref, _, station, *_ in junction["mouths"]}
            a, b = mouths.get(-arrival), mouths.get(departure)
            if (not candidates or a is None or b is None
                    or (i == 0 and (a - start) * arrival < 0)
                    or (i == len(refs) - 2 and (end - b) * departure < 0)):
                joins.append(None)
                lane = None
                continue
            move = min(candidates, key=lambda row: (lane is not None and row[1] != lane, row[1], row[3]))
            lane = move[3]
            joins.append((a, b, np.asarray(move[4])))
        return [None, *joins, None]

    def _sample_route(self, refs, start, end, height, cancelled, lanes):
        joins = (self._joins(refs, start, end, lanes) if getattr(self.graph, "road_rules", 0)
                 else [None] * (len(refs) + 1))
        sections = []
        for i, (ref, incoming, outgoing) in enumerate(zip(refs, joins, joins[1:])):
            if cancelled():
                return None
            alignment = self.graph.alignment(ref)
            a = incoming[1] if incoming else start if i == 0 else (0 if ref > 0 else alignment.length)
            b = outgoing[0] if outgoing else end if i == len(refs) - 1 else (alignment.length if ref > 0 else 0)
            stations = np.asarray(alignment.stations(8, min(a, b), max(a, b)))
            if ref < 0:
                stations = stations[::-1]
            points, tangents = alignment.sample(stations)
            normal = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
            offset_a = (incoming[2][-1] - points[0]) @ normal[0] if incoming else 0
            offset_b = (outgoing[2][0] - points[-1]) @ normal[-1] if outgoing else 0
            if a != b:
                t = (stations - a) / (b - a)
                blend = t**2 * (3 - 2 * t)
                points += (offset_a + (offset_b - offset_a) * blend)[:, None] * normal
            if height is not None:
                points = np.column_stack((points[:, 0], height(ref, stations, points), points[:, 1]))
            sections.append(points)
            if outgoing:
                _, station, controls = outgoing
                count = max(3, int(np.ceil(np.linalg.norm(np.diff(controls, axis=0), axis=1).sum())))
                t = np.linspace(0, 1, count)[:, None]
                u = 1 - t
                xz = u**3 * controls[0] + 3 * t * u**2 * controls[1] + 3 * t**2 * u * controls[2] + t**3 * controls[3]
                if height is not None:
                    y = height(refs[i + 1], np.asarray([station]), controls[-1:])[0]
                    xz = np.column_stack((xz[:, 0], np.linspace(points[-1, 1], y, count), xz[:, 1]))
                sections.append(xz)
        return np.concatenate(sections)
