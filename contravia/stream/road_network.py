"""Resolve junction footprints before the streaming reader opens the road pack."""

from collections import Counter, defaultdict
from math import atan2, ceil, cos, dist, floor, pi, tan

import numpy as np
import shapely

from contravia.stream.road_transition import build_taper, taper_plan
from contravia.stream.road_validation import check_movement, fits_posted_limits, fleet_envelopes, stock_car
from contravia.stream.routing import _allows_node, _allows_profile, _excepted
from contravia.stream.street_section import REACH, SURFACE_STEP, lane_offsets, packed_section
from contravia.street_alignment import Alignment

RULES_VERSION = 5
READABLE_RULES = (1, 2, 3, 4, RULES_VERSION)
EPS = 1e-6
THROUGH_ANGLE = pi / 6
MAX_COMPOUND_NODES = 8
MAX_COMPOUND_SPAN = 64.0


def _mouths(node, edges, profiles, nodes):
    mouths = []
    for ref in node["mouths"]:
        edge = edges[abs(ref) - 1]
        profile = profiles[edge["profile"]]
        curve = Alignment([nodes[edge["a"]]["xz"], *edge["knots"], nodes[edge["b"]]["xz"]])
        if curve.length <= EPS:
            continue
        _, tangent = curve.sample([0 if ref > 0 else curve.length])
        outward = tangent[0] if ref > 0 else -tangent[0]
        angle = atan2(outward[1], outward[0])
        bands, _ = packed_section(profile)
        mouths.append((angle, ref, curve, bands, profile))
    return sorted(mouths, key=lambda mouth: mouth[:2])


def resolve_junction(node, edges, profiles, nodes, rules=None, vehicle=None, *, demands=None):
    """Resolve geometry and retry tight turns without losing a valid movement."""
    result = _resolve_junction(node, edges, profiles, nodes, rules, vehicle, demands=demands)
    if result is None or vehicle is None:
        return result
    two_arms = len(result["mouths"]) == 2
    reasons = {"steering_radius", "unproven_steering_radius"}
    if two_arms:
        # An anchored bend or section change may need more room than
        # the corner cut alone reserves.
        reasons.update(("swept_footprint", "unproven_swept_footprint"))
    if not any(move[6] in reasons for move in result["movements"]):
        return result
    if any(profiles[edges[abs(ref) - 1]["profile"]]["structure"] != "none" for ref in node["mouths"]):
        return result

    def allowed(junction):
        return {tuple(move[:4]) for move in junction["movements"] if move[6] is None}

    original = allowed(result)
    for extra in (2.0, 4.0):
        trial_demands = {} if demands is not None else None
        trial = _resolve_junction(node, edges, profiles, nodes, rules, vehicle, extra=extra, demands=trial_demands)
        recovered = allowed(trial)
        if original < recovered:
            trial["extra_reserve_m"] = extra
            result, original = trial, recovered
            if demands is not None:
                demands.update(trial_demands)
            if not two_arms or len(recovered) == len(trial["movements"]):
                break
    return result


def _resolve_junction(node, edges, profiles, nodes, rules, vehicle, *, extra=0.0, shared_clearance=None,
                      demands=None, ring_retry=False):
    """Return ordered mouths and footprint triangles with mouth-height references."""
    if len(node["mouths"]) < 2:
        return None
    mouths = _mouths(node, edges, profiles, nodes)
    center = node["xz"]
    ends, triangles, lane_ends, extensions, axes = [], [], {}, [], []
    if len(mouths) < 2:
        return None
    plan = taper_plan(node, mouths)
    for i, (angle, ref, curve, bands, profile) in enumerate(mouths):
        before = (angle - mouths[i - 1][0]) % (2 * pi)
        after = (mouths[(i + 1) % len(mouths)][0] - angle) % (2 * pi)
        width = max(abs(bands[0].left), bands[-1].right)
        gap = max(0.35, min(pi / 2, before, after))
        reserve = width / tan(gap / 2)
        arm_extra = 0 if ring_retry and _is_ring(profile) else extra
        if vehicle is not None and (len(mouths) > 2 or arm_extra) and profile["structure"] == "none":
            reserve = max(reserve, vehicle.minimum_radius + vehicle.front + arm_extra)
        if plan is not None:
            reserve = max(reserve, plan[0][i])
        cap = curve.length * 0.30
        if arm_extra:
            # Keep a real road section between the mouths, even when both
            # junctions take their longest permitted reservation.
            cap = max(cap, (curve.length - 2) * 0.40)
        cut = min(cap, REACH, reserve)
        station = cut if ref > 0 else curve.length - cut
        positions, tangents = curve.sample([station])
        position, tangent = positions[0], tangents[0]
        normal = np.array([-tangent[1], tangent[0]])
        if plan is not None:
            travel = (-1 if i == 0 else 1) * (1 if ref > 0 else -1)
            axes.append((position, tangent * travel))
        left = (position + normal * bands[0].left).tolist()
        right = (position + normal * bands[-1].right).tolist()
        if ref < 0:
            left, right = right, left
        ends.append((ref, cut, station, curve.length, left, right))
        if demands is not None:
            demands[ref] = reserve
        if vehicle is not None and shared_clearance is None:
            span = min(vehicle.front, curve.length - cut)
            delta = tangent * span * (1 if ref > 0 else -1)
            extensions.append([left, right, right + delta, left + delta])
        lane_ends[ref] = _lane_ends(ref, profile, position, tangent, normal)
        triangles.append((ref, ((center, 0), (left, ref), (right, ref))))

    opposite = set()
    for i, previous in enumerate(ends):
        angle, ref, _, _, profile = mouths[i]
        if profile["structure"] != "none":
            continue
        for j in range(i + 1, len(ends)):
            other_angle, other_ref, _, _, other = mouths[j]
            if (other["structure"] != "none" or profile["layer"] != other["layer"]
                    or cos(angle - other_angle) > -cos(THROUGH_ANGLE)):
                continue
            # A through band keeps the full edges of both mouths. The two
            # triangles model its full trapezoid even at an oblique tee.
            _, _, _, _, left, right = previous
            _, _, _, _, far_left, far_right = ends[j]
            triangles.extend((
                (ref, ((left, ref), (right, ref), (far_left, other_ref))),
                (ref, ((left, ref), (far_left, other_ref), (far_right, other_ref))),
            ))
            opposite.add((i, j))

    for i, previous in enumerate(ends):
        j = (i + 1) % len(ends)
        gap = (mouths[j][0] - mouths[i][0]) % (2 * pi)
        if tuple(sorted((i, j))) in opposite:
            continue
        if EPS < gap and (len(ends) == 2 or gap <= 1.25 * pi):
            ref, other = previous[0], ends[j][0]
            triangles.append((ref, ((center, 0), (previous[-1], ref), (ends[j][-2], other))))

    transition = None
    if plan is not None:
        taper = build_taper(plan, mouths, ends, axes)
        if taper is not None:
            triangles, transition = taper
    polygons = shapely.polygons([[point for point, _ in corners] for _, corners in triangles])
    area = shapely.orient_polygons(shapely.union_all(polygons[shapely.area(polygons) > EPS]))
    boundaries = _rings(area)
    clearance = area
    if shared_clearance is not None:
        clearance = shared_clearance
    elif extensions:
        clearance = shapely.union_all([area, *shapely.polygons(extensions)]).buffer(0.001)
        shapely.prepare(clearance)
    movements = _movements(node, mouths, lane_ends, rules or {}, clearance, vehicle,
                           retry_tangents=bool(extra))
    result = {"mouths": ends, "triangles": triangles, "boundaries": boundaries, "movements": movements}
    if transition is not None:
        result["transition"] = transition
    return result


def _lane_ends(ref, profile, position, tangent, normal):
    direction_sign = 1 if ref > 0 else -1
    lanes = profile.get("lanes")
    if lanes is None:
        lanes = lane_offsets(profile)
    return [(direction * direction_sign, i, position + normal * offset, tangent * direction, width)
            for direction, i, offset, width in lanes]


def _rings(area):
    return [[ring.coords[:] for ring in [polygon.exterior, *polygon.interiors]]
            for polygon in shapely.get_parts(area) if polygon.geom_type == "Polygon"]


def _inside_first(lanes, ref):
    return sorted(lanes, key=lambda lane: lane[1], reverse=ref < 0)


def _turn_tags(profile, ref, lanes):
    tags = profile["osm"]
    values = tags.get("turn:lanes:forward" if ref > 0 else "turn:lanes:backward")
    if values is None and not (profile["lanes_forward"] and profile["lanes_backward"]):
        values = tags.get("turn:lanes")
    if values is None or len(values.split("|")) != len(lanes):
        return {}
    # OSM lists lanes from left to right in their direction of travel.
    lane_tags = sorted(lanes, key=lambda lane: lane[1], reverse=ref < 0)
    return {lane[1]: set(value.split(";")) for lane, value in zip(lane_tags, values.split("|"))}


def _turn(before, after):
    angle = atan2(before[0] * after[1] - before[1] * after[0], float(before @ after))
    if abs(angle) < pi / 9:
        return {"through"}
    if abs(angle) > 5 * pi / 6:
        return {"reverse"}
    side = "right" if angle > 0 else "left"
    return {side, f"slight_{side}", f"sharp_{side}", f"merge_to_{side}"}


def _movements(node, mouths, lane_ends, rules, clearance, vehicle, vehicle_class="motorcar", *,
               retry_tangents=False, ring_retry=False):
    if not _allows_node(node, vehicle_class) or not fits_posted_limits(node.get("osm", {}), vehicle):
        return []
    movements = []
    handles = ((1, 1), (1.35, 1.35), (0.75, 0.75))
    if retry_tangents:
        handles += ((1, 1.5), (1.5, 1))
    if ring_retry:
        handles += ((1.58, 0.79), (0.79, 1.58))
    boundary = shapely.boundary(clearance) if vehicle is not None else None
    if boundary is not None:
        shapely.prepare(boundary)
    for _, incoming, _, _, profile in mouths:
        if not _allows_profile(profile, vehicle_class) or not fits_posted_limits(profile["osm"], vehicle):
            continue
        arrivals = _inside_first([lane for lane in lane_ends[incoming] if lane[0] < 0], -incoming)
        turn_tags = _turn_tags(profile, -incoming, arrivals)
        forbid, only = rules.get(-incoming, ((), ()))
        for _, outgoing, _, _, other in mouths:
            if (incoming == outgoing and outgoing not in only) or outgoing in forbid or (only and outgoing not in only):
                continue
            if not _allows_profile(other, vehicle_class) or not fits_posted_limits(other["osm"], vehicle):
                continue
            departures = _inside_first([lane for lane in lane_ends[outgoing] if lane[0] > 0], outgoing)
            if not arrivals or not departures:
                continue
            # Preserve inside-to-outside ordering for parallel movements. Lanes
            # that converge can share a target when the departure is narrower.
            turn = _turn(arrivals[0][3], departures[0][3])
            compatible = [lane for lane in arrivals
                          if turn_tags.get(lane[1], {""}) & (turn | {"", "none"})]
            n = max(len(compatible), len(departures))
            if not compatible:
                continue
            for i in range(n):
                _, a, start, before, start_width = compatible[i * len(compatible) // n]
                _, b, finish, after, end_width = departures[i * len(departures) // n]
                handle = float(np.linalg.norm(finish - start)) / 3
                if handle <= EPS:
                    continue
                reason = None
                for entry, exit in handles:
                    controls = [start, start + before * (entry * handle),
                                finish - after * (exit * handle), finish]
                    if vehicle is None:
                        break
                    reason = check_movement(controls, clearance, vehicle, boundary=boundary)
                    if reason is None:
                        break
                movements.append((-incoming, a, outgoing, b, [point.tolist() for point in controls],
                                  min(start_width, end_width), reason))
    return movements


def _footprint_sections(ref, start, end, edges, profiles, nodes):
    """Use the same global station lattice as the rendered carriageway."""
    edge = edges[abs(ref) - 1]
    curve = Alignment([nodes[edge["a"]]["xz"], *edge["knots"], nodes[edge["b"]]["xz"]])
    stations = curve.stations(SURFACE_STEP, start, end)
    if len(stations) < 2:
        return ()
    points, tangents = curve.sample(stations)
    normals = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)
    bands, _ = packed_section(profiles[edge["profile"]])
    flat = []
    for band in bands:
        if not any(band.rise):
            if flat and flat[-1][1] == band.left:
                flat[-1] = (flat[-1][0], band.right)
            else:
                flat.append((band.left, band.right))
    rows = np.arange(len(points) - 1)[:, None] + [0, 1, 1, 0]
    strips = []
    for bounds in flat:
        sides = points[:, None] + normals[:, None] * np.asarray(bounds)[None, :, None]
        strips.extend(shapely.polygons(sides[rows, [0, 0, 1, 1]]))
    return strips


def _flat_junction(node, edges, profiles):
    if node.get("osm", {}).get("barrier"):
        return False
    for ref, *_ in node["junction"]["mouths"]:
        edge = edges[abs(ref) - 1]
        profile = profiles[edge["profile"]]
        tags = profile["osm"]
        # A closed source loop can be an untagged ring. Keep its axis and
        # decisions outside neighboring compounds before expanding a group.
        if (edge["a"] == edge["b"] or profile["layer"] or profile["structure"] != "none"
                or tags.get("junction") in {"roundabout", "circular"}
                or tags.get("median") in {"yes", "raised", "grass"}
                or tags.get("divider") in {"kerb", "grass"}):
            return False
    return True


def _compound_members(nodes, edges, profiles, reservations):
    """Find connected overlaps; keep cycles and oversized groups unchanged."""
    neighbors = defaultdict(list)
    for ref, edge in enumerate(edges, 1):
        a, b = edge["a"], edge["b"]
        if a == b or a not in reservations or b not in reservations:
            continue
        a_cut, length, a_demand = reservations[a].get(ref, (0, 0, 0))
        b_cut, _, b_demand = reservations[b].get(-ref, (0, 0, 0))
        if (not a_cut or not b_cut or length > MAX_COMPOUND_SPAN
                or a_demand + b_demand <= length):
            continue
        if _flat_junction(nodes[a], edges, profiles) and _flat_junction(nodes[b], edges, profiles):
            neighbors[a].append((b, ref))
            neighbors[b].append((a, ref))
    seen = set()
    for root in sorted(neighbors):
        if root in seen:
            continue
        seen.add(root)
        group, inner = [root], set()
        for ident in group:
            for other, ref in neighbors[ident]:
                inner.add(ref)
                if other not in seen:
                    seen.add(other)
                    group.append(other)
        if (len(group) > MAX_COMPOUND_NODES or len(inner) != len(group) - 1
                or any(dist(nodes[a]["xz"], nodes[b]["xz"]) > MAX_COMPOUND_SPAN
                       for i, a in enumerate(group) for b in group[:i])):
            yield group, None
        else:
            yield group, inner


def _compound_surface(group, internal, edges, profiles, nodes, vehicle):
    faces, strips, exterior, links, aprons = [], [], [], [], []
    members = set(group)
    for ident in group:
        junction = nodes[ident]["junction"]
        faces.extend(shapely.Polygon(rings[0], rings[1:]) for rings in junction["boundaries"])
        for ref, _, station, length, *_ in junction["mouths"]:
            edge = edges[abs(ref) - 1]
            other = edge["b" if ref > 0 else "a"]
            if other in members and abs(ref) not in internal:
                return None  # An additional link closes a cycle inside the group.
            far_junction = nodes[other].get("junction") or {}
            far_station = next((row[2] for row in far_junction.get("mouths", ()) if row[0] == -ref),
                               length if ref > 0 else 0)
            if abs(ref) in internal:
                if ref > 0:
                    strips.extend(_footprint_sections(ref, station, far_station, edges, profiles, nodes))
                    links.append((ref, station, far_station, far_station - station))
                continue
            exterior.append((ident, ref))
            # Include the actual rendered interval past the mouth. Rounding
            # outwards preserves the vertices of the uncut rendered ribbon.
            overhang = max(vehicle.front, vehicle.rear)
            if ref > 0:
                start, end = station, min(far_station, ceil((station + overhang) / SURFACE_STEP) * SURFACE_STEP)
            else:
                start, end = max(far_station, floor((station - overhang) / SURFACE_STEP) * SURFACE_STEP), station
            aprons.extend(_footprint_sections(ref, start, end, edges, profiles, nodes))
    if len(exterior) < 2 or not all(p.is_valid for p in (*faces, *strips, *aprons)):
        return None
    surface = shapely.orient_polygons(shapely.union_all([*faces, *strips]))
    clearance = shapely.union_all([surface, *aprons]).buffer(0.001)
    shapely.prepare(clearance)
    return clearance, {"nodes": sorted(group), "external_mouths": sorted(exterior),
                       "internal_links": sorted(links), "boundaries": _rings(surface)}


def _resolve_compounds(nodes, edges, profiles, rules, vehicle, reservations):
    stats = Counter()
    for group, internal in _compound_members(nodes, edges, profiles, reservations):
        if internal is None:
            stats["bounded_or_cyclic"] += 1
            continue
        if not any(move[6] for ident in group for move in nodes[ident]["junction"]["movements"]):
            continue
        surface = _compound_surface(group, internal, edges, profiles, nodes, vehicle)
        if surface is None:
            stats["invalid_surface"] += 1
            continue
        clearance, compound = surface
        changes = {}
        for ident in group:
            node = nodes[ident]
            original = node["junction"]
            trial = _resolve_junction(node, edges, profiles, nodes, rules.get(ident), vehicle,
                                      extra=original.get("extra_reserve_m", 0), shared_clearance=clearance)
            allowed = {tuple(move[:4]) for move in trial["movements"] if move[6] is None}
            if any(move[6] is None and tuple(move[:4]) not in allowed for move in original["movements"]):
                stats["regression"] += 1
                break
            changes[ident] = trial["movements"]
        else:
            owner = min(group)
            nodes[owner]["compound"] = compound
            for ref in internal:
                edges[ref - 1]["compound_owner"] = owner
            for ident, movements in changes.items():
                nodes[ident]["compound_owner"] = owner
                nodes[ident]["junction"]["movements"] = movements
            stats["constructed"] += 1
    return dict(sorted(stats.items()))


def _node_rules(turn_rules, vehicle_class):
    rules = defaultdict(lambda: defaultdict(lambda: (set(), set())))
    for rule in turn_rules:
        if rule["status"] == "resolved" and not _excepted(rule, vehicle_class):
            forbid, only = rules[rule["via"]][rule["arrival"]]
            (only if rule["effect"] == "only" else forbid).add(rule["departure"])
    return rules


def _is_ring(profile):
    return profile["osm"].get("junction") in {"roundabout", "circular"}


def _junction_lanes(node, junction, edges, profiles, nodes):
    mouths = _mouths(node, edges, profiles, nodes)
    stations = {ref: station for ref, _, station, *_ in junction["mouths"]}
    lane_ends = {}
    for _, ref, curve, _, profile in mouths:
        positions, tangents = curve.sample([stations[ref]])
        position, tangent = positions[0], tangents[0]
        normal = np.array([-tangent[1], tangent[0]])
        lane_ends[ref] = _lane_ends(ref, profile, position, tangent, normal)
    return mouths, lane_ends


def _moves_on_surface(node, junction, lanes, rules, clearance, vehicle, name):
    return _movements(node, *lanes, rules, clearance, vehicle, name,
                      retry_tangents=bool(junction.get("extra_reserve_m")),
                      ring_retry=bool(junction.get("ring_branch_retry")))


def _eligible(moves):
    return {tuple(move[:4]) for move in moves if move[6] is None}


def _recover_ring_access(nodes, edges, profiles, turn_rules, stock, fleet):
    """Reserve more of a branch when the ring mouths and every existing turn can stay."""
    rules = {name: _node_rules(turn_rules, name) for name in ("motorcar", *fleet)}
    aprons = max((stock, *fleet.values()), key=lambda car: max(car.front, car.rear))
    recovered = 0
    for ident in sorted(nodes):
        node = nodes[ident]
        junction = node.get("junction")
        if (not junction or len(junction["mouths"]) != 3 or "compound_owner" in node
                or junction.get("extra_reserve_m")):
            continue
        mouth_profiles = {ref: profiles[edges[abs(ref) - 1]["profile"]] for ref in node["mouths"]}
        ring = {ref for ref, profile in mouth_profiles.items() if _is_ring(profile)}
        if len(ring) != 2 or any(p["structure"] != "none" or p["layer"] for p in mouth_profiles.values()):
            continue
        blocked = {tuple(move[:4]) for move in junction["movements"] if move[6] == "steering_radius"
                   and (-move[0] in ring) != (move[2] in ring)}
        if not blocked:
            continue
        trial = _resolve_junction(node, edges, profiles, nodes, rules["motorcar"].get(ident, {}), stock,
                                  extra=10.0, ring_retry=True)
        trial.update(extra_reserve_m=10.0, ring_branch_retry=True)
        original_surface = _compound_surface([ident], set(), edges, profiles, nodes, aprons)
        node["junction"] = trial
        try:
            trial_surface = _compound_surface([ident], set(), edges, profiles, nodes, aprons)
        finally:
            node["junction"] = junction
        if original_surface is None or trial_surface is None:
            continue
        trial_lanes = _junction_lanes(node, trial, edges, profiles, nodes)
        moves = _moves_on_surface(node, trial, trial_lanes, rules["motorcar"].get(ident, {}),
                                  trial_surface[0], stock, "motorcar")
        eligible = _eligible(moves)
        if not (blocked & eligible) or not _eligible(junction["movements"]) <= eligible:
            continue
        original_lanes = _junction_lanes(node, junction, edges, profiles, nodes)
        for name, vehicle in fleet.items():
            turns = rules[name].get(ident, {})
            old = _moves_on_surface(node, junction, original_lanes, turns, original_surface[0], vehicle, name)
            new = _moves_on_surface(node, trial, trial_lanes, turns, trial_surface[0], vehicle, name)
            if not _eligible(old) <= _eligible(new):
                break
        else:
            trial["movements"] = moves
            node["junction"] = trial
            recovered += 1
    return recovered


def _pack_vehicle_classes(data, class_envelopes):
    nodes, edges, profiles = data["nodes"], data["edges"], data["profiles"]
    limits = max(class_envelopes.values(), key=lambda vehicle: max(vehicle.front, vehicle.rear))
    rules = {name: _node_rules(data.get("turn_rules", ()), name) for name in class_envelopes}
    statistics = {name: Counter() for name in class_envelopes}
    for ident in sorted(nodes):
        node = nodes[ident]
        junction = node.get("junction")
        if not junction:
            continue
        owner = node.get("compound_owner")
        if owner is not None and owner != ident:
            continue
        if owner is not None:
            compound = node["compound"]
            group = compound["nodes"]
            internal = {link[0] for link in compound["internal_links"]}
        else:
            group, internal = [ident], set()
        result = _compound_surface(group, internal, edges, profiles, nodes, limits)
        if result is None:
            for stats in statistics.values():
                stats["uncertified_surface"] += len(group)
            continue
        clearance, _ = result
        for member in group:
            current = nodes[member]
            junction = current["junction"]
            lanes = _junction_lanes(current, junction, edges, profiles, nodes)
            eligible = {}
            for name, envelope in class_envelopes.items():
                moves = _moves_on_surface(current, junction, lanes, rules[name].get(member, {}),
                                          clearance, envelope, name)
                allowed = [move for move in moves if move[6] is None]
                statistics[name]["eligible"] += len(allowed)
                statistics[name].update(move[6] for move in moves if move[6] is not None)
                if allowed:
                    eligible[name] = allowed
            if eligible:
                junction["vehicle_movements"] = eligible
    data["vehicle_classes"] = ["motorcar", *class_envelopes]
    return {name: dict(sorted(stats.items())) for name, stats in statistics.items()}


def normalize(data, *, validate=False, include_fleet=False):
    """Resolve each junction once in stable OSM identifier order."""
    nodes, edges, profiles = data["nodes"], data["edges"], data["profiles"]
    rules = _node_rules(data.get("turn_rules", ()), "motorcar")
    vehicle = stock_car() if validate else None
    failures = Counter()
    reservations = {}
    count = movements = expanded = 0
    unresolved = Counter(rule["reason"] for rule in data.get("turn_rules", ())
                         if rule["status"] == "unresolved")
    for ident in sorted(nodes):
        node = nodes[ident]
        demands = {} if vehicle else None
        junction = resolve_junction(node, edges, profiles, nodes, rules.get(ident), vehicle, demands=demands)
        if junction is not None:
            node["junction"] = junction
            count += 1
            expanded += "extra_reserve_m" in junction
            short = {ref: (cut, length, demands[ref]) for ref, cut, _, length, *_ in junction["mouths"]
                     if demands is not None and length <= MAX_COMPOUND_SPAN}
            if short:
                reservations[ident] = short
    compounds = _resolve_compounds(nodes, edges, profiles, rules, vehicle, reservations) if vehicle else {}
    envelopes = fleet_envelopes() if validate and include_fleet else {}
    if vehicle:
        expanded += _recover_ring_access(nodes, edges, profiles, data.get("turn_rules", ()), vehicle, envelopes)
    for node in nodes.values():
        if junction := node.get("junction"):
            movements += len(junction["movements"])
            failures.update(move[6] for move in junction["movements"] if move[6] is not None)
    fleet = _pack_vehicle_classes(data, envelopes) if envelopes else {}
    return {"junctions": count, "expanded_junctions": expanded, "compounds": compounds,
            "vehicle_classes": fleet, "movements": movements,
            "unresolved_restrictions": dict(sorted(unresolved.items())),
            "movement_failures": dict(sorted(failures.items()))}
