"""OSM street topology and the original pilot alignment shared by pack producers."""

import gzip
import itertools
import json
from collections import defaultdict

import numpy as np

from contravia.geo import to_local
from contravia.graph import _directions
from contravia.prepare import WIDTHS

ROAD_FIELDS = {
    "highway",
    "name",
    "ref",
    "junction",
    "bridge",
    "tunnel",
    "layer",
    "surface",
    "width",
    "maxspeed",
    "access",
    "vehicle",
    "motor_vehicle",
    "motorcar",
    "bus",
    "psv",
    "hgv",
    "maxwidth",
    "maxheight",
    "maxwidth:physical",
    "maxheight:physical",
    "oneway",
    "lanes",
    "sidewalk",
    "service",
    "divider",
    "median",
    "shoulder",
    "lit",
}
ROAD_PREFIXES = (
    "lanes:",
    "turn:lanes",
    "change:lanes",
    "oneway:",
    "width:",
    "maxspeed:",
    "access:",
    "motorcar:",
    "motor_vehicle:",
    "vehicle:",
    "sidewalk:",
    "cycleway:",
    "parking:",
    "shoulder:",
    "destination:",
    "overtaking",
    "placement",
)
NODE_FIELDS = {
    "highway",
    "barrier",
    "railway",
    "crossing",
    "direction",
    "traffic_signals",
    "traffic_signals:direction",
    "stop",
    "motor_vehicle",
    "motorcar",
    "bus",
    "psv",
    "hgv",
    "maxwidth",
    "maxheight",
    "maxwidth:physical",
    "maxheight:physical",
    "access",
    "vehicle",
    "ford",
    "junction",
    "traffic_calming",
}
CREDIT = "© OpenStreetMap contributors · ODbL 1.0 · https://www.openstreetmap.org/copyright"


def clipped(a, b, bounds):
    """Clip an OSM segment; a new port belongs only to that segment."""
    lo, hi = 0.0, 1.0
    for i in range(2):
        x, dx = a[i + 1], b[i + 1] - a[i + 1]
        low, high = bounds[i], bounds[i + 2]
        if dx == 0:
            if not low <= x <= high:
                return None
            continue
        t0, t1 = sorted(((low - x) / dx, (high - x) / dx))
        lo, hi = max(lo, t0), min(hi, t1)
    if lo >= hi:
        return None

    def endpoint(t):
        if t == 0:
            return a
        if t == 1:
            return b
        lon = a[1] + t * (b[1] - a[1])
        lat = a[2] + t * (b[2] - a[2])
        key = ":".join(sorted((a[0], b[0])))
        return (f"p:{key}:{lon:.7f}:{lat:.7f}", lon, lat)

    return endpoint(lo), endpoint(hi)


def read(pbf, bounds=None, *, include_restricted=False):
    import osmium

    roads, controls, restrictions = [], {}, []
    west, south, east, north = bounds or (-180, -90, 180, 90)

    class Reader(osmium.SimpleHandler):
        def node(self, node):
            if not node.tags or not (
                west <= node.location.lon <= east and south <= node.location.lat <= north
            ):
                return
            fields = {k: v for k, v in node.tags if k in NODE_FIELDS}
            if fields:
                controls[str(node.id)] = fields

        def way(self, way):
            tags = way.tags
            if tags.get("highway") not in WIDTHS or tags.get("area") == "yes":
                return
            access = next(
                (tags[k] for k in ("motorcar", "motor_vehicle", "vehicle", "access") if k in tags), None
            )
            if not include_restricted and access in ("no", "private"):
                return
            previous, chain, profile = None, [], None
            for node in way.nodes:
                current = (str(node.ref), node.lon, node.lat) if node.location.valid() else None
                pair = None
                if (
                    current
                    and previous
                    and current[0] != previous[0]
                    and (
                        min(previous[1], current[1]) <= east
                        and max(previous[1], current[1]) >= west
                        and min(previous[2], current[2]) <= north
                        and max(previous[2], current[2]) >= south
                    )
                ):
                    pair = clipped(previous, current, bounds) if bounds else (previous, current)
                if pair:
                    if chain and chain[-1][0] != pair[0][0]:
                        roads.append((way.id, profile, chain))
                        chain = []
                    if not chain:
                        profile = {k: v for k, v in tags if k in ROAD_FIELDS or k.startswith(ROAD_PREFIXES)}
                        chain = [pair[0]]
                    chain.append(pair[1])
                elif chain and (current is None or previous is None or current[0] != previous[0]):
                    roads.append((way.id, profile, chain))
                    chain = []
                previous = current
            if chain:
                roads.append((way.id, profile, chain))

        def relation(self, rel):
            if rel.tags.get("type") == "restriction" or rel.tags.get("type", "").startswith("restriction:"):
                restrictions.append(
                    {
                        "id": rel.id,
                        "tags": dict(rel.tags),
                        "members": [[m.role, m.type, m.ref] for m in rel.members],
                    }
                )

    Reader().apply_file(str(pbf), locations=True)
    ids = {w for w, _, _ in roads}
    relevant = [r for r in restrictions if any(t == "w" and n in ids for _, t, n in r["members"])]
    return roads, controls, relevant


def _via_way_paths(sequence, starts, enter, departures):
    """Match contiguous directed edges to the ordered member ways."""
    paths = []
    stack = [(0, (ref,)) for ref in starts.get(sequence[0], ())]
    for _ in range(10000):
        if not stack:
            return sorted(set(paths))
        i, path = stack.pop()
        ref = path[-1]
        node, way = enter[ref]
        if i + 1 == len(sequence):
            paths.append(path)
            continue
        for following in departures.get((node, sequence[i + 1]), ()):
            if following not in path and following != -ref:
                stack.append((i + 1, (*path, following)))
        if i:
            for following in departures.get((node, way), ()):
                if following not in path and following != -ref:
                    stack.append((i, (*path, following)))
    return []


# These edits replaced the via node on both member ways in the same OSM
# changeset that removed it from the relation. Keep the raw relation in the
# pack, and use the replacement only while its restriction and members match.
_VIA_NODE_REPLACEMENTS = {
    13042070: ("only_right_turn", 132558259, 450135908, 13338706906, 175244276),
    13119033: ("only_straight_on", 370807310, 44456815, 13596123945, 179000481),
}


def movement_rules(edges, profiles, restrictions):
    """Signed one-based edge references. Preserve unsupported relations for review."""
    incoming, outgoing = defaultdict(list), defaultdict(list)
    at_node = defaultdict(list)
    for i, edge in enumerate(edges, 1):
        a, b = edge["a"], edge["b"]
        at_node[a].append(edge)
        at_node[b].append(edge)
        first, last = edge["osm_ways"][0], edge["osm_ways"][-1]
        profile = profiles[edge["profile"]]
        if profile["forward"]:
            outgoing[a, first].append(i)
            incoming[b, last].append(i)
        if profile["backward"]:
            outgoing[b, last].append(-i)
            incoming[a, first].append(-i)
    starts, enter = defaultdict(list), {}
    for (node, way), refs in incoming.items():
        for ref in refs:
            starts[way].append(ref)
            enter[ref] = node, way
    ways = set(starts)
    nodes = {edge[end] for edge in edges for end in ("a", "b")}
    rules = []
    for rel in sorted(restrictions, key=lambda rel: rel["id"]):
        tags, members = rel["tags"], rel["members"]
        rule = {"source": rel, "status": "unresolved"}
        frm = [n for role, ty, n in members if (role, ty) == ("from", "w")]
        to = [n for role, ty, n in members if (role, ty) == ("to", "w")]
        via = [str(n) for role, ty, n in members if (role, ty) == ("via", "n")]
        kind = tags.get("restriction", "")
        roles = {role for role, _, _ in members}
        replacement = _VIA_NODE_REPLACEMENTS.get(rel["id"])
        if replacement is not None and len(members) == 2:
            expected_kind, expected_from, expected_to, node, changeset = replacement
            if (tags == {"type": "restriction", "restriction": expected_kind}
                    and frm == [expected_from] and to == [expected_to]
                    and len(incoming[str(node), expected_from]) == 1
                    and len(outgoing[str(node), expected_to]) == 1):
                via = [str(node)]
                rule["via_node_replacement"] = {"node": node, "changeset": changeset}
        if not {"from", "via", "to"} <= roles:
            rule["reason"] = "incomplete_members"
        elif any(role == "via" and ty == "w" for role, ty, _ in members):
            rule["reason"] = "unsupported_via_way"
        else:
            rule["reason"] = "unsupported_members_or_tags"
        # These signed rules are for private motorcars. Public service
        # vehicles are exempt, and the source tags retain that distinction.
        exceptions = {mode.strip() for mode in tags.get("except", "").split(";")} - {""}
        private_motorcar = exceptions <= {"psv"}
        via_ways = [n for role, ty, n in members if (role, ty) == ("via", "w")]
        if (via_ways and not via and len(frm) == len(to) == 1
                and len(members) == len(via_ways) + 2 and private_motorcar
                and not any(k.startswith("restriction:") for k in tags)
                and tags.get("type") == "restriction" and kind.startswith(("no_", "only_"))):
            paths = _via_way_paths([*frm, *via_ways, *to], starts, enter, outgoing)
            if paths:
                rule.pop("reason")
                rule.update(status="path", paths=paths, effect="forbid" if kind.startswith("no_") else "only")
            else:
                rule["reason"] = "disconnected_or_unresolved_via_way"
        if (
            (len(members) == 3 or "via_node_replacement" in rule)
            and len(frm) == len(to) == len(via) == 1
            and private_motorcar
            and not any(k.startswith("restriction:") for k in tags)
            and tags.get("type") == "restriction"
            and kind.startswith(("no_", "only_"))
        ):
            pairs = [(i, o) for i in incoming[via[0], frm[0]] for o in outgoing[via[0], to[0]]]
            if frm == to and kind in ("no_u_turn", "only_u_turn"):
                pairs = [(i, o) for i, o in pairs if i == -o]
            if frm[0] not in ways or to[0] not in ways:
                rule["reason"] = "missing_way"
            elif via[0] not in nodes:
                rule["reason"] = "missing_via_node"
            elif not pairs:
                touches = {
                    way for edge in at_node[via[0]] for way in edge["osm_ways"]
                }
                rule["reason"] = (
                    "incompatible_direction" if {frm[0], to[0]} <= touches else "disconnected_members"
                )
            else:
                rule["reason"] = "ambiguous_directions"
            if len(pairs) == 1:
                del rule["reason"]
                rule.update(
                    status="resolved",
                    via=via[0],
                    arrival=pairs[0][0],
                    departure=pairs[0][1],
                    effect="forbid" if kind.startswith("no_") else "only",
                )
        rules.append(rule)
    return rules


def _continues(n, a, b, positions):
    """Compare local tangents at a join between source ways."""
    from math import cos, hypot, radians

    av, bv = (a[1] if a[0] == n else a[0]), (b[1] if b[0] == n else b[0])
    lat, lon = positions[n]
    scale = cos(radians(lat))
    ay, ax = positions[av][0] - lat, (positions[av][1] - lon) * scale
    by, bx = positions[bv][0] - lat, (positions[bv][1] - lon) * scale
    lengths = hypot(ax, ay) * hypot(bx, by)
    return bool(lengths and ax * bx + ay * by <= -cos(radians(20)) * lengths)


def pack(roads, controls, restrictions, bounds, *, preserve_ways=False, merge_compatible=False):
    segments, profiles, profile_ids = [], [], {}
    positions, incident = {}, defaultdict(list)
    for way, tags, chain in sorted(roads, key=lambda row: (row[0], row[2][0][0])):
        key = tuple(sorted(tags.items()))
        if key not in profile_ids:
            profile_ids[key] = len(profiles)
            directions = _directions(tags["highway"], tags)
            profiles.append(
                {
                    "osm": tags,
                    "forward": directions[0],
                    "backward": directions[1],
                    "class_width_m": WIDTHS[tags["highway"]],
                }
            )
        profile = profile_ids[key]
        for n, lon, lat in chain:
            positions[n] = (lat, lon)
        for a, b in itertools.pairwise(chain):
            if a[0] == b[0]:
                continue
            idx = len(segments)
            segments.append((a[0], b[0], way, profile))
            incident[a[0]].append(idx)
            incident[b[0]].append(idx)

    via = {str(n) for r in restrictions for role, ty, n in r["members"] if role == "via" and ty == "n"}
    restricted = {n for r in restrictions for _, ty, n in r["members"] if ty == "w"}
    anchors = set()
    for n, touching in incident.items():
        if len(touching) != 2 or n in via or n in controls or n.startswith("p:"):
            anchors.add(n)
            continue
        a, b = (segments[i] for i in touching)
        if (
            a[3] != b[3]
            or (a[0] == n) == (b[0] == n)
            or (a[2] != b[2] and (
                restricted.intersection((a[2], b[2]))
                or (preserve_ways and not (merge_compatible and _continues(n, a, b, positions)))
            ))
        ):
            anchors.add(n)

    ids = list(positions)
    if not ids:
        raise ValueError("No streets in the OSM input or selected window")
    lat, lon = np.array([positions[n] for n in ids]).T
    world = dict(zip(ids, to_local(lat, lon).round(2).tolist()))
    nodes, edges, visited = {}, [], set()
    edge_ids = defaultdict(int)

    def walk(start):
        i = start
        a, _, _, profile = segments[i]
        shape, ways, source_nodes = [], [], [a]
        while i not in visited:
            visited.add(i)
            _, b, way, _ = segments[i]
            if preserve_ways:
                source_nodes.append(b)
            if not ways or ways[-1] != way:
                ways.append(way)
            if b in anchors or b == a:
                break
            shape.append(world[b])
            i = next(j for j in incident[b] if segments[j][0] == b)
        for n in (a, b):
            nodes[n] = {"xz": world[n]}
            if n in controls:
                nodes[n]["osm"] = controls[n]
            if n.startswith("p:"):
                nodes[n]["port"] = True
        edge = {"a": a, "b": b, "knots": shape, "profile": profile, "osm_ways": ways}
        if preserve_ways:
            key = f"{ways[0]}/{a}/{b}"
            occurrence = edge_ids[key]
            edge_ids[key] += 1
            edge["id"] = f"{key}/{occurrence}"
            edge["osm_nodes"] = source_nodes
        edges.append(edge)

    for i, (a, _, _, _) in enumerate(segments):
        if a in anchors and i not in visited:
            walk(i)
    for i in range(len(segments)):
        if i not in visited:  # an isolated ring without an access
            walk(i)
    assert len(visited) == len(segments)
    return {
        "version": 1,
        "projection": "contravia.geo.to_local",
        "units": "metres",
        "alignment": "centripetal-catmull-rom-1m-v1",
        "bounds_wsen": bounds,
        "credit": CREDIT,
        "nodes": nodes,
        "edges": edges,
        "profiles": profiles,
        "turn_rules": movement_rules(edges, profiles, restrictions),
    }


def knots(graph, edge):
    return np.array([graph["nodes"][edge["a"]]["xz"], *edge["knots"], graph["nodes"][edge["b"]]["xz"]])


def save(graph, path):
    with open(path, "wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(graph, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode())


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)
