"""Resolve frontage profiles from the normalized road graph before streaming tiles."""

from collections import defaultdict
from math import hypot
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import shapely
from scipy.spatial import cKDTree

LOCAL = {"residential", "living_street"}
ARTERIAL = {"trunk", "primary", "secondary", "tertiary", "unclassified"}
MOTORWAYS = {"motorway", "motorway_link"}
UNPAVED = {"dirt", "earth", "gravel", "unpaved", "ground", "sand"}
RURAL, MOTORWAY, URBAN = 0, 1, 4
LEFT, RIGHT = 1, 2
VERSION = 1
URBAN_RADIUS = 150
MAX_GAP = 70
MAX_MEDIAN = 23


def _name(tags):
    return tags.get("name", "").split(" (", 1)[0].casefold()


def resolve(edges, profiles, nodes):
    """Return one profile byte per edge in CTG reference order."""
    profiles = list(profiles)
    tags = [p["osm"] for p in profiles]
    classes = [t["highway"] for t in tags]
    names = [_name(t) for t in tags]
    ground = [not p["layer"] and p["structure"] == "none" for p in profiles]
    points = {}
    local = set()
    mouths = defaultdict(list)
    rows = []
    divided = defaultdict(list)
    result = bytearray(len(edges))
    for i, edge in enumerate(edges):
        p = edge["profile"]
        a, b = edge["a"], edge["b"]
        for node in (a, b):
            if node not in points:
                points[node] = nodes[node]["xz"]
        line = [points[a], *edge["knots"], points[b]]
        rows.append((a, b, p, line))
        kind = classes[p]
        if kind in MOTORWAYS:
            result[i] = MOTORWAY
        if not ground[p]:
            continue
        if kind in LOCAL:
            local.update((a, b))
        if kind in LOCAL | ARTERIAL:
            mouths[a].append(i)
            mouths[b].append(i)
        osm = tags[p]
        if names[p] and osm.get("junction") not in {"roundabout", "circular"} and (
                osm.get("oneway") in {"yes", "1", "true", "-1"}):
            divided[names[p]].append(i)

    excluded = set()
    for i, (_, _, p, _) in enumerate(rows):
        if (not ground[p] or classes[p] not in LOCAL | ARTERIAL
                or tags[p].get("surface") in UNPAVED
                or tags[p].get("junction") in {"roundabout", "circular"}):
            excluded.add(i)

    if local and len(excluded) < len(rows):
        town = cKDTree([points[node] for node in sorted(local)])
        eligible = [i for i in range(len(rows)) if i not in excluded]
        lines = shapely.linestrings([point for i in eligible for point in rows[i][3]],
                                    indices=np.repeat(np.arange(len(eligible)), [len(rows[i][3]) for i in eligible]))
        samples = shapely.get_coordinates(shapely.line_interpolate_point(
            np.repeat(lines, 3), np.tile([0.25, 0.5, 0.75], len(lines)), normalized=True))
        near = town.query(samples, k=3, distance_upper_bound=URBAN_RADIUS)[0].reshape(-1, 3, 3)
        for i, distances in zip(eligible, near):
            p = rows[i][2]
            # Three nearby local-network nodes distinguish a settlement from
            # an isolated driveway or a road merely crossing a village.
            if (np.count_nonzero(distances[:, 2] < URBAN_RADIUS) >= 2
                    or classes[p] in LOCAL and np.count_nonzero(distances[:, 1] < 80) >= 2):
                result[i] = URBAN | LEFT | RIGHT

        def continuation(node, i):
            _, _, p, _ = rows[i]
            direction = _outward(rows[i], node)
            options = []
            for j in mouths[node]:
                if j == i or j in excluded:
                    continue
                q = rows[j][2]
                if (classes[p] in LOCAL) != (classes[q] in LOCAL):
                    continue
                if names[p] and names[q] and names[p] != names[q]:
                    continue
                angle = sum(u * v for u, v in zip(direction, _outward(rows[j], node)))
                if angle < -0.75:
                    options.append((angle, j))
            options.sort()
            if options and (len(options) == 1 or options[1][0] - options[0][0] > 0.08):
                return options[0][1]
            return None

        # Use the original anchors for every decision. A gap cannot become a
        # new anchor and propagate along a highway out of town.
        anchors = bytes(result)
        for i, line, distances in zip(eligible, lines, near):
            if result[i] or shapely.length(line) > MAX_GAP or distances[1, 0] > URBAN_RADIUS:
                continue
            a, b, _, _ = rows[i]
            adjacent = [continuation(node, i) for node in (a, b)]
            if all(j is not None and anchors[j] & URBAN and continuation(node, j) == i
                   for node, j in zip((a, b), adjacent)):
                result[i] = URBAN | LEFT | RIGHT

    for group in divided.values():
        _exclude_median(group, rows, profiles, tags, result)
    return bytes(result)


def _outward(row, node):
    a, _, _, line = row
    if node != a:
        line = line[::-1]
    x, z = line[0]
    for u, v in line[1:]:
        length = hypot(u - x, v - z)
        if length:
            return (u - x) / length, (v - z) / length
    return 0, 0


def _exclude_median(group, rows, profiles, tags, result):
    """Remove inner sides of close opposing carriageways even through open medians."""
    if len(group) < 2 or not any(result[i] & URBAN for i in group):
        return
    lines = np.array([shapely.LineString(rows[i][3]) for i in group])
    tree = shapely.STRtree(lines)
    for i, line in zip(group, lines):
        if not result[i] & URBAN:
            continue
        p = rows[i][2]
        stations = shapely.length(line) * np.array([0.2, 0.5, 0.8])
        sample = shapely.line_interpolate_point(line, stations)
        tangents = (shapely.get_coordinates(shapely.line_interpolate_point(line, stations + 0.25))
                    - shapely.get_coordinates(shapely.line_interpolate_point(line, stations - 0.25)))
        side_votes = []
        for point, tangent in zip(sample, tangents):
            votes = set()
            for j in tree.query(point, predicate="dwithin",
                                distance=MAX_MEDIAN + profiles[p]["width_m"] / 2 + 12):
                other = group[j]
                q = rows[other][2]
                if other == i:
                    continue
                target = lines[j]
                station = shapely.line_locate_point(target, point)
                if not 0.25 < station < target.length - 0.25:
                    continue
                center = shapely.line_interpolate_point(target, station)
                delta = shapely.get_coordinates(center)[0] - shapely.get_coordinates(point)[0]
                clearance = hypot(*delta) - (profiles[p]["width_m"] + profiles[q]["width_m"]) / 2
                if not -0.05 < clearance < MAX_MEDIAN:
                    continue
                direction = np.diff(shapely.get_coordinates(shapely.line_interpolate_point(
                    target, np.array([station - 0.25, station + 0.25]))), axis=0)[0]
                same_sign = (tags[p]["oneway"] == "-1") == (tags[q]["oneway"] == "-1")
                dot = np.dot(tangent, direction) * (1 if same_sign else -1)
                if dot >= -0.9 * hypot(*tangent) * hypot(*direction):
                    continue
                votes.add(RIGHT if tangent[0] * delta[1] > tangent[1] * delta[0] else LEFT)
            side_votes.append(votes)
        for side in set.intersection(*side_votes):
            result[i] &= ~side


def installed(path, signature, edges, profiles, nodes):
    """Read or atomically publish profiles for an older normalized CTG."""
    path = Path(path).with_name(f"streets.sidewalk-v{VERSION}")
    header = (" ".join(map(str, signature)) + "\n").encode()
    try:
        data = path.read_bytes()
        if data.startswith(header) and len(data) == len(header) + len(edges):
            return data[len(header):]
    except OSError:
        pass
    data = resolve(edges, profiles, nodes)
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(header + data)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    except OSError:
        pass  # Read-only installations can still play.
    return data
