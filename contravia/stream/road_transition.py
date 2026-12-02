"""Stationed tapers for compatible, at-grade two-arm continuations."""

from collections import defaultdict
from math import ceil, cos, pi

import numpy as np
import shapely

from contravia.stream.street_section import lane_offsets

MAX_TAPER = 40.0


def _lanes(profile, sign):
    sides = defaultdict(list)
    for direction, _, center, width in profile.get("lanes") or lane_offsets(profile):
        center *= sign
        sides[direction * sign].append((center - width / 2, center + width / 2))
    return {direction: sorted(bands, reverse=direction < 0) for direction, bands in sides.items()}


def _slots(a, b):
    """Match from the centre out, collapsing added lanes at the outer edge."""
    start, finish = [], []
    for direction in sorted(a):
        left, right = a[direction], b[direction]
        n = max(len(left), len(right))
        for bands, output in ((left, start), (right, finish)):
            curb = bands[-1][1 if direction > 0 else 0]
            output.extend([*bands, *((curb, curb) for _ in range(n - len(bands)))])
    return np.asarray(start), np.asarray(finish)


def taper_plan(node, mouths):
    if len(mouths) != 2 or node.get("osm") or node.get("port"):
        return None
    (angle_a, ref_a, _, bands_a, a), (angle_b, ref_b, _, bands_b, b) = mouths
    if cos(angle_a - angle_b) > -cos(pi / 9):
        return None
    if any(p["structure"] != "none" or p["layer"] for p in (a, b)):
        return None
    if (a["osm"]["highway"] != b["osm"]["highway"]
            or any(any(band.rise) for band in (*bands_a, *bands_b))):
        return None
    a_lanes = _lanes(a, -1 if ref_a > 0 else 1)
    b_lanes = _lanes(b, 1 if ref_b > 0 else -1)
    if a_lanes.keys() != b_lanes.keys() or a_lanes == b_lanes:
        return None
    # A single shared strip has different lane-use semantics and is kept
    # anchored until a shared-to-segregated transition can be resolved.
    if any(len(side) == 2 and side[-1] == side[1] for side in (a_lanes, b_lanes)):
        return None
    delta = abs(a["width_m"] - b["width_m"])
    lane_delta = sum(abs(len(a_lanes[d]) - len(b_lanes[d])) for d in a_lanes)
    length = min(MAX_TAPER, max(10.0, 4 * delta, 15 * lane_delta))
    explicit_a = a.get("width_source") == "osm"
    explicit_b = b.get("width_source") == "osm"
    anchor = None
    if explicit_a or explicit_b:
        anchor = 0 if explicit_a and (not explicit_b or a["width_m"] <= b["width_m"]) else 1
    demands = (0, length) if anchor == 0 else (length, 0) if anchor == 1 else (length / 2, length / 2)
    return demands, anchor, _slots(a_lanes, b_lanes)


def build_taper(plan, mouths, ends, axes):
    """Return a tangent cross-section sweep and its station profiles."""
    demands, anchor, (start_lanes, end_lanes) = plan
    if any(mouth[1] < demand * 0.8 for mouth, demand in zip(ends, demands)):
        return None
    (p, before), (s, after) = axes
    chord = float(np.linalg.norm(s - p))
    if chord <= 1e-6:
        return None
    q, r = p + before * chord / 3, s - after * chord / 3
    t = np.linspace(0, 1, max(4, ceil(chord / 0.5)) + 1)[:, None]
    anchor_t = ends[0][1] / (ends[0][1] + ends[1][1])
    t = np.unique(np.append(t, anchor_t))[:, None]
    u = 1 - t
    centers = u**3 * p + 3 * t * u**2 * q + 3 * t**2 * u * r + t**3 * s
    tangents = 3 * (u**2 * (q - p) + 2 * t * u * (r - q) + t**2 * (s - r))
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    normals = np.stack((-tangents[:, 1], tangents[:, 0]), axis=1)

    source_pieces = []
    for (_, ref, curve, _, _), (_, cut, station, length, *_) in zip(mouths, ends):
        lo, hi = (0, cut) if ref > 0 else (station, length)
        source_pieces.append(shapely.LineString(curve.sample(curve.stations(0.5, lo, hi))[0]))
    source = shapely.union_all(source_pieces)
    tolerance = 0.25 if anchor is not None else 0.5
    if np.max(shapely.distance(source, shapely.points(centers))) > tolerance:
        return None

    phase = t[:, 0]
    if anchor == 0:
        phase = np.maximum(0, (phase - anchor_t) / (1 - anchor_t))
    elif anchor == 1:
        phase = np.minimum(1, phase / anchor_t)
    blend = phase**2 * (3 - 2 * phase)
    left_right = np.asarray([ends[0][-1], ends[0][-2], ends[1][-2], ends[1][-1]])
    offsets_a = (left_right[:2] - p) @ normals[0]
    offsets_b = (left_right[2:] - s) @ normals[-1]
    offsets = offsets_a + blend[:, None] * (offsets_b - offsets_a)
    lanes = start_lanes + blend[:, None, None] * (end_lanes - start_lanes)
    sides = centers[:, None] + normals[:, None] * offsets[..., None]
    sides[0], sides[-1] = left_right[:2], left_right[2:]
    stations = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))))
    refs = [ends[0][0], *([0] * (len(stations) - 2)), ends[1][0]]
    triangles = []
    for i, (start, end) in enumerate(zip(sides, sides[1:])):
        p0, p1 = ((point.tolist(), refs[i]) for point in start)
        p2, p3 = ((point.tolist(), refs[i + 1]) for point in end)
        triangles.extend(((ends[0][0], (p0, p1, p3)), (ends[0][0], (p0, p3, p2))))
    profiles = [[float(station), center.tolist(), bounds.tolist(), strips.tolist()]
                for station, center, bounds, strips in zip(stations, centers, offsets, lanes)]
    return triangles, {"profiles": profiles, "anchor_ref": ends[anchor][0] if anchor is not None else None}
