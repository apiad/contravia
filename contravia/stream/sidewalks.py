"""Lay pavement along the land side of the normalized street footprint."""

import numpy as np
import shapely
from shapely.ops import substring

from contravia.stream.street_section import KERB, PAVEMENT

WIDTH = 2.2
CURB_WIDTH = 0.18
CURB_HEIGHT = 0.15
# Keep artificial ribbon ends and small closed islands outside the tile.
HALO = 36.0
MAX_ISLAND_AREA = 180


def corner_arcs(exterior, endpoints):
    """Yield the ring arcs between adjacent eligible sides of different mouths."""
    if not any(walk for _, _, walk in endpoints):
        return
    ring = shapely.LineString(exterior)
    stops = sorted((ring.project(point), ref, walk)
                   for ref, coords, walk in endpoints
                   if ring.distance(point := shapely.Point(coords)) < 0.002)
    if len(stops) < 2:
        return
    for (a, ref, walk), (b, next_ref, next_walk) in zip(stops, stops[1:] + stops[:1]):
        if not (walk and next_walk and ref != next_ref):
            continue
        if b < a:
            tail = shapely.get_coordinates(substring(ring, a, ring.length))
            head = shapely.get_coordinates(substring(ring, 0, b))
            if len(tail) + len(head) > 2:
                yield shapely.LineString(np.concatenate((tail, head[1:])))
        elif b > a:
            yield substring(ring, a, b)


def bands(footprints, edges, junctions, bounds):
    """Return clipped curb and pavement polygons and the road used for curb grade."""
    if not edges:
        return (), None
    # Station samples and packed mouths describe the same endpoints with
    # slightly different floating-point coordinates. Join each frontage
    # before buffering so flat caps occur only at actual sidewalk ends.
    frontages = shapely.multilinestrings([*edges, *junctions])
    joined = shapely.line_merge(shapely.set_precision(frontages, 1e-6))
    mask = shapely.buffer(joined, WIDTH + 0.001, cap_style="flat", join_style="mitre")
    road = shapely.union_all(shapely.make_valid(footprints), grid_size=1e-8)
    clip = shapely.box(*bounds)
    land = []
    for polygon in shapely.get_parts(road):
        if polygon.geom_type != "Polygon":
            continue
        # Only suppress complete, compact holes visible on both sides of any
        # tile seam. Open medians use the build-time carriageway side profile.
        for ring in polygon.interiors:
            island = shapely.Polygon(ring)
            x0, z0, x1, z1 = island.bounds
            if max(x1 - x0, z1 - z0) < HALO and island.area < MAX_ISLAND_AREA:
                land.append(island)
    excluded = shapely.union_all([road, *land])
    curb_edge = shapely.buffer(road, CURB_WIDTH, join_style="mitre")
    outer_edge = shapely.buffer(road, WIDTH, join_style="mitre")
    area = clip.intersection(mask).difference(excluded)
    return ((area.intersection(curb_edge), KERB),
            (area.intersection(outer_edge).difference(curb_edge), PAVEMENT)), road


def curb_rise(points, road):
    """Interpolate the bevel from the carriageway grade to the pavement top."""
    distances = shapely.distance(shapely.points(points), road)
    return CURB_HEIGHT * np.clip(distances / CURB_WIDTH, 0, 1)
