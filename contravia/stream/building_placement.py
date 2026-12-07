"""Find a supported pose when the requested chassis overlaps a mapped solid."""

from math import cos, hypot, pi, sin

import numpy as np
import shapely
from shapely.geometry import Polygon

from contravia.car import G
from contravia.rules.ground import WATER_Y
from contravia.stream.building_mesh import contours, portal_lines

SEARCH_RADIUS = 48.0
PLACEMENT_MARGIN = 0.06


def clear_position(folder, terrain, surface, spec, x, z, yaw):
    """Keep the original pose when clear, or return the nearest sampled clear pose."""
    from contravia.stream.building_store import BuildingStore

    length, height, width = spec.size
    half = np.array([length, width]) / 2 + PLACEMENT_MARGIN
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    rotation = np.array([[cos(yaw), sin(yaw)], [-sin(yaw), cos(yaw)]])
    corners = corners @ rotation
    wheel_offsets = np.asarray([wheel.mount for wheel in spec.wheels])
    wheel_xz = wheel_offsets[:, (0, 2)] @ rotation
    reaches = np.array([wheel.radius + wheel.travel
                        - min(wheel.travel, spec.mass * G / len(spec.wheels) / max(1.0, wheel.spring))
                        for wheel in spec.wheels])
    lower_offset = wheel_offsets[:, 1].min()
    radius = hypot(*half)

    def supports(centre, near):
        wheel_positions = wheel_xz + centre
        return np.asarray(surface.height(wheel_positions[:, 0], wheel_positions[:, 1], near=near))

    def hits(centre, ground, volumes):
        bottom = max(ground + reaches - wheel_offsets[:, 1]) + lower_offset
        hull = Polygon(corners + centre)
        return any(bottom < roof and bottom + height > base and hull.intersects(shape)
                   for shape, base, roof in volumes)

    def volumes_around(store, distance):
        records = store.around((x - distance, z - distance, x + distance, z + distance))
        for record in records:
            edges = iter(contours(record, terrain))
            plan = getattr(record, "facade", None) or {}
            for part, component in enumerate(record.polygons):
                rings = [next(edges) for _ in component]
                outer, *holes = [ring for ring, _, _, _ in rings]
                footprint = Polygon(outer, holes)
                foot = min(bottom.min() for _, bottom, _, _ in rings)
                _, _, base, roof = rings[0]
                recesses, columns = [], []
                if plan.get("portal"):
                    for i, span in enumerate(plan["sides"][part][0]):
                        if span[4]:
                            lines = portal_lines(outer[i], outer[i + 1], span[1])
                            recesses.append(Polygon([lines[2, 0], *lines[3], lines[4, 1]]).buffer(1e-6))
                            columns.extend(Polygon(block[:, 0]) for block in lines[5:].reshape(-1, 4, 2, 2))
                if recesses:
                    ceiling = base + plan["ground"]
                    yield footprint, ceiling, roof
                    yield footprint.difference(shapely.union_all(recesses)), foot, ceiling
                    for column in columns:
                        yield column, foot, ceiling
                else:
                    yield footprint, foot, roof

    original = np.array([x, z])
    with BuildingStore.discover(folder) as store:
        nearby = tuple(volumes_around(store, radius))
        if not nearby:
            return x, z
        near = float(surface.height(x, z))
        if not hits(original, supports(original, near), nearby):
            return x, z

        volumes = tuple(volumes_around(store, SEARCH_RADIUS + radius))
        angles = np.arange(32) * (2 * pi / 32) + yaw
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        for distance in np.arange(0.5, SEARCH_RADIUS + 0.5, 0.5):
            for centre in original + directions * distance:
                ground = supports(centre, float(surface.height(*centre)))
                if (np.isfinite(ground).all() and np.min(ground) > WATER_Y and np.ptp(ground) <= length * 0.35
                        and not hits(centre, ground, volumes)):
                    return tuple(map(float, centre))
    return None
