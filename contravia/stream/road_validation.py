"""Check packed movement geometry against the stock vehicle envelope."""

from dataclasses import dataclass
from math import hypot, tan

import numpy as np
import shapely


@dataclass(frozen=True)
class Envelope:
    """Vehicle dimensions relative to the rear axle, in metres."""

    front: float
    rear: float
    half_width: float
    minimum_radius: float
    height: float = 0


def _envelope(params, family, margin):
    from contravia.rules.handling import HANDLING

    front = params.wheelbase + params.front_overhang
    return Envelope(front + margin, params.length - front + margin, params.width / 2 + margin,
                    params.wheelbase / tan(HANDLING[family].max_steer), params.height)


def stock_car(margin=0.10):
    """Use the same stock model and steering limit as stream play."""
    from manifoldx.modeling.assets.car import CarParams

    return _envelope(CarParams(), "moderno", margin)


def fleet_envelopes(margin=0.10):
    """Use the fleet's stock public bus and rigid truck."""
    from contravia.rules.fleet import camion_80, metroguagua

    return {"bus": _envelope(metroguagua(), "guagua", margin),
            "hgv": _envelope(camion_80(), "camion", margin)}


def fits_posted_limits(tags, vehicle):
    if vehicle is None:
        return True
    for keys, dimension in ((("maxwidth:physical", "maxwidth"), 2 * vehicle.half_width),
                            (("maxheight:physical", "maxheight"), vehicle.height)):
        for key in keys:
            value = tags.get(key)
            if value is not None:
                try:
                    limit = float(value.removesuffix(" m").strip())
                except ValueError:
                    continue
                if 0 < limit < dimension:
                    return False
    return True


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def check_movement(controls, area, vehicle, *, boundary=None):
    """Prove planar steering and body clearance over the entire cubic."""
    controls = np.asarray(controls)
    delta = np.diff(controls, axis=0)
    # This derivative bound limits the initial spacing to at most 25 cm.
    steps = max(2, int(np.ceil(12 * np.linalg.norm(delta, axis=1).max())))
    values = np.linspace(0, 1, steps + 1)
    intervals = np.column_stack((values[:-1], values[1:]))
    jerk = 6 * (delta[2] - 2 * delta[1] + delta[0])
    jerk_size = np.linalg.norm(jerk)
    corner_radius = hypot(max(vehicle.front, vehicle.rear), vehicle.half_width)
    ends = np.array([vehicle.front, vehicle.front, -vehicle.rear, -vehicle.rear])
    sides = vehicle.half_width * np.array([-1, 1, 1, -1])

    # Split only intervals whose enclosure touches the steering or footprint
    # limit. If a bound cannot be established, leave the movement disabled.
    for depth in range(7):
        t = intervals[..., None]
        u = 1 - t
        velocity = 3 * (u**2 * delta[0] + 2 * t * u * delta[1] + t**2 * delta[2])
        acceleration = 6 * (u * (delta[1] - delta[0]) + t * (delta[2] - delta[1]))
        speed = np.linalg.norm(velocity, axis=-1)
        if np.any(speed < 1e-8):
            return "stationary_tangent"
        cross = _cross(velocity, acceleration)
        if np.any(abs(cross) * vehicle.minimum_radius > speed**3):
            return "steering_radius"

        span = intervals[:, 1] - intervals[:, 0]
        # Velocity is quadratic. Its deviation from the chord is bounded
        # by |jerk|*span²/8. Minimise the chord's norm on its closed interval.
        a = velocity[:, 0]
        chord = velocity[:, 1] - a
        chord_sq = np.einsum("ij,ij->i", chord, chord)
        fraction = np.clip(-np.einsum("ij,ij->i", a, chord) / np.maximum(chord_sq, 1e-30), 0, 1)
        lower_speed = np.linalg.norm(a + fraction[:, None] * chord, axis=1) - jerk_size * span**2 / 8

        # Cross(v, v') is quadratic. Its only possible interior extremum
        # solves cross(v(0), jerk) + t*cross(v'(0), jerk) = 0.
        derivative = _cross(a, jerk)
        quadratic = _cross(acceleration[:, 0], jerk)
        critical = np.zeros_like(derivative)
        np.divide(-derivative, quadratic, out=critical, where=quadratic != 0)
        critical = np.clip(critical, 0, span)
        interior_cross = cross[:, 0] + derivative * critical + quadratic * critical**2 / 2
        upper_cross = np.maximum(abs(cross).max(axis=1), abs(interior_cross))
        steering_ok = (lower_speed > 0) & (upper_cross * vehicle.minimum_radius <= lower_speed**3)
        if not np.all(steering_ok) and depth == 6:
            return "unproven_steering_radius"

        centers = (u**3 * controls[0] + 3 * t * u**2 * controls[1]
                   + 3 * t**2 * u * controls[2] + t**3 * controls[3])
        tangent = velocity / speed[..., None]
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
        corners = centers[..., None, :] + tangent[..., None, :] * ends[:, None] + normal[..., None, :] * sides[:, None]
        sweeps = shapely.convex_hull(shapely.multipoints(corners.reshape(-1, 8, 2)))
        covered = shapely.covers(area, sweeps)
        if not np.all(covered):
            # A hull can leave a concave road although both oriented bodies
            # fit. Only a sampled body outside the road is a definite failure.
            bodies = shapely.polygons(corners[~covered].reshape(-1, 4, 2))
            if not np.all(shapely.covers(area, bodies)):
                return "swept_footprint"

        # For a corner C + offset*T, bound its second derivative using
        # |T''| <= |jerk|/v + 3*|acceleration|²/v². Enclose its trajectory
        # by the chord plus max |corner''|*span²/8.
        accel = np.linalg.norm(acceleration, axis=-1).max(axis=1)
        safe_speed = np.maximum(lower_speed, 1e-8)
        error = (accel + corner_radius * (jerk_size / safe_speed + 3 * (accel / safe_speed)**2)) * span**2 / 8
        if boundary is None:
            boundary = shapely.boundary(area)
        uncertain = ~steering_ok | ~covered | shapely.dwithin(boundary, sweeps, error)
        if not np.any(uncertain):
            return None
        a, b = intervals[uncertain].T
        mid = (a + b) / 2
        intervals = np.concatenate((np.column_stack((a, mid)), np.column_stack((mid, b))))
    return "unproven_swept_footprint"
