"""Check packed movement geometry against the stock vehicle envelope."""

from dataclasses import dataclass
from math import tan

import numpy as np
import shapely


@dataclass(frozen=True)
class Envelope:
    """Vehicle dimensions relative to the rear axle, in metres."""

    front: float
    rear: float
    half_width: float
    minimum_radius: float


def stock_car(margin=0.10):
    """Use the same stock model and steering limit as stream play."""
    from manifoldx.modeling.assets.car import CarParams

    from contravia.rules.handling import HANDLING

    car = CarParams()
    front = car.wheelbase + car.front_overhang
    return Envelope(front + margin, car.length - front + margin, car.width / 2 + margin,
                    car.wheelbase / tan(HANDLING["moderno"].max_steer))


def check_movement(controls, area, vehicle):
    """Report steering and swept footprint failures in the horizontal plane."""
    controls = np.asarray(controls)
    delta = np.diff(controls, axis=0)
    # This derivative bound limits station separation to 25 cm even when a
    # cubic travels faster near one end than in the middle.
    steps = max(2, int(np.ceil(12 * np.linalg.norm(delta, axis=1).max())))
    t = np.linspace(0, 1, steps + 1)[:, None]
    u = 1 - t
    centers = u**3 * controls[0] + 3 * t * u**2 * controls[1] + 3 * t**2 * u * controls[2] + t**3 * controls[3]
    velocity = 3 * (u**2 * delta[0] + 2 * t * u * delta[1] + t**2 * delta[2])
    acceleration = 6 * (u * (delta[1] - delta[0]) + t * (delta[2] - delta[1]))
    speed = np.linalg.norm(velocity, axis=1)
    if np.any(speed < 1e-8):
        return "stationary_tangent"
    cross = abs(velocity[:, 0] * acceleration[:, 1] - velocity[:, 1] * acceleration[:, 0])
    if np.any(cross * vehicle.minimum_radius > speed**3):
        return "steering_radius"
    tangent = velocity / speed[:, None]
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    ends = np.array([vehicle.front, vehicle.front, -vehicle.rear, -vehicle.rear])
    sides = vehicle.half_width * np.array([-1, 1, 1, -1])
    corners = centers[:, None] + tangent[:, None] * ends[:, None] + normal[:, None] * sides[:, None]
    consecutive = np.concatenate((corners[:-1], corners[1:]), axis=1)
    sweeps = shapely.convex_hull(shapely.multipoints(consecutive))
    if not np.all(shapely.covers(area, sweeps)):
        return "swept_footprint"
    return None
