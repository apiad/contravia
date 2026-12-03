"""Follow the crossing centerline with the production steering and powertrain."""

import math

import numpy as np
from manifoldx.modeling.assets.car import CarParams

from contravia.car import Controls
from contravia.rules.handling import HANDLING

WHEELBASE = CarParams().wheelbase
MAX_STEER = HANDLING["moderno"].max_steer


def drive(state, path, index):
    point = np.array([state.x, state.z])
    stop = min(len(path), index + 9)
    index += int(np.linalg.norm(path[index:stop] - point, axis=1).argmin())
    speed = abs(state.speed)
    lookahead = max(3.5, min(9.0, 0.65 * speed))
    target = min(len(path) - 1, index + max(2, round(lookahead)))
    dx, dz = path[target] - point
    error = math.remainder(math.atan2(dz, dx) - state.yaw, math.tau)
    steer = math.atan2(2 * WHEELBASE * math.sin(error), max(0.1, math.hypot(dx, dz))) / MAX_STEER
    window = path[index:min(len(path), index + 20):2]
    dx, dz = np.diff(window, axis=0).T
    angle = np.unwrap(np.arctan2(dz, dx))
    curvature = np.max(np.abs(np.diff(angle))) / 2 if len(angle) > 1 else 0
    target_speed = min(12.0, math.sqrt(2.1 / max(0.01, curvature)))
    return Controls(
        throttle=max(0.0, min(1.0, (target_speed - speed) * 0.55)),
        brake=max(0.0, min(1.0, (speed - target_speed - 0.15) * 0.55)),
        steer=max(-1.0, min(1.0, steer)),
        handbrake=False,
    ), index
