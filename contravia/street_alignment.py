"""The pilot's bounded cubic alignment and its global metre stations."""

import math
from itertools import pairwise

import numpy as np

ALIGNMENT = "centripetal-catmull-rom-1m-v1"
STATIONING = "gauss8-8-spans-v1"
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(8)
SUBDIVISIONS = 8


def cubics(p):
    """Runtime reconstruction. Keep each Bézier inside a 1 m capsule around its chord."""
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 2:
        return []
    delta = np.diff(p, axis=0)
    dt = np.sqrt(np.linalg.norm(delta, axis=1))
    v = delta / dt[:, None]
    m = np.vstack(
        [v[0], (v[:-1] * dt[1:, None] + v[1:] * dt[:-1, None]) / (dt[:-1] + dt[1:])[:, None], v[-1]]
    )
    if len(p) > 3 and np.array_equal(p[0], p[-1]):
        m[0] = m[-1] = (v[-1] * dt[0] + v[0] * dt[-1]) / (dt[0] + dt[-1])
    scale = np.ones(len(p))
    for j, chord in enumerate(delta):
        # Distance to a convex segment grows at most linearly on a ray from its endpoint.
        for k, sign, vec in ((j, 1, chord), (j + 1, -1, -chord)):
            h = sign * m[k] * dt[j] / 3
            t = np.clip(np.dot(h, vec) / np.dot(vec, vec), 0, 1)
            dist = np.linalg.norm(h - t * vec)
            if dist > 1:
                scale[k] = min(scale[k], 1 / dist)
    if np.array_equal(p[0], p[-1]):
        scale[0] = scale[-1] = min(scale[0], scale[-1])
    handles = m * scale[:, None] / 3
    return np.stack(
        (p[:-1], p[:-1] + dt[:, None] * handles[:-1], p[1:] - dt[:, None] * handles[1:], p[1:]), axis=1
    )


class Alignment:
    """Map global arc metres from the original OSM start to the full reconstructed curve."""

    def __init__(self, knots):
        curves = np.asarray(cubics(np.asarray(knots, dtype=float))).reshape(-1, 4, 2)
        self.start = np.asarray(knots[0], dtype=float)
        self.curves = curves
        delta = np.diff(curves, axis=1)
        self.derivatives = 3 * np.stack(
            (delta[:, 0], 2 * (delta[:, 1] - delta[:, 0]), delta[:, 2] - 2 * delta[:, 1] + delta[:, 0]),
            axis=1,
        )
        t = np.linspace(0, 1, SUBDIVISIONS + 1)
        lengths = self._integral(self.derivatives[:, None], t[:-1], t[1:])
        self._prefix = np.r_[0.0, np.cumsum(lengths.ravel())]
        self.length = float(self._prefix[-1])

    @staticmethod
    def _integral(derivative, lo, hi):
        half = (hi - lo) / 2
        t = ((hi + lo)[..., None] / 2 + half[..., None] * GAUSS_X)[..., None]
        a, b, c = (derivative[..., i, None, :] for i in range(3))
        return half * (np.linalg.norm(a + t * (b + t * c), axis=-1) @ GAUSS_W)

    def _station(self, span, t):
        if t == 1.0:
            # The stored prefix defines the end station. Reintegrating the
            # last part independently can round one value beyond it.
            return float(self._prefix[(span + 1) * SUBDIVISIONS])
        part = int(t * SUBDIVISIONS)
        return float(self._prefix[span * SUBDIVISIONS + part] + self._integral(
            self.derivatives[span], np.float64(part / SUBDIVISIONS), np.float64(t)
        ))

    def position(self, station: float) -> tuple[float, float]:
        """Evaluate a global arc station, in x/z metres."""
        positions, _ = self.sample([station])
        return tuple(positions[0])

    def sample(self, stations) -> tuple[np.ndarray, np.ndarray]:
        """Return (positions, unit tangents) as N×2 arrays in original OSM direction."""
        stations = np.asarray(stations, dtype=float)
        if stations.ndim != 1 or not np.all(np.isfinite(stations) & (0 <= stations) & (stations <= self.length)):
            raise ValueError("Stations must be a sequence of values within the edge")
        if not len(self.curves):
            return np.broadcast_to(self.start, (len(stations), 2)).copy(), np.zeros((len(stations), 2))

        part = np.minimum(np.searchsorted(self._prefix, stations, side="right") - 1, len(self._prefix) - 2)
        span, sub = np.divmod(part, SUBDIVISIONS)
        lo, hi = sub / SUBDIVISIONS, (sub + 1) / SUBDIVISIONS
        base = lo.copy()
        target = stations - self._prefix[part]
        derivative = self.derivatives[span]
        a, b, c = derivative.transpose(1, 0, 2)
        segment_length = self._prefix[part + 1] - self._prefix[part]
        fraction = np.clip(np.divide(target, segment_length, out=np.zeros_like(target), where=segment_length > 0),
                           0, 1)
        t = lo + (hi - lo) * fraction
        # Newton converges quickly on ordinary spans. The bracket covers stationary knots and sharp bends.
        for iteration in range(40):
            error = self._integral(derivative, base, t) - target
            active = (np.abs(error) > 1e-9) & (hi - lo > 1e-13)
            if not np.any(active):
                break
            lo, hi = np.where(active & (error < 0), t, lo), np.where(active & (error > 0), t, hi)
            u = t[:, None]
            speed = np.linalg.norm(a + u * (b + u * c), axis=1)
            step = np.divide(error, speed, out=np.full_like(error, np.inf), where=speed > 1e-12)
            candidate = t - step
            inside = (lo < candidate) & (candidate < hi)
            if iteration >= 8:
                inside &= (candidate > lo + (hi - lo) / 4) & (candidate < hi - (hi - lo) / 4)
            t = np.where(active, np.where(inside, candidate, (lo + hi) / 2), t)
        t = np.where(stations == self.length, 1.0, t)[:, None]
        u = 1 - t
        p, q, r, s = self.curves[span].transpose(1, 0, 2)
        positions = p + 3 * t * u**2 * (q - p) + 3 * t**2 * u * (r - p) + t**3 * (s - p)
        positions[stations == self.length] = s[stations == self.length]
        velocity = a + t * (b + t * c)
        speed = np.linalg.norm(velocity, axis=1)
        # At a stationary knot use the one-sided direction of its chord.
        stopped = speed < 1e-12
        velocity[stopped] = (s - p)[stopped]
        speed[stopped] = np.linalg.norm(velocity[stopped], axis=1)
        return positions, velocity / speed[:, None]

    @staticmethod
    def _point(curve, t):
        u = 1 - t
        p = curve[0]
        return p + np.array([3 * t * u**2, 3 * t**2 * u, t**3]) @ (curve[1:] - p)

    def stations(self, step: float, start: float = 0.0, end: float | None = None) -> tuple[float, ...]:
        """Return the two cuts and all multiples of step strictly between them."""
        end = self.length if end is None else end
        if not (math.isfinite(step) and step > 0 and 0 <= start <= end <= self.length):
            raise ValueError("Invalid station step or interval")
        if start == end:
            return (start,)
        return (start, *(i * step for i in range(math.floor(start / step) + 1, math.ceil(end / step))
                         if start < i * step < end), end)

    def spans(self, bounds) -> tuple[tuple[float, float], ...]:
        """Return intervals inside an x/z rectangle. Interior endpoints are cut continuations."""
        low, high = np.asarray(bounds[:2]), np.asarray(bounds[2:])
        result = []
        for i, curve in enumerate(self.curves):
            if np.any(curve.max(axis=0) < low) or np.any(curve.min(axis=0) > high):
                continue
            p, q, r, s = curve
            coeff = [s - p + 3 * (q - r), 3 * ((r - q) - (q - p)), 3 * (q - p)]
            cuts = [0.0, 1.0]
            for boundary in (low, high):
                for axis in range(2):
                    roots = np.roots([*(c[axis] for c in coeff), p[axis] - boundary[axis]])
                    cuts.extend(float(t.real) for t in roots if abs(t.imag) < 1e-10 and 0 < t.real < 1)
            cuts.sort()
            for a, b in pairwise(cuts):
                point = self._point(curve, (a + b) / 2)
                if b - a <= 1e-12 or not np.all((low <= point) & (point <= high)):
                    continue
                start = self._station(i, a)
                end = self._station(i, b)
                if result and abs(result[-1][1] - start) < 1e-8:
                    result[-1] = (result[-1][0], end)
                else:
                    result.append((start, end))
        return tuple(result)
