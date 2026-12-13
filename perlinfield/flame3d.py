"""3D flame variations and fractal helpers shared by the ``field`` and ``flow`` sketches.

Port of art-automata/field/src/flame.h and flow/src/flame.h, vectorised over many points.
A point set is a tuple ``(x, y, z)`` of numpy arrays.
"""
from __future__ import annotations

import math

import numpy as np

PI = math.pi
NAMES = [
    "sinusoidal", "spiral", "swirl", "hyperbolic", "wave", "popcorn", "horseshoe",
    "handkerchief", "diamond", "cosine", "polar", "heart", "disc", "julia", "ex",
    "spherical", "power", "bent", "exponential",
]


def _geom(x, y, z):
    safe_x = np.where(x == 0, 1.0, x)
    R = np.sqrt(x * x + y * y + z * z)
    R1 = np.sqrt(x * x + y * y)
    R2 = np.sqrt(x * x + z * z)
    O = np.tan(y / safe_x)
    O2 = np.tan(z / safe_x)
    return R, R1, R2, O, O2


def _safe(R):
    return np.where(R == 0, 1.0, R)


def sinusoidal(x, y, z, aff):
    return np.sin(x), np.sin(y), np.sin(z)


def spherical(x, y, z, aff):
    k = 1 / (x * x + y * y + z * z)
    return x * k, y * k, z * k


def spiral(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    k = 1 / _safe(R)
    return k * (np.cos(O) + np.sin(R)), k * (np.sin(O) - np.cos(R)), k * (np.cos(O2) + np.sin(R))


def swirl(x, y, z, aff):
    R = np.sqrt(x * x + y * y + z * z)
    r2 = R * R
    return (x * np.sin(r2) - y * np.cos(r2), x * np.cos(r2) + y * np.sin(r2),
            x * np.cos(r2) - z * np.sin(r2))


def disc(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    return O / PI * np.sin(PI * R), O / PI * np.cos(PI * R), O2 / PI * np.cos(PI * R)


def hyperbolic(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    return np.sin(O) / _safe(R), R * np.cos(O), np.sin(O2) / R


def julia(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    s = np.sqrt(R)
    return s * np.cos(O / 2), s * np.sin(O / 2), s * np.sin(O2 / 2)


def wave(x, y, z, aff):
    return (x + aff[1] * np.sin(y / (aff[2] ** 2)), y + aff[3] * np.sin(x / (aff[4] ** 2)),
            z + aff[5] * np.sin(z / (aff[6] ** 2)))


def popcorn(x, y, z, aff):
    return (x + aff[1] * np.sin(np.tan(3 * y)), y + aff[2] * np.sin(np.tan(3 * z)),
            z + aff[3] * np.sin(np.tan(3 * x)))


def horseshoe(x, y, z, aff):
    R = np.sqrt(x * x + y * y + z * z)
    k = 1 / _safe(R)
    return k * (x - y) * (x + y), k * 2 * x * y, k * (x - z) * (x + z)


def polar(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    return O / PI, R - 1, O2 / PI


def handkerchief(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    return R * np.sin(O + R), R * np.cos(O - R), R * np.sin(O2 + R)


def heart(x, y, z, aff):
    R, R1, R2, O, O2 = _geom(x, y, z)
    return R * np.sin(O * R1), R * -np.cos(O * R1), R * -np.cos(O2 * R2)


def diamond(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    return np.sin(O) * np.cos(R), np.cos(O) * np.sin(R), np.sin(O2) * np.cos(R)


def ex(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    p0, p1, p2, p3 = np.sin(O + R), np.cos(O - R), np.sin(O2 + R), np.cos(O2 - R)
    return R * (p0 ** 3 + p1 ** 3), R * (p0 ** 3 - p1 ** 3), R * (p2 ** 3 - p3 ** 3)


def cosine(x, y, z, aff):
    return np.cos(PI * x) * np.cosh(y), -np.sin(PI * x) * np.sinh(y), np.sin(x)


def power(x, y, z, aff):
    R, _, _, O, O2 = _geom(x, y, z)
    k = np.power(R, np.sin(O))
    return k * np.cos(O), k * np.sin(O), k * np.cos(O2)


def bent(x, y, z, aff):
    xp, yp = x >= 0, y >= 0
    nx = np.where(xp, x, np.where(yp, 2 * x, 2 * x))
    ny = np.where(yp, y, y / 2)
    nz = np.where(xp & yp, z, np.where(~xp & yp, 2 * z, np.where(xp & ~yp, z / 2, z)))
    return nx, ny, nz


def exponential(x, y, z, aff):
    return (np.exp(x - 1) * np.cos(PI * y), np.exp(x - 1) * np.sin(PI * y),
            np.exp(y - 1) * np.sin(PI * z))


VARIATIONS = {n: globals()[n] for n in NAMES}


def affine(v, a):
    x, y, z = v
    return (x * a[0] + y * a[1] + z * a[2] + a[3],
            x * a[4] + y * a[5] + z * a[6] + a[7],
            x * a[8] + y * a[9] + z * a[10] + a[11])


def rand_variation(rng):
    return NAMES[int(rng.uniform(0, len(NAMES) - 0.01))]


class Func:
    """One IFS function: a weighted sum of variations, followed by a post affine map."""

    def __init__(self, rng, available):
        n = int(rng.uniform(1, 8))
        self.post_mag = np.array([rng.uniform(0, 1.2) for _ in range(12)])
        self.post_sign = np.array([float(rng.sign()) for _ in range(12)])
        self.aff_mag = np.array([rng.uniform(0, 1.2) for _ in range(12)])
        self.aff_sign = np.array([float(rng.sign()) for _ in range(12)])
        self.set_mags(self.aff_mag, self.post_mag)
        self.vars = [available[int(rng.uniform(0, len(available) - 0.01))] if available
                     else rand_variation(rng) for _ in range(n)]
        self.weight = [0.0] * n
        total = 0.0
        while total < 1:
            self.weight[int(rng.uniform(0, n))] += 0.05
            total += 0.05

    def set_mags(self, aff_mag, post_mag):
        """Replace the coefficient magnitudes (signs stay), e.g. when morphing between epochs."""
        self.aff = self.aff_sign * aff_mag
        self.post = self.post_sign * post_mag

    def resolve(self, v):
        a = affine(v, self.aff)
        sx = sy = sz = 0.0
        for name, w in zip(self.vars, self.weight):
            vx, vy, vz = VARIATIONS[name](a[0], a[1], a[2], self.aff)
            sx, sy, sz = sx + w * vx, sy + w * vy, sz + w * vz
        return affine((sx, sy, sz), self.post)


class Fract:
    """A 3D IFS with many parallel chains (the C++ walks one chain; same distribution)."""

    BURN_IN = 20

    def __init__(self, rng, available, base_hues, chains):
        n = int(rng.uniform(2, 15))
        self.funcs, self.weights, self.hues, self.sats = [], [0.0] * n, [], []
        for _ in range(n):
            self.funcs.append(Func(rng, available))
            self.hues.append(base_hues[int(rng.uniform(0, len(base_hues)))])
            self.sats.append(rng.uniform(0, 1.0))
        total, inc = 0.0, 0.5
        while total < 0.99:
            self.weights[int(rng.uniform(0, n))] += inc
            total += inc
            inc /= 2
        self.cum = np.cumsum(self.weights)
        self.final = Func(rng, available)
        self.hues_a, self.sats_a = np.array(self.hues), np.array(self.sats)
        self.chains = chains
        self.reset(rng.g)

    def all_funcs(self):
        return self.funcs + [self.final]

    def mags(self):
        """(affine, post) magnitudes of every function, final one last: two (n, 12) arrays."""
        fs = self.all_funcs()
        return np.array([f.aff_mag for f in fs]), np.array([f.post_mag for f in fs])

    def set_mags(self, aff, post):
        for f, a, p in zip(self.all_funcs(), aff, post):
            f.set_mags(a, p)

    def reset(self, g):
        """Start the chains afresh from random points drawn from ``g``, then burn in."""
        self.g = g
        self.x, self.y, self.z = (g.uniform(-1, 1, self.chains) for _ in range(3))
        self.hue = np.zeros(self.chains)
        self.sat = np.zeros(self.chains)
        for _ in range(self.BURN_IN):
            self.step()

    def step(self):
        g, n = self.g, self.x.size
        pick = np.searchsorted(self.cum, g.random(n), side="left")
        pick[pick >= len(self.cum)] = 0
        self.hue = (self.hue + self.hues_a[pick]) / 2
        self.sat = (self.sat + self.sats_a[pick]) / 2
        nx, ny, nz = np.empty(n), np.empty(n), np.empty(n)
        with np.errstate(all="ignore"):
            for fi in np.unique(pick):
                m = pick == fi
                nx[m], ny[m], nz[m] = self.funcs[int(fi)].resolve((self.x[m], self.y[m], self.z[m]))
            self.x, self.y, self.z = self.final.resolve((nx, ny, nz))
            bad = ~(np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.z))
            bad |= (np.abs(self.x) > 1e8) | (np.abs(self.y) > 1e8) | (np.abs(self.z) > 1e8)
        if bad.any():
            m = int(bad.sum())
            self.x[bad], self.y[bad], self.z[bad] = (g.uniform(-1, 1, m) for _ in range(3))
        return self.x, self.y, self.z
