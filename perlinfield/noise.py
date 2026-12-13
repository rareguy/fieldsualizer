"""Vectorised port of FastNoise's ``PerlinFractal`` (FBM) noise.

Defaults match the C++ project: 3 octaves, frequency 0.01, lacunarity 2, gain 0.5,
quintic interpolation. The permutation table is generated from numpy's RNG, so a
given seed gives a stable field in Python but not the same field as the C++ build.
"""
from __future__ import annotations

import numpy as np

_GRAD_X = np.array([1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0], dtype=np.float64)
_GRAD_Y = np.array([1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1], dtype=np.float64)
_GRAD_Z = np.array([0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1], dtype=np.float64)

_LIMIT = 1e9


def _quintic(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def _sanitize(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=_LIMIT, neginf=-_LIMIT)
    return np.clip(a, -_LIMIT, _LIMIT)


class PerlinFractal:
    def __init__(self, seed: int, octaves: int = 3, frequency: float = 0.01,
                 lacunarity: float = 2.0, gain: float = 0.5):
        perm = np.random.default_rng(int(seed)).permutation(256).astype(np.int64)
        self.perm = np.concatenate([perm, perm])
        self.perm12 = self.perm % 12
        self.octaves = octaves
        self.frequency = frequency
        self.lacunarity = lacunarity
        self.gain = gain
        amp, total = gain, 1.0
        for _ in range(1, octaves):
            total += amp
            amp *= gain
        self.bounding = 1.0 / total

    # -- single octave -------------------------------------------------
    def _single3(self, offset, x, y, z):
        perm, perm12 = self.perm, self.perm12
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        z0 = np.floor(z).astype(np.int64)
        xd0, yd0, zd0 = x - x0, y - y0, z - z0
        xd1, yd1, zd1 = xd0 - 1, yd0 - 1, zd0 - 1
        xs, ys, zs = _quintic(xd0), _quintic(yd0), _quintic(zd0)

        def grad(ix, iy, iz, dx, dy, dz):
            idx = perm12[(ix & 255) + perm[(iy & 255) + perm[(iz & 255) + offset]]]
            return dx * _GRAD_X[idx] + dy * _GRAD_Y[idx] + dz * _GRAD_Z[idx]

        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
        xf00 = _lerp(grad(x0, y0, z0, xd0, yd0, zd0), grad(x1, y0, z0, xd1, yd0, zd0), xs)
        xf10 = _lerp(grad(x0, y1, z0, xd0, yd1, zd0), grad(x1, y1, z0, xd1, yd1, zd0), xs)
        xf01 = _lerp(grad(x0, y0, z1, xd0, yd0, zd1), grad(x1, y0, z1, xd1, yd0, zd1), xs)
        xf11 = _lerp(grad(x0, y1, z1, xd0, yd1, zd1), grad(x1, y1, z1, xd1, yd1, zd1), xs)
        return _lerp(_lerp(xf00, xf10, ys), _lerp(xf01, xf11, ys), zs)

    def _single2(self, offset, x, y):
        perm, perm12 = self.perm, self.perm12
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        xd0, yd0 = x - x0, y - y0
        xd1, yd1 = xd0 - 1, yd0 - 1
        xs, ys = _quintic(xd0), _quintic(yd0)

        def grad(ix, iy, dx, dy):
            idx = perm12[(ix & 255) + perm[(iy & 255) + offset]]
            return dx * _GRAD_X[idx] + dy * _GRAD_Y[idx]

        x1, y1 = x0 + 1, y0 + 1
        xf0 = _lerp(grad(x0, y0, xd0, yd0), grad(x1, y0, xd1, yd0), xs)
        xf1 = _lerp(grad(x0, y1, xd0, yd1), grad(x1, y1, xd1, yd1), xs)
        return _lerp(xf0, xf1, ys)

    # -- public API ----------------------------------------------------
    def noise3(self, x, y=0.0, z=0.0):
        """3D fractal Perlin noise, roughly in [-1, 1]. Accepts scalars or arrays."""
        x, y, z = np.broadcast_arrays(_sanitize(x), _sanitize(y), _sanitize(z))
        x, y, z = x * self.frequency, y * self.frequency, z * self.frequency
        total = self._single3(int(self.perm[0]), x, y, z)
        amp = 1.0
        for i in range(1, self.octaves):
            x, y, z = x * self.lacunarity, y * self.lacunarity, z * self.lacunarity
            amp *= self.gain
            total = total + self._single3(int(self.perm[i]), x, y, z) * amp
        out = total * self.bounding
        return float(out) if out.ndim == 0 else out

    def noise2(self, x, y):
        """2D fractal Perlin noise (FastNoise ``GetNoise(x, y)``)."""
        x, y = np.broadcast_arrays(_sanitize(x), _sanitize(y))
        x, y = x * self.frequency, y * self.frequency
        total = self._single2(int(self.perm[0]), x, y)
        amp = 1.0
        for i in range(1, self.octaves):
            x, y = x * self.lacunarity, y * self.lacunarity
            amp *= self.gain
            total = total + self._single2(int(self.perm[i]), x, y) * amp
        out = total * self.bounding
        return float(out) if out.ndim == 0 else out


def _lerp(a, b, t):
    return a + t * (b - a)
