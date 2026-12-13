"""Vectorised port of the flame variation library (flame/*.hpp and variations.h).

The C++ project ships two slightly different dialects of the same library:

* ``"flame"``: ``flame/*.hpp``, used by the fractal sketch.
* ``"field"``: ``variations.h``, used by the perlin flow-field sketch. It swaps the
  meaning of the polar angle helpers, uses wider parameter ranges, drops a dozen
  variations and adds noise based truncations.

``FlameContext`` holds the randomised global parameters (A..F, curl, trochoid...) that
the C++ code kept in globals, plus the registries of named functions.
"""
from __future__ import annotations

import math

import numpy as np

from ..rng import Rng

PI = math.pi


def _a(v):
    return np.asarray(v, dtype=np.float64)


# ----------------------------------------------------------------------------
# context
# ----------------------------------------------------------------------------
class FlameContext:
    def __init__(self, rng: Rng, style: str = "flame", noise=None):
        if style not in ("flame", "field"):
            raise ValueError("style must be 'flame' or 'field'")
        self.style = style
        self.rng = rng
        self.noise = noise                  # PerlinFractal, needed by noise based functions
        self.g = np.random.default_rng(rng.seed + 1)   # stream for per-element randomness
        self.noise_scale = 1.0
        self.coord_scale = 1.0
        u = rng.uniform
        self.discard_chance = u(0, 100)
        self.trochoid_b = u(1.0, PI)
        self.trochoid_h = u(1.0, 6.0)
        if style == "flame":
            self.A, self.B = u(-1.5, 1.5), u(-1.5, 1.5)
            self.C = rng.normal(0.5, 0.2) * rng.sign()
            self.D, self.E, self.F = u(-1.5, 1.5), u(-1.5, 1.5), u(-1.5, 1.5)
            self.curl_p1, self.curl_p2 = u(-0.3, 0.3), u(-0.3, 0.3)
            self.hcycloid_a, self.hcycloid_b = u(math.sqrt(2), 1.0), u(1.0 / 3.0, 3.0)
        else:
            self.A, self.B = u(-5, 5), u(-5, 5)
            self.C = rng.normal(0.5, 0.2) * rng.sign()
            self.D, self.E, self.F = u(-5, 5), u(-5, 5), u(-5, 5)
            self.curl_p1, self.curl_p2 = u(-5, 5), u(-5, 5)
            # the C++ code writes rd(1/3, 3) with integer division, so the lower bound is 0
            self.hcycloid_a, self.hcycloid_b = u(math.sqrt(2), 5), u(0, 3)
        self.fan_t = PI * self.C * self.C
        self.ecycloid_a, self.ecycloid_b = u(1, 4), u(1, 3)

        self.variations = {n: VARIATIONS[n] for n in _variation_names(style)}
        self.extrapolations = {n: EXTRAPOLATIONS[n] for n in EXTRAPOLATION_NAMES}
        self.truncations = {n: TRUNCATIONS[n] for n in _truncation_names(style)}
        self.transformations = {n: TRANSFORMATIONS[n] for n in _transformation_names(style)}
        self.operations = ["+", "-", "*"] if style == "flame" else ["+", "-", "*", "/"]

    # polar angle helpers: the two dialects use opposite argument orders
    def O(self, x, y):
        return np.arctan2(x, y) if self.style == "flame" else np.arctan2(y, x)

    def PHI(self, x, y):
        return np.arctan2(y, x) if self.style == "flame" else np.arctan2(x, y)

    def rand(self, shape):
        return self.g.random(shape)

    # the C++ std::map iterates alphabetically, so random picks index into a sorted list
    def rand_variation(self):
        return self._pick(self.variations)

    def rand_extrapolation(self):
        return self._pick(self.extrapolations)

    def rand_truncation(self):
        return self._pick(self.truncations)

    def rand_transformation(self):
        return self._pick(self.transformations)

    def rand_operation(self):
        return self.rng.choice(self.operations)

    def _pick(self, registry):
        names = sorted(registry)
        return names[self.rng.randint(0, len(names) - 1)]


# ----------------------------------------------------------------------------
# variations: f(ctx, x, y, w) -> (x', y')
# ----------------------------------------------------------------------------
def _r(x, y):
    return np.sqrt(x * x + y * y)


def sinusoidal(c, x, y, w):
    return w * np.sin(x), w * np.sin(y)


def hyperbolic(c, x, y, w):
    r = _r(x, y) + 1.0e-10
    th = np.arctan2(x, y)
    return w * np.sin(th) / r, w * np.cos(th) * r


def pdj(c, x, y, w):
    return w * (np.sin(c.A * y) - np.cos(c.B * x)), w * (np.sin(c.C * x) - np.cos(c.D * y))


def julia(c, x, y, w):
    r = w * np.sqrt(_r(x, y))
    th = 0.5 * np.arctan2(x, y) + np.floor(2.0 * c.rand(np.shape(x))) * PI
    return r * np.cos(th), r * np.sin(th)


def sech(c, x, y, w):
    d = np.cos(2.0 * y) + np.cosh(2.0 * x)
    d = np.where(d != 0, w * 2.0 / d, d)
    return d * np.cos(y) * np.cosh(x), -d * np.sin(y) * np.sinh(x)


def linear(c, x, y, w):
    return x * w, y * w


def spherical(c, x, y, w):
    k = w * (1.0 / (x * x + y * y))
    return k * x, k * y


def swirl(c, x, y, w):
    r2 = x * x + y * y
    return w * (x * np.sin(r2) - y * np.cos(r2)), w * (x * np.cos(r2) + y * np.sin(r2))


def polar(c, x, y, w):
    return w * c.O(x, y) / PI, w * (_r(x, y) - 1)


def disc(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    return w * (o / PI * np.sin(PI * r)), w * (o / PI * np.cos(PI * r))


def heart(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    return w * (r * np.sin(o * r)), w * (r * -np.cos(o * r))


def spiral(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    return w * ((1.0 / r) * (np.cos(o) + np.sin(r))), w * ((1.0 / r) * (np.sin(o) - np.cos(r)))


def ex(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    p0, p1 = np.sin(o + r), np.cos(o - r)
    return w * (r * (p0 ** 3 + p1 ** 3)), w * (r * (p0 ** 3 - p1 ** 3))


def bent(c, x, y, w):
    xx = np.where(x >= 0, x, 2 * x)
    yy = np.where(y >= 0, y, y / 2)
    return w * xx, w * yy


def waves(c, x, y, w):
    return w * (x + c.B * np.sin(y / (c.C * c.C))), w * (y + c.E * np.sin(x / (c.F * c.F)))


def fisheye(c, x, y, w):
    k = 2 / (_r(x, y) + 1)
    return w * (k * y), w * (k * x)


def popcorn(c, x, y, w):
    return w * (x + c.C * np.sin(np.tan(3 * y))), w * (y + c.F * np.sin(np.tan(3 * x)))


def exponential(c, x, y, w):
    e = np.exp(x - 1)
    return w * (e * np.cos(PI * y)), w * (e * np.sin(PI * y))


def cosine(c, x, y, w):
    return w * (np.cos(PI * x) * np.cosh(y)), w * (-np.sin(PI * x) * np.sinh(y))


def rings(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    c2 = c.C * c.C
    mul = np.fmod(r + c2, 2 * c2) - c2 + r * (1 - c2)
    return w * (mul * np.cos(o)), w * (mul * np.sin(o))


def fan(c, x, y, w):
    r, o, t = _r(x, y), c.O(x, y), c.fan_t
    ang = np.where(np.fmod(o + c.F, t) > t / 2, o - t / 2, o + t / 2)
    return w * (r * np.cos(ang)), w * (r * np.sin(ang))


def curl(c, x, y, w):
    t1 = 1 + c.curl_p1 * x + c.curl_p2 * (x * x - y * y)
    t2 = c.curl_p1 * y + 2 * c.curl_p2 * x * y
    k = 1 / (t1 * t1 + t2 * t2)
    return w * (k * (x * t1 + y * t2)), w * (k * (y * t1 - x * t2))


def rectangles(c, x, y, w):
    p = c.C
    return w * ((2 * np.floor(x / p) + 1) * p - x), w * ((2 * np.floor(y / p) + 1) * p - y)


def horseshoe(c, x, y, w):
    k = 1 / _r(x, y)
    return w * (k * (x - y) * (x + y)), w * (k * 2 * x * y)


def handkerchief(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    return w * (r * np.sin(o + r)), w * (r * np.cos(o - r))


def diamond(c, x, y, w):
    r, o = _r(x, y), c.O(x, y)
    return w * (np.sin(o) * np.cos(r)), w * (np.cos(o) * np.sin(r))


def power(c, x, y, w):
    o = c.O(x, y)
    r = np.power(_r(x, y), np.sin(o))
    return w * (r * np.cos(o)), w * (r * np.sin(o))


def bubble(c, x, y, w):
    r = 4 / (x * x + y * y + 4)
    return w * (r * x), w * (r * y)


def tangent(c, x, y, w):
    return w * (np.sin(x) / np.cos(y)), w * np.tan(y)


def cross(c, x, y, w):
    r = np.sqrt(1 / np.power(x * x - y * y, 2))
    return w * (r * x), w * (r * y)


def blob(c, x, y, w):
    def m(v):
        return (v + 1.5) / 3.0 * 0.4 + 0.8
    p1, p2, p3 = m(c.A), m(c.B), m(c.C)
    r, o = _r(x, y), c.O(x, y)
    mult = p2 + (p1 - p2) * 0.5 * (np.sin(p3 * o) + 1)
    return w * (np.cos(o) * r * mult), w * (np.sin(o) * r * mult)


def ngon(c, x, y, w):
    p1, p2, p3, p4 = 2.0, 2 * PI / 9, 5.0, 1.0
    phi = c.PHI(x, y)
    t3 = phi - p2 * np.floor(phi / p2)
    t4 = np.where(t3 > p2 / 2, t3, t3 - p2)
    k = (p3 * (1 / np.cos(t4) - 1) + p4) / np.power(_r(x, y), p1)
    return w * (x * k), w * (y * k)


def secant(c, x, y, w):
    return w * x, w * (1 / np.cos(_r(x, y)))


def hyperpdj(c, x, y, w):
    a, b = pdj(c, x, y, w), hyperbolic(c, x, y, w)
    return a[0] + b[0], a[1] + b[1]


def hyperjulia(c, x, y, w):
    a, b = julia(c, x, y, w), hyperbolic(c, x, y, w)
    return a[0] - b[0], a[1] - b[1]


def sechpdj(c, x, y, w):
    a, b = sech(c, x, y, w), pdj(c, x, y, w)
    return a[0] * b[0], a[1] * b[1]


def julofhyp(c, x, y, w):
    hx, hy = hyperbolic(c, x, y, w)
    return julia(c, hx, hy, w)


def spherewaves(c, x, y, w):
    wx, wy = waves(c, x, y, w)
    return spherical(c, wx, wy, w)


def juspiral(c, x, y, w):
    sx, sy = spiral(c, x, y, w)
    return julia(c, sx, sy, w)


def spherecorn(c, x, y, w):
    px, py = popcorn(c, x, y, w)
    return spherical(c, px, py, w)


def nspiral(c, x, y, w):
    sx, sy = spiral(c, x, y, w)
    return ngon(c, sx, sy, w)


def wavecant(c, x, y, w):
    a, b = waves(c, x, y, w), secant(c, x, y, w)
    return a[0] - b[0], a[1] - b[1]


VARIATIONS = {f.__name__: f for f in (
    sinusoidal, hyperbolic, pdj, julia, sech, linear, spherical, swirl, polar, disc, heart,
    spiral, ex, bent, waves, fisheye, popcorn, exponential, cosine, rings, fan, curl,
    rectangles, horseshoe, handkerchief, diamond, power, bubble, tangent, cross,
    blob, ngon, secant, hyperpdj, hyperjulia, sechpdj, julofhyp, spherewaves, juspiral,
    spherecorn, nspiral, wavecant,
)}

_COMMON_VARIATIONS = [
    "rectangles", "curl", "fan", "rings", "cosine", "julia", "sinusoidal", "sech", "hyperbolic",
    "pdj", "spherical", "linear", "swirl", "polar", "heart", "disc", "spiral", "ex", "bent",
    "waves", "fisheye", "popcorn", "exponential", "horseshoe", "handkerchief", "diamond",
    "power", "bubble", "tangent", "cross",
]
_FLAME_ONLY_VARIATIONS = [
    "blob", "ngon", "secant", "hyperpdj", "hyperjulia", "sechpdj", "julofhyp", "spherewaves",
    "juspiral", "spherecorn", "nspiral", "wavecant",
]


def _variation_names(style):
    return _COMMON_VARIATIONS + (_FLAME_ONLY_VARIATIONS if style == "flame" else [])


# ----------------------------------------------------------------------------
# extrapolations: f(ctx, n, w) -> (x, y), scalar in, vector out
# ----------------------------------------------------------------------------
def cissoid(c, n, w):
    s2 = 2 * np.sin(n) ** 2
    return w * s2, w * (s2 * np.tan(n))


def kampyle(c, n, w):
    sec = 1 / np.sin(n)
    return w * sec, w * (np.tan(n) * sec)


def astroid(c, n, w):
    return w * np.sin(n) ** 3, w * np.cos(n) ** 3


def hyperbole(c, n, w):
    return w * (1 / np.sin(n)), w * np.tan(n)


def superformula(c, n, w):
    a = b = n1 = 1.0
    m, n2, n3 = 6.0, 7.0, 8.0
    f1 = np.power(np.abs(np.cos(m * n / 4) / a), n2)
    f2 = np.power(np.abs(np.sin(m * n / 4) / b), n3)
    fr = np.power(f1 + f2, -1 / n1)
    return w * (np.cos(n) * fr), w * (np.sin(n) * fr)


def cartesianXY(c, n, w):
    shape = np.shape(n)
    offx = np.where(c.rand(shape) < 0.5, -1.0, 1.0)
    offy = np.where(c.rand(shape) < 0.5, -1.0, 1.0)
    return n * w * offx, n * w * offy


def polarXY(c, n, w):
    return w * np.cos(PI * 2 * n), w * np.sin(PI * 2 * n)


def copy(c, n, w):
    return n * w, n * w


def archispiral(c, n, w):
    return w * (n * np.cos(n)), w * (n * np.sin(n))


def cycloid(c, n, w):
    return w * (np.cos(n) * 2 * np.cos(2 * n) + 1), w * (np.sin(n) * 2 * np.sin(2 * n) + 1)


def folium(c, n, w):
    d = np.power(n, 3) + 1
    return w * (3 * n / d), w * (3 * n * n / d)


def epitrochoid(c, n, w):
    a, b, h = 16.0, c.trochoid_b, c.trochoid_h
    return (w * ((a + b) * np.cos(n) - h * np.cos(n * (a + b) / b)),
            w * ((a + b) * np.sin(n) - h * np.sin(n * (a + b) / b)))


def hypotrochoid(c, n, w):
    a, b, h = 16.0, c.trochoid_b, c.trochoid_h
    return (w * ((a - b) * np.cos(n) + h * np.cos(n * (a - b) / b)),
            w * ((a - b) * np.sin(n) - h * np.sin(n * (a - b) / b)))


def quadratrix(c, n, w):
    sinc = np.sin(n) / n
    return w * (2 * np.cos(n) / (PI * sinc)), w * (2 * np.sin(n) / (PI * sinc))


def lituus(c, n, w):
    return w * (np.cos(n) / np.sqrt(n)), w * (np.sin(n) / np.sqrt(n))


def neoid(c, n, w):
    return w * (np.cos(n) * (n + 1)), w * (np.sin(n) * (n + 1))


def sextic(c, n, w):
    k = np.power(np.cos(n / 3), 3)
    return w * (k * np.cos(n)), w * (np.sin(n) * k)


def eightcurve(c, n, w):
    return w * np.sin(n), w * (np.sin(n) * np.cos(n))


def epicycloid(c, n, w):
    a, b = c.ecycloid_a, c.ecycloid_b
    return (w * ((a + b) * np.cos(n) - b * np.cos(n * (a + b) / b)),
            w * ((a + b) * np.sin(n) - b * np.sin(n * (a + b) / b)))


def hypocycloid(c, n, w):
    a, b = c.hcycloid_a, c.hcycloid_b
    return (w * ((a - b) * np.cos(n) + b * np.cos(n * (a - b) / b)),
            w * ((a - b) * np.sin(n) - b * np.sin(n * (a - b) / b)))


def trisectrix(c, n, w):
    k = (n * n - 3) / (n * n + 1)
    return w * k, w * (n * k)


def quadrifolium(c, n, w):
    return w * (np.sin(2 * n) * np.cos(n)), w * (np.sin(n) * np.sin(2 * n))


def tschirnhausen(c, n, w):
    return w * (1 - 3 * n * n), w * (n * (3 - n * n))


def cornoid(c, n, w):
    return w * ((1 - 2 * np.sin(n) ** 2) * np.cos(n)), w * (np.sin(n) * (2 * np.cos(n) ** 2 + 1))


def fishcurve(c, n, w):
    return w * (np.cos(n) - np.sin(n) ** 2 / math.sqrt(2)), w * (np.sin(n) * np.cos(n))


def ranunculoid(c, n, w):
    return w * (6 * np.cos(n) - np.cos(6 * n)), w * (6 * np.sin(n) - np.sin(6 * n))


EXTRAPOLATIONS = {f.__name__: f for f in (
    cissoid, kampyle, astroid, hyperbole, superformula, cartesianXY, polarXY, copy,
    archispiral, cycloid, folium, epitrochoid, hypotrochoid, quadratrix, lituus, neoid,
    sextic, eightcurve, epicycloid, hypocycloid, trisectrix, quadrifolium, tschirnhausen,
    cornoid, fishcurve, ranunculoid,
)}
EXTRAPOLATION_NAMES = list(EXTRAPOLATIONS)


# ----------------------------------------------------------------------------
# truncations: f(ctx, x, y) -> scalar,  transformations: f(ctx, n) -> scalar
# ----------------------------------------------------------------------------
def t_arctangent(c, x, y):
    return np.arctan2(x, y) * 10


def t_xpowy(c, x, y):
    return np.power(x + 3, y + 3)


def t_xmody(c, x, y):
    return np.fmod(x, y)


def t_xdivy(c, x, y):
    return np.where(y == 0, 0.0, x / np.where(y == 0, 1.0, y))


def t_xmuly(c, x, y):
    return x * y


def t_perlin(c, x, y):
    if c.style == "flame":
        return c.noise.noise3(x, y, 0.0)
    return c.noise_scale * c.noise.noise2(x * c.coord_scale, y * c.coord_scale)


def t_length(c, x, y):
    return c.noise_scale * np.sqrt(x * x * c.coord_scale + y * y * c.coord_scale)


TRUNCATIONS = {
    "arctangent": t_arctangent, "xpowy": t_xpowy, "xmody": t_xmody, "xdivy": t_xdivy,
    "xmuly": t_xmuly, "perlin": t_perlin, "length": t_length,
}


def _truncation_names(style):
    names = ["arctangent", "xpowy", "xmody", "xdivy", "xmuly", "perlin"]
    return names + ["length"] if style == "field" else names


def x_noise(c, n):
    return c.noise_scale * c.noise.noise2(n * c.coord_scale, n * c.coord_scale)


TRANSFORMATIONS = {
    "sin": lambda c, n: np.sin(n),
    "cos": lambda c, n: np.cos(n),
    "tan": lambda c, n: np.tan(n),
    "exp": lambda c, n: np.exp(n),
    "log": lambda c, n: np.log(n),
    "sqrt": lambda c, n: np.sqrt(n + 3),
    "noise": x_noise,
}


def _transformation_names(style):
    names = ["sin", "cos", "tan", "exp", "log", "sqrt"]
    return names + ["noise"] if style == "field" else names
