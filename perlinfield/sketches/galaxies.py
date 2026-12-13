"""Port of galaxies.cpp: ten Fujii attractors squashed into discs, plus a large backdrop."""
from __future__ import annotations

import math

import numpy as np

from ..color import hsv, lerp_rgba, mathmap
from ..kernels import attractor_orbit
from .base import Sketch

TWO_PI_SQ = 2 * math.pi * math.pi


class _Attractor:
    def __init__(self, cx, cy, radius):
        self.cx, self.cy, self.radius = cx, cy, radius
        self.x = self.y = self.t = 0.0
        self.minx = self.miny = 10.0
        self.maxx = self.maxy = -10.0
        self.colors = None

    def create(self, rng):
        p, q = rng.randint(1, 5), rng.randint(1, 5)
        self.powers = (p, q, p, q, p, q)
        self.sign_a = np.array([rng.sign() for _ in range(6)], dtype=float)
        self.sign_f = np.array([rng.sign() for _ in range(6)], dtype=float)

    def reset(self, a, f, v):
        self.a, self.f, self.v = a * self.sign_a, f * self.sign_f, float(v)
        self.x = self.y = self.t = 0.0
        self.minx = self.miny = 10.0
        self.maxx = self.maxy = -10.0


class Galaxies(Sketch):
    supports_loop = True
    name = "galaxies"
    method = "fujii attractor"
    description = "Ten attractors projected onto discs of decreasing size."
    base_size = 2048
    default_steps = 100
    attractor_number = 10

    def _draw_params(self, rng):
        n = self.attractor_number + 1                    # the last one is the backdrop
        return dict(
            a=np.array([[rng.uniform(0.7, 1.2) for _ in range(6)] for _ in range(n)]),
            f=np.array([[rng.uniform(0.7, 1.2) for _ in range(6)] for _ in range(n)]),
            v=np.array([rng.uniform(0.001, 0.5) for _ in range(n)]),
        )

    def setup(self):
        r = self.rng
        W = H = self.base_size                       # simulate in the C++ pixel space
        sum_angle = 0.0
        self.attractors = []
        n = self.attractor_number
        for i in range(1, n + 1):
            radius = 600 * mathmap(i, 1, n, 1, 0.125)
            angle = math.fmod(sum_angle + r.uniform(math.pi * 0.8, math.pi * 1.2), 2 * math.pi)
            if sum_angle:
                sum_angle = (sum_angle + angle) / 2
            else:
                sum_angle += angle
            cr = min(1000.0, max(0.0, r.normal(800, 400)))
            att = _Attractor(math.cos(angle) * cr + W / 2, math.sin(angle) * cr + H / 2, radius)
            att.create(r)
            self.attractors.append(att)
        self.bg = _Attractor(W / 2, H / 2, 1200)
        self.bg.create(r)
        hue = r.randint(0, 360)
        self.color_limit = r.uniform(1.0, 7.0)
        self.colored = r.randint(0, 100) < 70
        self._make_canvas()

        def with_alpha(c, a):
            c = c.copy()
            c[3] = a
            return c

        if self.colored:
            def corner():
                return hsv((hue + r.randint(100, 260)) % 360, 0.4, 1.4 * r.uniform(0.03, 0.04))
            self.canvas.gradient_quad(corner(), corner(), corner(), corner())
            for att in self.attractors:
                att.colors = (with_alpha(hsv((hue + r.randint(0, 20)) % 360, 0.5, 0.8), 10),
                              with_alpha(hsv((hue + r.randint(100, 260)) % 360, 0.5, 0.8), 10))
            self.bg.colors = (hsv((hue + r.randint(0, 20)) % 360, 0.5, 0.6),
                              hsv((hue + r.randint(100, 260)) % 360, 0.5, 0.6))
        else:
            self.canvas.clear((200, 200, 200))
            for att in self.attractors:
                att.colors = (with_alpha(hsv((hue + r.randint(0, 20)) % 360, 0.4, 0.2), 10),
                              with_alpha(hsv((hue + r.randint(100, 260)) % 360, 0.4, 0.2), 10))
            self.bg.colors = (with_alpha(hsv((hue + r.randint(0, 20)) % 360, 0.4, 0.1), 10),
                              with_alpha(hsv((hue + r.randint(100, 260)) % 360, 0.4, 0.1), 10))
        for att in self.attractors:
            self._dust(att)
        self.base = self.canvas.buf.copy()
        self.params0 = self._param_cache[0] = self._draw_params(r)
        self.begin_frame(self.params0)

    def begin_frame(self, P):
        for i, att in enumerate(self.attractors + [self.bg]):
            att.reset(P["a"][i], P["f"][i], P["v"][i])
        self.canvas.buf[:] = self.base
        self.timer = 0
        self.frame_g = np.random.default_rng([self.seed, 3])

    # -- the faint disc of dots each attractor starts with -----------------
    def _dust(self, att):
        grid = np.arange(-1.0, 1.0 + 1e-9, 0.02)
        X, Y = np.meshgrid(grid, grid, indexing="ij")
        X, Y = X.ravel(), Y.ravel()
        xx = X * np.sqrt(1 - Y * Y / 2)
        yy = Y * np.sqrt(1 - X * X / 2)
        c1 = lerp_rgba(att.colors[0], att.colors[1], mathmap(X, -1, 1, 0, 1))
        c2 = lerp_rgba(att.colors[0], att.colors[1], mathmap(Y, -1, 1, 0, 1))
        col = lerp_rgba(c1, c2, 0.5)
        base = math.floor(80 * mathmap(att.radius, 80, 800, 0.2, 1.2))
        col[:, 3] = np.floor(base * (xx * xx + yy * yy))
        size = max(1, int(round(self.px(2))))
        self.canvas.draw((xx * att.radius + att.cx) * self.k, (yy * att.radius + att.cy) * self.k,
                         col, mode="alpha", size=size)

    # -- one frame of iterations for one attractor --------------------------
    def _iterate(self, att):
        n = int(max(0, 10000 * mathmap(att.radius, 80, 800, 0.2, 1)) * self.density)
        skip = int(2000 * self.density)
        if n <= skip:
            return
        xs, ys, d2, att.x, att.y, att.t = attractor_orbit(
            n, att.a, att.f, att.powers, att.v, att.x, att.y, att.t)
        mnx = np.minimum(np.minimum.accumulate(xs), att.minx)
        mxx = np.maximum(np.maximum.accumulate(xs), att.maxx)
        mny = np.minimum(np.minimum.accumulate(ys), att.miny)
        mxy = np.maximum(np.maximum.accumulate(ys), att.maxy)
        att.minx, att.maxx, att.miny, att.maxy = mnx[-1], mxx[-1], mny[-1], mxy[-1]
        s = slice(skip, None)
        with np.errstate(all="ignore"):
            xx = mathmap(xs[s], mnx[s], mxx[s], -1, 1)
            yy = mathmap(ys[s], mny[s], mxy[s], -1, 1)
        px = xx * np.sqrt(1 - yy * yy / 2) * att.radius
        py = yy * np.sqrt(1 - xx * xx / 2) * att.radius
        tt = np.clip(d2[s] / TWO_PI_SQ, -self.color_limit, self.color_limit)
        col = lerp_rgba(att.colors[0], att.colors[1], tt)
        base = np.floor(10 * self.frame_g.normal(1.0, 0.1, size=tt.size))
        col[:, 3] = np.floor(base * (np.hypot(px, py) / att.radius))
        self.canvas.draw((px + att.cx) * self.k, (py + att.cy) * self.k, col,
                         mode="add" if self.colored else "alpha")

    def advance(self):
        for att in self.attractors:
            self._iterate(att)
        if self.timer < 50:
            self._iterate(self.bg)
        self.timer += 1
