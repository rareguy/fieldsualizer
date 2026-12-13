"""Port of perlin.cpp: a flow field whose vector field is a random formula of variations."""
from __future__ import annotations

import math

import numpy as np

from ..color import hsv, lerp_rgba, mathmap, random_palette
from ..flame import FieldTree, FlameContext
from .base import Sketch


ATTRS = ["A", "B", "C", "D", "E", "F", "curl_p1", "curl_p2", "trochoid_b", "trochoid_h",
         "ecycloid_a", "ecycloid_b", "hcycloid_a", "hcycloid_b"]


class Perlin(Sketch):
    supports_loop = True
    name = "perlin"
    method = "noise flowfield"
    description = "Flow field: a grid of particles pushed along a random variation formula."
    base_size = 2048
    default_steps = 0                      # derived from the random time limit in setup()

    def _draw_params(self, rng):
        """The variation parameters (A..F, curl, cycloids...). The palette is set once, in setup."""
        ctx = FlameContext(rng, style="field", noise=self.noise)
        out = {a: getattr(ctx, a) for a in ATTRS}
        out["C"] = abs(ctx.C)                       # the sign of C stays fixed for the seed
        return out

    def setup(self):
        r = self.rng
        self.wide = r.uniform(0, 100) < 50
        self.height = int(round(self.width * (1152 / 2048))) if self.wide else self.width
        self.xlimit = 5.33 if self.wide else 3.0
        self.ylimit = 3.0
        r.uniform(0, 100)                                        # unused colour choice
        hue = self.hue = r.uniform(0, 360)
        self.smoothing = min(1.0, max(0.0, r.uniform(0, 0.99)))

        step = 0.035
        xs = np.arange(-self.xlimit, self.xlimit + 1e-9, step)
        ys = np.arange(-self.ylimit, self.ylimit + 1e-9, step)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.x = gx.ravel() + 0.003 * r.g.normal(size=gx.size)
        self.y = gy.ravel() + 0.003 * r.g.normal(size=gx.size)
        self.vx = np.zeros_like(self.x)
        self.vy = np.zeros_like(self.y)
        self.vector_scale = 0.001

        self.ctx = FlameContext(r, style="field", noise=self.noise)
        self.tree = FieldTree(self.ctx).create(r.randint(4, 6), r.randint(3, 4), 2)
        self.ctx.coord_scale = r.choice([10, 50, 100, 500, 1000])
        self.ctx.noise_scale = r.choice([5, 10, 20, 100])
        self.time_limit = r.uniform(15, 30)
        self.default_steps = int(self.time_limit * 20)           # ~20 frames per second

        self.pal = random_palette(r, 4, 50, r.uniform(0.5, 0.9), r.uniform(0.2, 0.6), hue, 2)
        self.c_sign = 1.0 if self.ctx.C >= 0 else -1.0
        p0 = {a: getattr(self.ctx, a) for a in ATTRS}
        p0["C"] = abs(self.ctx.C)
        self.params0 = self._param_cache[0] = p0
        bright = 30.0
        bg = [min(255.0, max(0.0, r.normal(bright, bright / 20))) for _ in range(3)]
        self._make_canvas(bg)

        invert = hue - 180 if hue + 180 > 360 else hue + 180

        def corner():
            return random_palette(r, 1, r.uniform(30, 80), 0.98, r.uniform(0.2, 0.4),
                                  r.normal(invert, 10))[0]
        self.canvas.gradient_quad(corner(), corner(), corner(), corner())
        self._film_grain()
        self.bg = self.canvas.buf.copy()
        self.x0, self.y0 = self.x.copy(), self.y.copy()

    def begin_frame(self, P):
        for a in ATTRS:
            setattr(self.ctx, a, float(P[a]))
        self.ctx.C = self.c_sign * float(P["C"])
        self.ctx.fan_t = math.pi * self.ctx.C * self.ctx.C
        self.x, self.y = self.x0.copy(), self.y0.copy()
        self.vx, self.vy = np.zeros_like(self.x), np.zeros_like(self.y)
        self.canvas.buf[:] = self.bg
        self.ctx.g = np.random.default_rng([self.seed, 5])

    def _film_grain(self):
        """Per-pixel gaussian noise, clamped to [c/2, 2c] like the original."""
        buf = self.canvas.buf
        noisy = buf + self.rng.g.normal(0.0, 2.0, size=buf.shape).astype(np.float32)
        lo = np.floor(buf / 2)
        hi = np.minimum(255.0, buf * 2)
        buf[:] = np.minimum(np.maximum(noisy, lo), hi)

    def advance(self):
        vx, vy = self.tree.resolve(self.x, self.y, 1.0)
        vx, vy = vx * 2.0, vy * 2.0
        with np.errstate(all="ignore"):
            mag = np.sqrt(vx * vx + vy * vy)
            s_a = mathmap(np.sin(np.arctan2(vy, vx)), -1, 1, 0, 1)
            s_b = mathmap(np.sin(np.arctan2(vx, vy)), -1, 1, 0, 1)
            blend_x = mathmap(self.x, -self.xlimit, self.xlimit, 0, 1)
            pal = self.pal
            col = lerp_rgba(lerp_rgba(pal[2], pal[3], s_a), lerp_rgba(pal[0], pal[1], s_b),
                            blend_x)
            col[:, 3] = np.clip(mag ** 3 * 4, 0, 80)
        s = self.smoothing
        self.vx = s * self.vx + (1 - s) * vx
        self.vy = s * self.vy + (1 - s) * vy
        self.x = self.x + self.vector_scale * self.vx
        self.y = self.y + self.vector_scale * self.vy
        m = self.px(10)
        with np.errstate(all="ignore"):
            sx = mathmap(self.x, -self.xlimit, self.xlimit, m, self.width - m)
            sy = mathmap(self.y, -self.ylimit, self.ylimit, m, self.height - m)
        self.canvas.draw(sx, sy, col, mode="add", point=True)

    def formula(self) -> str:
        return self.tree.describe()
