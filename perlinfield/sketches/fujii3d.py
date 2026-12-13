"""Port of art-automata/fujii: a 3D Fujii-style attractor viewed through a pinhole camera."""
from __future__ import annotations

import math

import numpy as np

from ..kernels import attractor_orbit3
from ..ofutil import draw_label, float_hsb, in_borders
from .base import Sketch


class Fujii3D(Sketch):
    supports_loop = True
    name = "fujii3d"
    method = "fujii 3d attractor"
    description = "3D Fujii attractor with exotic periodic functions, projected to 2D."
    base_size = 2000
    default_steps = 400                 # each step is 5000 iterations at 2000px
    options = {"label": "print the seed on the artwork (default True)"}

    def __init__(self, *args, label: bool = True, **kwargs):
        self.label = bool(label)
        super().__init__(*args, **kwargs)

    def _draw_params(self, rng):
        a = np.array([rng.uniform(0.7, 1.2) for _ in range(12)])
        f = np.array([rng.uniform(0.7, 1.2) for _ in range(12)])
        v = rng.uniform(self.v_range[0], self.v_range[1])
        h0 = rng.uniform(0, 1) * 360
        return dict(a=a, f=f, v=v, hue0_hue=h0, hue1_hue=(h0 + rng.uniform(0.4, 0.6) * 360) % 360)

    def setup(self):
        r = self.rng
        self.mult = r.uniform(0, 1) <= 0.4          # a "wrong" projection that sometimes looks good
        self.sign_a = [r.sign() for _ in range(12)]
        self.sign_f = [r.sign() for _ in range(12)]
        self.p1, self.p2 = int(r.uniform(1, 5)), int(r.uniform(1, 5))
        self.v_range = (0.0001, 0.01)
        if r.uniform(0, 1) <= 0.85:
            self.p1 = int(r.uniform(-5.99, 0))
            if r.uniform(0, 1) <= 0.7:
                self.p2 = int(r.uniform(-4.99, 0))
            self.v_range = (0.00005, 0.0007)
        self.fov = 8.0
        self.params0 = self._param_cache[0] = self._draw_params(r)
        # the two hues are set once by the seed and never animated
        self.hues = (float(self.params0.pop("hue0_hue")) / 360, float(self.params0.pop("hue1_hue")) / 360)
        self._make_canvas((0, 0, 0))
        self.iterations = max(500, int(5000 * self.density))
        self.begin_frame(self.params0)

    def begin_frame(self, P):
        self.a = [s * m for s, m in zip(self.sign_a, P["a"])]
        self.f = [s * m for s, m in zip(self.sign_f, P["f"])]
        self.v = float(P["v"])
        args = (self.a, self.f, self.p1, self.p2, self.v)
        xs, ys, zs, *_ = attractor_orbit3(10000, *args, 0, 0, 0, 0)
        self.cam = np.array([xs.mean(), ys.mean(), zs.mean()])      # camera at the centre of mass
        xs, ys, zs, *_ = attractor_orbit3(10000, *args, 0, 0, 0, 0)
        d = np.sqrt((xs - self.cam[0]) ** 2 + (ys - self.cam[1]) ** 2 + (zs - self.cam[2]) ** 2)
        self.mind, self.maxd = d.min(), d.max()
        self.state = (0.0, 0.0, 0.0, 0.0)
        self.canvas.clear((0, 0, 0))
        self.frame_g = np.random.default_rng(self.seed + 5)

    def advance(self):
        x, y, z, t = self.state
        xs, ys, zs, *self.state = attractor_orbit3(self.iterations, self.a, self.f, self.p1,
                                                   self.p2, self.v, x, y, z, t)
        px = np.concatenate([[x], xs[:-1]])
        py = np.concatenate([[y], ys[:-1]])
        pz = np.concatenate([[z], zs[:-1]])
        cam, W, H = self.cam, self.width, self.height
        with np.errstate(all="ignore"):
            d = np.sqrt((xs - cam[0]) ** 2 + (ys - cam[1]) ** 2 + (zs - cam[2]) ** 2)
            k = d if self.mult else 1 / d
            sx = ((xs - cam[0]) / (zs - cam[2]) * k + cam[0]) * W / self.fov + W / 2
            sy = ((ys - cam[1]) / (zs - cam[2]) * k + cam[1]) * H / self.fov + H / 2
            keep = in_borders(sx, sy, W, H, self.px(100), self.frame_g)
            dd = 1 + (d - self.mind) / (self.maxd - self.mind) * (0.01 - 1)
            step = np.sqrt((px - xs) ** 2 + (py - ys) ** 2 + (pz - zs) ** 2) / (self.maxd * 1.65)
            hue = self.hues[0] + step * (self.hues[1] - self.hues[0])
            rgb = float_hsb(hue, np.minimum(step + 0.3, 0.8), 1.0)
        rgba = np.concatenate([rgb, (0.15 * dd * 255)[:, None]], axis=1)
        self.canvas.draw(sx[keep], sy[keep], rgba[keep], mode="add")

    def image(self):
        img = self.canvas.to_uint8()
        if self.label:
            img = draw_label(img, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (255, 255, 255))
        return img
