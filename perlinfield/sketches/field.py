"""Port of art-automata/field: 3D fractal flame rendered with depth of field."""
from __future__ import annotations

import math

import numpy as np

from .. import flame3d
from ..ofutil import draw_label, float_hsb, in_borders
from .base import Sketch


class Field(Sketch):
    supports_loop = True
    name = "field"
    method = "3d fractal flame"
    description = "Fifteen 3D fractal flames drawn with a depth-of-field blur."
    base_size = 1000
    default_steps = 100
    samples = 10                       # depth-of-field samples per point
    options = {"label": "print the seed on the artwork (default True)"}

    def __init__(self, *args, label: bool = True, **kwargs):
        self.label = bool(label)
        super().__init__(*args, **kwargs)

    def _draw_params(self, rng):
        """Coefficients for every function of every fractal, camera and depth-of-field."""
        out = {}
        g = rng.g
        for i, fr in enumerate(self.fractals):
            n = len(fr.all_funcs())
            out[f"aff{i}"] = g.uniform(0, 1.2, (n, 12))
            out[f"post{i}"] = g.uniform(0, 1.2, (n, 12))
        out.update(cam=np.array([rng.normal(0, 0.35) for _ in range(3)]), m=rng.uniform(0.01, 0.1),
                   e=rng.uniform(1.2, 2.1), f=rng.uniform(0.75, 1.75), fov=rng.uniform(2, 6))
        return out

    def setup(self):
        r = self.rng
        self._make_canvas((10, 10, 10))
        self.mult = r.uniform(0, 1) <= 0.4
        cam = np.array([r.normal(0, 0.35) for _ in range(3)])
        available = [flame3d.rand_variation(r) for _ in range(int(r.uniform(2, 8)))]
        hue = r.uniform(0, 1)
        base_hues = [hue, math.fmod(hue + r.uniform(0.2, 0.8), 1), math.fmod(hue + r.uniform(0.2, 0.7), 1)]
        chains = max(200, int(2000 * self.density))
        self.fractals = [flame3d.Fract(r, available, base_hues, chains) for _ in range(15)]
        p0 = dict(cam=cam, m=r.uniform(0.01, 0.1), e=r.uniform(1.2, 2.1),   # depth of field: blur radius = m*|f-d|^e
                  f=r.uniform(0.75, 1.75), fov=r.uniform(2, 6))
        for i, fr in enumerate(self.fractals):
            p0[f"aff{i}"], p0[f"post{i}"] = fr.mags()
        self.params0 = self._param_cache[0] = p0
        self.begin_frame(p0)

    def begin_frame(self, P):
        self.cam, self.m, self.e = np.asarray(P["cam"]), float(P["m"]), float(P["e"])
        self.f, self.fov = float(P["f"]), float(P["fov"])
        self.canvas.clear((10, 10, 10))
        self.frame_g = np.random.default_rng([self.seed, 7])
        for i, fr in enumerate(self.fractals):
            fr.set_mags(P[f"aff{i}"], P[f"post{i}"])
            fr.reset(np.random.default_rng([self.seed, 200, i]))          # same start every frame

    def advance(self):
        g, cam, W, H = self.frame_g, self.cam, self.width, self.height
        S = self.samples
        for fr in self.fractals:
            x, y, z = fr.step()
            n = x.size
            with np.errstate(all="ignore"):
                d = np.sqrt((x - cam[0]) ** 2 + (y - cam[1]) ** 2 + (z - cam[2]) ** 2)
                rgb = float_hsb(fr.hue, np.minimum(fr.sat + 0.3, 0.8), 1.0)
                alpha = 0.05 / np.maximum(1.0, d) * 255
                radius = self.m * np.power(np.abs(self.f - d), self.e)
                phi = g.uniform(0, 2 * math.pi, (n, S))
                theta = np.arccos(g.uniform(-1, 1, (n, S)))
                rad = radius[:, None] * np.cbrt(g.random((n, S)))
                wx = x[:, None] + rad * np.sin(theta) * np.cos(phi)
                wy = y[:, None] + rad * np.sin(theta) * np.sin(phi)
                wz = z[:, None] + rad * np.cos(theta)
                k = (d if self.mult else 1 / d)[:, None]
                sx = ((wx - cam[0]) / (wz - cam[2]) * k + cam[0]) * W / self.fov + W / 2
                sy = ((wy - cam[1]) / (wz - cam[2]) * k + cam[1]) * H / self.fov + H / 2
                keep = in_borders(sx, sy, W, H, self.px(100), g)
            rgba = np.concatenate([rgb, alpha[:, None]], axis=1)
            rgba = np.repeat(rgba, S, axis=0).reshape(n, S, 4)
            self.canvas.draw(sx[keep], sy[keep], rgba[keep], mode="add")

    def image(self):
        img = self.canvas.to_uint8()
        if self.label:
            img = draw_label(img, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (240, 240, 240))
        return img
