"""Port of art-automata/flow: a 3D noise vector field pushing a cloud of particles."""
from __future__ import annotations

import math

import numpy as np

from .. import flame3d
from ..ofutil import OfNoise, draw_label, float_hsb, in_borders
from .base import Sketch


class Flow(Sketch):
    name = "flow"
    method = "3d vector field"
    description = "A cloud of particles moving through a noise field bent by flame variations."
    base_size = 2000
    default_steps = 120
    noise_scale = 0.25
    options = {"label": "print the seed on the artwork (default True)"}

    def __init__(self, *args, label: bool = True, **kwargs):
        self.label = bool(label)
        super().__init__(*args, **kwargs)

    def _noise(self, x, y, z, seed):
        total = 0.0
        for i in range(self.octaves):
            j, k = 1.0 / 2 ** i, 2.0 ** i
            total = total + j * self.of.n4(x * k, y * k, z * k, seed)
        return np.minimum(1.0, total)

    supports_loop = True
    DRIFT = 0.15         # how far the noise field slides per epoch (video)

    def _draw_params(self, rng):
        return dict(aff=np.array([rng.uniform(0, 1.2) for _ in range(12)]),
                    speed=rng.uniform(0.015, 0.28))

    def setup(self):
        r = self.rng
        self.of = OfNoise(self.seed)
        self.noise_seed = self.ns = r.uniform(0, 1000)
        self._make_canvas((20, 20, 20))
        self.cam = np.array([r.normal(0, 0.01), r.normal(0, 0.01), -4.0])
        self.fov = 0.3
        speed = r.uniform(0.015, 0.28)
        self.octaves = int(r.uniform(2, 4))
        self.formula = [(flame3d.rand_variation(r), int(r.uniform(0, 5)))
                        for _ in range(int(r.uniform(1, 5)))]
        aff_mag = np.array([r.uniform(0, 1.2) for _ in range(12)])
        self.aff_sign = np.array([float(r.sign()) for _ in range(12)])
        self.params0 = self._param_cache[0] = dict(aff=aff_mag, speed=speed)
        hue = r.uniform(0, 1)
        hues = [hue, math.fmod(hue + r.uniform(0.2, 0.8), 1), r.uniform(0, 1)]
        grid = np.arange(-4, 4 + 1e-9, 0.15)
        zgrid = np.arange(-2, 6 + 1e-9, 0.15)
        gx, gy, gz = np.meshgrid(grid, grid, zgrid, indexing="ij")
        ix, iy, iz = np.meshgrid(np.arange(grid.size), np.arange(grid.size), np.arange(zgrid.size),
                                 indexing="ij")
        self.pos0 = np.stack([gx.ravel(), gy.ravel(), gz.ravel()])
        self.sub = ((ix % 2 == 0) & (iy % 2 == 0) & (iz % 2 == 0)).ravel()   # 1/8 of the cloud for video
        p = self.pos0 / 5
        n = self._noise(p[0], p[1], p[2], self.noise_seed)
        hue_i = np.array(hues)[np.minimum(2, (n * 3).astype(int))]
        self.rgb0 = float_hsb(hue_i, np.minimum(n + 0.2, 0.8), 1.0)
        self._start(self.params0, subset=False)

    def _start(self, P, subset):
        self.aff = self.aff_sign * np.asarray(P["aff"])
        self.speed = float(P["speed"])
        keep = self.sub if subset else slice(None)
        self.pos, self.rgb = self.pos0[:, keep].copy(), self.rgb0[keep]
        self.alpha_mult = 8.0 if subset else 1.0
        self.canvas.clear((20, 20, 20))
        self.frame_g = np.random.default_rng([self.seed, 9])

    def begin_frame(self, P):
        self._start(P, subset=True)

    def render_frame(self, t, steps=None):
        self.ns = self.noise_seed + self.DRIFT * self.slide(t)
        out = super().render_frame(t, steps)
        self.ns = self.noise_seed
        return out

    def _formula(self, v):
        res = lambda name, a: flame3d.VARIATIONS[name](a[0], a[1], a[2], self.aff)
        w = res(self.formula[0][0], v)
        for name, op in self.formula[1:]:
            if op == 0:
                w = res(name, w)
            else:
                s = res(name, v)
                if op == 1:
                    w = tuple(a + b for a, b in zip(w, s))
                elif op == 2:
                    w = tuple(a - b for a, b in zip(w, s))
                elif op == 3:
                    w = tuple(a * b for a, b in zip(w, s))
                else:
                    w = tuple(a / b for a, b in zip(w, s))
        return w

    def _sphere_noise(self, pos):
        v = pos * self.noise_scale
        ns = self.ns
        phi = self._noise(v[0], v[1], v[2], ns) * 2 * math.pi
        costheta = self._noise(v[0], v[1], v[2], ns + 100) * 2 - 1
        rad = np.cbrt(self._noise(v[0], v[1], v[2], ns + 1000))
        sin_t = np.sqrt(1 - costheta ** 2)
        return rad * sin_t * np.cos(phi), rad * sin_t * np.sin(phi), rad * costheta

    def advance(self):
        cam, W, H = self.cam, self.width, self.height
        with np.errstate(all="ignore"):
            v = self._formula(self._sphere_noise(self.pos))
            self.pos = self.pos + np.stack(v) * self.speed
            x, y, z = self.pos
            d = np.sqrt((x - cam[0]) ** 2 + (y - cam[1]) ** 2 + (z - cam[2]) ** 2)
            sx = ((x - cam[0]) / (z - cam[2]) / d + cam[0]) * W / self.fov + W / 2
            sy = ((y - cam[1]) / (z - cam[2]) / d + cam[1]) * H / self.fov + H / 2
            keep = in_borders(sx, sy, W, H, self.px(100), self.frame_g)
            alpha = 0.2 / d * 255 * self.density * self.alpha_mult       # keep brightness when the canvas is scaled
        rgba = np.concatenate([self.rgb, alpha[:, None]], axis=1)
        self.canvas.draw(sx[keep], sy[keep], rgba[keep], mode="add")

    def image(self):
        img = self.canvas.to_uint8()
        if self.label:
            img = draw_label(img, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (240, 240, 240))
        return img
