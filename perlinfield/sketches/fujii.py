"""Port of fujii.cpp (still) and fujii-animated.cpp (animated)."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..color import hsv, lerp_rgba, mathmap
from ..kernels import attractor_orbit
from .base import Sketch

TWO_PI_SQ = 2 * math.pi * math.pi


class Fujii(Sketch):
    """A 2D map built from powers of sines and cosines, driven by a time term.

    Every iteration is drawn as a faint dot coloured by how far the orbit just moved.
    The orbit's bounding box grows while it runs, so the image is rescaled on the fly,
    exactly like the original.

    Video: the powers and the colour scheme (coloured or grey) stay fixed for the seed;
    amplitudes, frequencies, drive speed and hues morph from one epoch to the next, and each
    frame is a full render of the attractor with the blended coefficients.
    """

    supports_loop = True
    name = "fujii"
    method = "fujii attractor"
    description = "Fujii attractor: dust-like orbit of a sine/cosine power map."
    base_size = 2048
    default_steps = 200               # each step is 20000 iterations at 2048px

    def _draw_params(self, rng):
        h0 = rng.randint(0, 360)
        return dict(
            a=np.array([rng.uniform(0.7, 1.2) for _ in range(6)]),
            f=np.array([rng.uniform(0.7, 1.2) for _ in range(6)]),
            v=rng.uniform(0.001, 0.5),
            color_limit=rng.uniform(1.0, 7.0),
            c0_hue=h0,
            c1_hue=(h0 + rng.randint(100, 260)) % 360,
        )

    def setup(self):
        r = self.rng
        self.sign_a = [r.sign() for _ in range(6)]
        self.sign_f = [r.sign() for _ in range(6)]
        p, q = r.randint(1, 5), r.randint(1, 5)
        self.powers = (p, q, p, q, p, q)
        self.colored = r.randint(0, 100) < 70
        self.params0 = self._param_cache[0] = self._draw_params(r)
        # the two hues are set once by the seed and never animated
        self.hue_pair = (float(self.params0.pop("c0_hue")), float(self.params0.pop("c1_hue")))
        self.color_limit = float(self.params0.pop("color_limit"))    # how far the gradient runs past its ends
        self._make_canvas()
        if self.colored:
            hue = self.hue_pair[0]

            def corner():
                return hsv((hue + r.randint(100, 260)) % 360, 0.2, 1.4 * r.uniform(0.04, 0.06))
            self.canvas.gradient_quad(corner(), corner(), corner(), corner())
            self.alpha = 10.0
        else:
            self.canvas.clear((200, 200, 200))
            self.alpha = 15.0
        self.bg = self.canvas.buf.copy()
        self.chunk = max(500, int(20000 * self.density))
        self.begin_frame(self.params0)

    def begin_frame(self, P):
        self.a = [s * m for s, m in zip(self.sign_a, P["a"])]
        self.f = [s * m for s, m in zip(self.sign_f, P["f"])]
        self.v = float(P["v"])
        sat, val = (0.5, 0.8) if self.colored else (0.4, 0.2)
        self.colors = (hsv(self.hue_pair[0], sat, val), hsv(self.hue_pair[1], sat, val))
        self.canvas.buf[:] = self.bg
        self.x = self.y = self.t = 0.0
        self.minx = self.miny = 10.0
        self.maxx = self.maxy = -10.0
        # the original draws nothing for its first 1.5 seconds; let the orbit settle first
        self._iterate(self.chunk * 2, draw=False)

    def _iterate(self, n, draw=True):
        xs, ys, d2, self.x, self.y, self.t = attractor_orbit(
            n, self.a, self.f, self.powers, self.v, self.x, self.y, self.t)
        mnx = np.minimum(np.minimum.accumulate(xs), self.minx)
        mxx = np.maximum(np.maximum.accumulate(xs), self.maxx)
        mny = np.minimum(np.minimum.accumulate(ys), self.miny)
        mxy = np.maximum(np.maximum.accumulate(ys), self.maxy)
        self.minx, self.maxx, self.miny, self.maxy = mnx[-1], mxx[-1], mny[-1], mxy[-1]
        if not draw:
            return
        m = self.px(50)
        with np.errstate(all="ignore"):
            px = mathmap(xs, mnx, mxx, m, self.width - m)
            py = mathmap(ys, mny, mxy, m, self.height - m)
        tt = np.clip(d2 / TWO_PI_SQ, -self.color_limit, self.color_limit)
        col = lerp_rgba(self.colors[0], self.colors[1], tt)
        col[:, 3] = self.alpha
        self.canvas.draw(px, py, col, mode="add" if self.colored else "alpha")

    def advance(self):
        self._iterate(self.chunk)


class FujiiAnimated(Sketch):
    """Animated Fujii attractor (fujii-animated.cpp).

    Each frame redraws the whole orbit from the origin. Amplitudes and frequencies drift
    along Perlin noise. With ``rotate_hue`` the palette also turns one degree per frame, like the
    original; by default the seed's colour tone stays fixed.
    """

    name = "fujii-animated"
    method = "fujii attractor (animated)"
    description = "Animated Fujii attractor whose parameters drift along noise."
    base_size = 1600
    default_steps = 1
    options = {
        "speed": "how fast parameters drift and the hue turns; 1 is the original pace (default 0.1)",
        "overlay": "draw the current coefficients on the frame (default False)",
        "prime": "start with the orbit's final bounding box instead of zooming in (default True)",
        "rotate_hue": "turn the colours around the colour wheel as it plays, like the original (default False: the seed's tone stays fixed)",
    }

    def __init__(self, *args, speed: float = 0.1, overlay: bool = False, prime: bool = True,
                 rotate_hue: bool = False, **kwargs):
        self.rotate_hue = bool(rotate_hue)
        self.speed = float(speed)
        self.overlay = bool(overlay)
        self.prime = bool(prime)
        super().__init__(*args, **kwargs)

    def setup(self):
        r = self.rng
        self.a = [r.uniform(0.7, 1.2) * r.sign() for _ in range(6)]
        self.f = [r.uniform(0.7, 1.2) * r.sign() for _ in range(6)]
        self.n = [r.uniform(0.0, 100000.0) for _ in range(6)]
        self.r = [r.uniform(0.04, 0.2) for _ in range(6)]
        self.p = [r.randint(1, 5) for _ in range(6)]
        self.v = r.uniform(0.001, 0.5)
        self.hue = r.uniform(0, 360)
        self.cur = None
        self._m = 1.0                                   # speed multiplier for the current frame
        self.a1 = list(self.a)
        self.f1 = list(self.f)
        self._make_canvas((10, 10, 10))
        self.iterations = max(1000, int(30000 * self.density))

    def advance(self):
        noise = self.noise
        self.canvas.clear((10, 10, 10))
        if self.rotate_hue:
            self.hue += self.speed * self._m        # the original turns the hue 1 degree per frame
            if self.hue > 360:
                self.hue = 0
        c0 = hsv(self.hue, 0.4, 0.8)
        c1 = hsv((int(self.hue) + 100 + int(noise.noise3(self.hue) * 100)) % 360, 0.4, 0.8)
        for i in range(6):
            self.n[i] += self.r[i] * self.speed * self._m
            nv = noise.noise3(self.n[i])
            self.a1[i] = min(1.2, max(-1.2, self.a[i] * nv * 10))
            self.f1[i] = min(1.2, max(-1.2, self.f[i] * nv * 10))
        xs, ys, d2, *_ = attractor_orbit(self.iterations, self.a1, self.f1, self.p,
                                         self.v, 0.0, 0.0, 0.0)
        bounds = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
        if self.cur is None:
            self.cur = bounds if self.prime else np.zeros(4)
        cminx, cminy, cmaxx, cmaxy = self.cur
        m = self.px(50)
        with np.errstate(all="ignore"):
            px = mathmap(xs, cminx, cmaxx, m, self.width - m)
            py = mathmap(ys, cminy, cmaxy, m, self.height - m)
        tt = np.clip(d2 / TWO_PI_SQ, 0.0, 1.0)
        col = lerp_rgba(c0, c1, tt)
        col[:, 3] = 200.0
        self.canvas.draw(px, py, col, mode="add")
        self.cur = 0.9 * self.cur + 0.1 * bounds

    def image(self):
        img = self.canvas.to_uint8()
        if not self.overlay:
            return img
        pil = Image.fromarray(img)
        draw = ImageDraw.Draw(pil)
        rows = [self.a1, self.f1, [float(p) for p in self.p]]
        text = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in rows)
        draw.multiline_text((10, self.height // 2), text, fill=(255, 255, 255))
        return np.asarray(pil)

    def _draw_params(self, rng):
        return {}

    def begin_frame(self, params):
        pass

    def render(self, steps=None):
        """A still: the frame after ``steps`` advances (default one frame)."""
        steps = 1 if steps is None else int(steps)
        self.run(max(0, steps - self.done))
        return self.image()

    def animate(self, frames: int, steps=None):
        for i in range(frames):
            self._m = self.multiplier(i) if i else 1.0
            self.run(1)
            yield self.image()
