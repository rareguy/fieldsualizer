"""Port of fractal.cpp: a multi-fractal flame with a parameter search, bloom and grain.

The C++ code walks one chain per fractal for 3000 steps per frame. Here many chains run
in parallel in numpy; each starts at the fractal's initial point and discards the same
20 warm-up steps, so the sampled distribution is the same.
"""
from __future__ import annotations

import math
from typing import Iterator, Optional

import numpy as np

from ..canvas import Canvas
from ..color import hsv, mathmap
from ..flame import FlameContext
from .base import Sketch

BLUR_TAPS = {  # offset (in blur-radius units) -> weight, as in blur.frag (including its bug)
    -10: 0.0012 * 2, -9: 0.0015 * 2, -8: 0.0038 * 2, -7: 0.0087 * 2, -6: 0.0180, -5: 0.0332,
    -4: 0.0547, -3: 0.0807, -2: 0.1065, -1: 0.1258, 0: 0.1330, 1: 0.1258, 2: 0.1065,
    3: 0.0807, 4: 0.0547, 5: 0.0332, 6: 0.0180,
}
BURN_IN = 20
BASE_VIEW = 600.0       # fx = (x + 1) * 600 in the C++ code
BASE_LIMIT = 2000.0


class _Func:
    def __init__(self, ids, weights, coeffs, color, post):
        self.ids, self.w, self.c, self.color, self.p = ids, weights, coeffs, color, post


class _Fractal:
    def __init__(self, ctx: FlameContext, noise, hue: int, available):
        self.ctx, self.noise, self.hue, self.available = ctx, noise, hue, available
        self.funcs: list = []
        self.weights: list = []
        self.zoom = 1.0
        self.rotations = 0

    # -- construction (Fractal::initialize) -------------------------------
    def initialize(self, rng, t: float):
        self.initial = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        self.start_color = hsv(self.hue, 0.85, 0.85)[:3]
        if rng.randint(0, 100) < 10:
            self.rotations = rng.randint(1, 5)
        count = rng.randint(3, 8)
        self.backup_c, self.backup_p = [], []
        for i in range(1, count + 2):
            if i <= count:
                self.weights.append(0.0)
            ids, w = [], []
            for _ in range(rng.randint(3, 10)):
                name = self.available[rng.randint(0, len(self.available) - 1)]
                if name not in ids:
                    ids.append(name)
                    w.append(0.0)
            total = 0.0
            while total < 1:
                w[rng.randint(0, len(ids) - 1)] += 0.05
                total += 0.05
            temp_hue = (self.hue + rng.randint(0, 40)) % 360
            if rng.randint(0, 100) < 30:
                temp_hue = (self.hue + rng.randint(160, 200)) % 360
            color = hsv(temp_hue, rng.uniform(0.7, 0.9), rng.uniform(0.7, 0.9))[:3]
            c = [rng.uniform(-1.5, 1.5) for _ in range(6)]
            p = [min(1.0, max(-1.0, (t + j * 100) * 5)) for j in range(6)]
            self.backup_c.append(list(c))
            self.backup_p.append(list(p))
            self.funcs.append(_Func(ids, w, c, color, p))
        total, inc = 0.0, 0.5
        while total < 0.99:
            self.weights[rng.randint(0, count - 1)] += inc
            total += inc
            inc /= 2
        self.final = count
        self.final_p = [min(1.0, max(-1.0, (t + j * 100) * 5)) for j in range(6)]
        self.backup_p.append(list(self.final_p))
        self.cum = np.cumsum(self.weights)

    def randomise(self, t: float):
        n = self.noise.noise3
        self.zoom = min(10.0, max(1.0, abs(n(t) * 10)))
        for i, f in enumerate(self.funcs):
            for j in range(6):
                f.p[j] = min(1.0, max(-1.0, self.backup_p[i][j] * n(t + j * 100 + i * 100) * 5))
                f.c[j] = min(1.0, max(-1.0, self.backup_c[i][j] * n(t + j * 1000 + i * 1000) * 10))
        last = len(self.funcs)
        for j in range(6):
            self.final_p[j] = min(1.0, max(-1.0, self.backup_p[last][j] * n(t + j * 100)))

    # -- evaluation ---------------------------------------------------------
    def run_func(self, fi: int, x, y):
        f = self.funcs[fi]
        c, ctx = f.c, self.ctx
        # the C++ assigns B twice (c[4] then c[5]), so B ends up as c[5]
        ctx.A, ctx.B, ctx.C, ctx.D = c[0], c[5], c[2], c[3]
        ax = x * c[0] + y * c[1] + c[2]
        ay = x * c[3] + y * c[4] + c[5]
        rx = np.zeros_like(x)
        ry = np.zeros_like(y)
        for name, w in zip(f.ids, f.w):
            vx, vy = ctx.variations[name](ctx, ax, ay, w)
            rx = rx + vx
            ry = ry + vy
        return rx + f.p[1], ry + f.p[2]

    def sample(self, g, chains: int, steps: int, alpha: float):
        """Run ``chains`` chains for BURN_IN + ``steps`` steps; return plotted points.

        Returns (fx, fy, rgba) with fx, fy in the C++ integer pixel space (0..2000).
        """
        ctx = self.ctx
        ctx.g = g
        x = np.full(chains, self.initial[0])
        y = np.full(chains, self.initial[1])
        col = np.tile(self.start_color, (chains, 1))
        final = self.funcs[self.final]
        fcol = np.asarray(final.color)
        cols = np.array([f.color for f in self.funcs])
        xs, ys, cs = [], [], []
        cx, cy = self.final_p[2], self.final_p[5]
        with np.errstate(all="ignore"):
            for it in range(1, BURN_IN + steps + 1):
                pick = np.searchsorted(self.cum, g.random(chains), side="left")
                pick[pick >= len(self.cum)] = 0
                nx = np.empty(chains)
                ny = np.empty(chains)
                for fi in np.unique(pick):
                    m = pick == fi
                    nx[m], ny[m] = self.run_func(int(fi), x[m], y[m])
                nx, ny = self.run_func(self.final, nx, ny)
                x, y = nx + self.final_p[1], ny + self.final_p[2]
                col = (col + cols[pick]) / 2
                col = (col + fcol) / 2
                bad = ~(np.isfinite(x) & np.isfinite(y)) | (np.abs(x) > 1e8) | (np.abs(y) > 1e8)
                if bad.any():                      # keep diverged chains from freezing the image
                    x[bad], y[bad] = self.initial
                if it <= BURN_IN:
                    continue
                zx, zy = x * self.zoom, y * self.zoom
                if self.rotations > 1:
                    ang = ((it - BURN_IN - 1) % self.rotations) * (2 * math.pi / self.rotations)
                    dx, dy = zx - cx, zy - cy
                    zx = dx * math.cos(ang) - dy * math.sin(ang) + cx
                    zy = dx * math.sin(ang) + dy * math.cos(ang) + cy
                xs.append(np.trunc((zx + 1) * BASE_VIEW))
                ys.append(np.trunc((zy + 1) * BASE_VIEW))
                cs.append(col.copy())
        fx, fy, rgb = np.concatenate(xs), np.concatenate(ys), np.concatenate(cs)
        keep = (fx > 0) & (fx < BASE_LIMIT) & (fy > 0) & (fy < BASE_LIMIT)
        fx, fy, rgb = fx[keep], fy[keep], rgb[keep]
        rgba = np.concatenate([rgb, np.full((rgb.shape[0], 1), alpha)], axis=1)
        return fx, fy, rgba


class Fractal(Sketch):
    name = "fractal"
    method = "fractal flame"
    description = "Fractal flame of several IFS fractals, with bloom and grain post-processing."
    base_size = 2000
    default_steps = 16
    options = {
        "points": "points sampled per fractal at 2000px (default 800000)",
        "search": "number of coefficient sets tried when picking the best one (default 100)",
        "t_step": "noise time added per video frame; larger morphs faster (default 0.1)",
        "keyframe_every": "render only every Nth video frame and cross-fade the rest; 1 renders every frame (default 1)",
        "frame_points": "points per fractal for each video frame (default points/4)",
    }

    def __init__(self, *args, points: int = 800_000, search: int = 100, t_step: float = 0.1,
                 keyframe_every: int = 1,
                 frame_points: Optional[int] = None, **kwargs):
        self.points = int(points)
        self.search = int(search)
        self.t_step = float(t_step)
        self.keyframe_every = max(1, int(keyframe_every))
        self.frame_points = int(frame_points) if frame_points else max(1, self.points // 4)
        super().__init__(*args, **kwargs)

    # -- setup -------------------------------------------------------------
    def setup(self):
        r = self.rng
        self.ctx = FlameContext(r, style="flame", noise=self.noise)
        self.hue = r.randint(0, 360)
        available = [self.ctx.rand_variation() for _ in range(r.randint(4, 12))]
        count = r.randint(3, 7)
        temp_seed = r.uniform(1.0, 1000.0)
        self.fractals = []
        for _ in range(count):
            h = (self.hue + r.randint(0, 20)) % 360
            if r.randint(0, 100) < 20:
                h = (self.hue + r.randint(160, 200)) % 360
            fr = _Fractal(self.ctx, self.noise, h, available)
            fr.initialize(r, temp_seed)
            self.fractals.append(fr)
        self.t_max = self._search()
        for fr in self.fractals:
            fr.randomise(self.t_max)

        def corner():
            h = self.hue + (r.randint(160, 200) if r.randint(0, 100) < 25 else r.randint(0, 40))
            return hsv(h % 360, 0.9, 2.8 * r.uniform(0.02, 0.045))
        self.bg_corners = [corner(), corner(), corner(), corner()]
        self.tint = hsv((self.hue + r.randint(0, 40)) % 360, 0.85, 2.8 * r.uniform(0.03, 0.045))
        self._make_canvas((5, 5, 5))
        self.canvas.gradient_quad(*self.bg_corners)
        self.g = np.random.default_rng(self.seed + 3)
        self.blurred = False

    def _search(self) -> float:
        """Pick the noise time whose coefficients cover the most pixels (the 'preprocess')."""
        best, t_best, t = -1, 5.0, 0.0
        for _ in range(self.search):
            t += 5
            seen = []
            g = np.random.default_rng(self.seed + 7)
            for fr in self.fractals:
                fr.randomise(t)
                fx, fy, _ = fr.sample(g, 200, 15, 255.0)
                seen.append(fy.astype(np.int64) * 4096 + fx.astype(np.int64))
            hits = np.unique(np.concatenate(seen)).size
            if hits > best:
                best, t_best = hits, t
        return t_best

    # -- drawing -------------------------------------------------------------
    def _draw_points(self, canvas: Canvas, g, points_per_fractal: int, alpha: float = 30.0):
        per = max(1, int(points_per_fractal * self.density))
        steps = 10
        chains = max(200, min(20000, per // steps))
        steps = max(1, math.ceil(per / chains))
        for fr in self.fractals:
            fx, fy, rgba = fr.sample(g, chains, steps, alpha)
            canvas.draw(fx * self.k, fy * self.k, rgba, mode="add", point=True)

    def advance(self):
        plan = max(1, self.plan)
        if not self.blurred and self.done >= int(round(0.375 * plan)):
            self._post_process(self.canvas, self.g)
            self.blurred = True
        self._draw_points(self.canvas, self.g, self.points // max(1, self.default_steps))

    # -- post-processing: grain tint + two-direction bloom of the squared image --------
    def _post_process(self, canvas: Canvas, g):
        orig = canvas.buf.copy()
        mult = orig * orig / 255.0
        alpha = np.clip(g.normal(90.0, 40.0, size=(canvas.h, canvas.w)), 1, 255) / 255.0
        canvas.buf[:] = orig
        canvas.blend_over(self.tint, alpha)
        for sign in (-1.0, 1.0):
            canvas.add_image(_blur(mult, sign * 0.001, 0.001))

    # -- video: morph the coefficients through noise time --------------------------------
    def _keyframe(self, canvas: Canvas, index: int) -> np.ndarray:
        t = self.t_max + self.phase(index * self.keyframe_every) * self.t_step
        for fr in self.fractals:
            fr.randomise(t)
        canvas.clear((5, 5, 5))
        canvas.gradient_quad(*self.bg_corners)
        self._draw_points(canvas, np.random.default_rng(self.seed + 11), self.frame_points)
        self._post_process(canvas, np.random.default_rng(self.seed + 1000))
        return canvas.buf.copy()

    def _draw_params(self, rng):
        return {}

    def begin_frame(self, P):
        pass

    def animate(self, frames: int, steps=None) -> Iterator[np.ndarray]:
        """Frame ``i`` is a full render with the coefficients taken at noise time
        ``t_max + i * t_step``.

        With ``keyframe_every > 1`` only every Nth frame is rendered and the frames between
        are cross-fades (faster, but those frames are not rendered by the algorithm).
        """
        canvas = Canvas(self.width, self.height, (5, 5, 5))
        K = self.keyframe_every
        if K == 1:
            for i in range(frames):
                yield np.clip(np.rint(self._keyframe(canvas, i)), 0, 255).astype(np.uint8)
            return
        a, b = self._keyframe(canvas, 0), None
        for fi in range(frames):
            j, f = divmod(fi, K)
            if f == 0 and fi > 0:
                a, b = b, None
            if f == 0:
                out = a
            else:
                if b is None:
                    b = self._keyframe(canvas, j + 1)
                out = a + (b - a) * (f / K)
            yield np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _blur(img: np.ndarray, bx: float, by: float) -> np.ndarray:
    """21-tap blur along the direction (bx, by) in texture units, with clamped edges."""
    h, w = img.shape[:2]
    shifts = {k: (int(round(k * bx * w)), int(round(k * by * h))) for k in BLUR_TAPS}
    pad_x = max(abs(s[0]) for s in shifts.values())
    pad_y = max(abs(s[1]) for s in shifts.values())
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for k, weight in BLUR_TAPS.items():
        sx, sy = shifts[k]
        out += weight * padded[pad_y + sy: pad_y + sy + h, pad_x + sx: pad_x + sx + w]
    return out * sum(BLUR_TAPS.values())
