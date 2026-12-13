"""Port of circle.cpp ("organic growth"): colonies of particles that attract each other."""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..color import hsv, mathmap
from .base import Sketch

COLOR_NUMBER = 5


class _Colony:
    """One colony. Colonies never interact (the original only compares a colony to itself)."""

    def __init__(self, sketch, rng, idx, palette, params, n):
        self.sketch = sketch
        self.rng = rng
        self.idx = idx
        (self.radius, self.proximity, self.prox1, self.prox2, self.coord_scale,
         self.time_step, self.cx, self.cy, self.power, self.mult) = params
        self.n = n
        self.t = 0.0
        pick = np.array([rng.randint(0, COLOR_NUMBER) for _ in range(n)])
        self.rgb = np.array([palette[i][:3] for i in pick], dtype=np.float64)
        self.alpha = np.full(n, 200.0)
        self.pos = np.zeros((n, 2))
        self.age = np.zeros(n)
        self.maxage = np.zeros(n)
        self.mood = np.zeros(n)
        self._reset(np.arange(n))

    def _mood(self, pos):
        v = pos * self.coord_scale
        return np.sin(self.sketch.noise.noise3(v[:, 0], v[:, 1], self.t) * 2 * math.pi)

    def _reset(self, which):
        g = self.rng.g
        m = which.size
        if m == 0:
            return
        life = g.integers(500, 4001, size=m).astype(np.float64)
        self.age[which] = self.maxage[which] = life
        angle = g.uniform(0.0, 2 * math.pi, size=m)
        rad = 2 * g.normal(0.0, 0.1, size=m) + self.radius * (1.0 - g.uniform(0, 1, size=m) ** 7)
        self.pos[which, 0] = np.cos(angle) * rad + self.cx
        self.pos[which, 1] = np.sin(angle) * rad + self.cy
        self.mood[which] = self._mood(self.pos[which])

    def update(self):
        px, py = self.pos[:, 0], self.pos[:, 1]
        dx = px[:, None] - px[None, :]
        dy = py[:, None] - py[None, :]
        dis = np.hypot(dx, dy)
        np.fill_diagonal(dis, np.inf)                      # a particle ignores itself
        with np.errstate(all="ignore"):
            cos_a = np.where(dis > 0, dx / dis, 1.0)
            sin_a = np.where(dis > 0, dy / dis, 0.0)
        love = np.power(1.0 / np.maximum(1.0, dis), self.power) * self.mult
        fx, fy = px - self.cx, py - self.cy
        fmag = np.hypot(fx, fy)
        factor = self.prox1 + fmag / self.radius * (self.prox2 - self.prox1)
        love = np.where(dis < self.proximity, love * factor[:, None], love)
        love = love * (1.0 - np.abs(self.mood[None, :] - self.mood[:, None])) * 20.0
        vel_x = -(cos_a * love).sum(axis=1)
        vel_y = -(sin_a * love).sum(axis=1)

        close = np.minimum((dis < 50).sum(axis=1), 30)
        alpha = mathmap(close, 0, 30, 220, 30)
        alpha = alpha * mathmap(self.age, 0, self.maxage, 1, 0.1)
        alpha = alpha * np.clip(mathmap(fmag, 0, self.radius * 2, 1, 0), 0, 1)
        self.alpha = np.where(fmag > self.radius, alpha * 0.9, alpha)

        self.pos[:, 0] += vel_x
        self.pos[:, 1] += vel_y
        self.mood = self._mood(self.pos)
        near_center = np.hypot(self.pos[:, 0] - self.cx, self.pos[:, 1] - self.cy) < 100
        self.age[near_center] = self.maxage[near_center] = 5
        expired = self.age < 0
        self.age -= 1
        self._reset(np.nonzero(expired)[0])
        self.t += self.time_step

    def sprites(self, k):
        """Current particle positions (pixels) and RGBA colours."""
        rgba = np.concatenate([self.rgb, np.clip(self.alpha, 0, 255)[:, None]], axis=1)
        return self.pos * k, rgba

    def draw(self, canvas, k, size):
        xy, rgba = self.sprites(k)
        canvas.draw(xy[:, 0], xy[:, 1], rgba, mode="add", size=size)


class Circle(Sketch):
    name = "circle"
    method = "organic growth"
    description = "Colonies of particles that attract or repel by noise-derived 'mood'."
    base_size = 1800
    default_steps = 500
    options = {
        "trail": "video: how many simulation steps each particle leaves a trail for (default 120)",
        "steps_per_frame": "video: simulation steps between frames (default 2)",
        "warmup": "video: simulation steps run before the first frame (default 150)",
    }

    def __init__(self, *args, trail: int = 120, steps_per_frame: int = 2, warmup: int = 150, **kwargs):
        self.trail, self.steps_per_frame, self.warmup = int(trail), int(steps_per_frame), int(warmup)
        super().__init__(*args, **kwargs)

    def setup(self):
        r = self.rng
        S = self.base_size
        hue = r.randint(0, 360)
        count = r.randint(1, 5)
        sum_angle = 0.0
        self.colonies = []
        for j in range(1, count + 1):
            palette = [hsv((hue + r.randint(0, 20)) % 360, r.uniform(0.1, 0.65), r.uniform(0.6, 0.95))]
            for _ in range(COLOR_NUMBER):
                palette.append(hsv((hue + r.randint(150, 200)) % 360,
                                   r.uniform(0.1, 0.65), r.uniform(0.6, 0.95)))
            radius = r.uniform(300.0, 900.0) * mathmap(count, 1, 5, 2, 0.5)
            angle = math.fmod(sum_angle + r.uniform(math.pi * 0.8, math.pi * 1.2), 2 * math.pi)
            if sum_angle:
                sum_angle = (sum_angle + angle) / 2
            else:
                sum_angle += angle
            cr = min(1000.0, max(0.0, r.normal(900, 500)))
            cx, cy = math.cos(angle) * cr + S / 2, math.sin(angle) * cr + S / 2
            proximity = r.uniform(1.0, 100.0)
            prox1 = r.uniform(0.1, 10.0) * r.sign()
            prox2 = r.uniform(0.1, 10.0) * r.sign()
            coord_scale = r.uniform(0.5, 10.0)
            r.uniform(0.5, 10.0)                                   # noise_scale, unused upstream
            time_step = r.uniform(0.0001, 0.5)
            power = r.uniform(1.0, 2.0)
            mult = math.pow(mathmap(power, 1, 2, 1, 10), 2) / 2
            n = r.randint(400, 600)
            params = (radius, proximity, prox1, prox2, coord_scale, time_step, cx, cy, power, mult)
            self.colonies.append(_Colony(self, r, j, palette, params, n))
        self._make_canvas()

        def corner():
            return hsv((hue + r.randint(10, 50)) % 360, 0.6, r.uniform(0.03, 0.06))
        self.canvas.gradient_quad(corner(), corner(), corner(), corner())
        self.bg = self.canvas.buf.copy()
        self.size = max(1, int(round(self.px(2))))

    def advance(self):
        for colony in self.colonies:
            colony.update()
            colony.draw(self.canvas, self.k, self.size)

    def _draw_params(self, rng):
        return {}

    def begin_frame(self, P):
        pass

    def animate(self, frames, steps=None):
        """The colonies in motion: each frame draws the last ``trail`` steps of every particle,
        brightest at the head and fading along the tail."""
        history = deque(maxlen=self.trail)

        def step():
            parts = [c for colony in self.colonies for c in [(colony.update(), colony.sprites(self.k))[1]]]
            history.append((np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])))

        for _ in range(self.warmup):
            step()
        carry = 0.0
        for i in range(frames):
            if i:
                carry += self.steps_per_frame * self.multiplier(i)     # fractional steps carry over
                n, carry = int(carry), carry - int(carry)
                for _ in range(n):
                    step()
            self.canvas.buf[:] = self.bg
            n = len(history)
            xy = np.concatenate([h[0] for h in history])
            rgba = np.concatenate([h[1] * np.array([1, 1, 1, (j + 1) / n]) for j, h in enumerate(history)])
            self.canvas.draw(xy[:, 0], xy[:, 1], rgba, mode="add", size=self.size)
            yield self.canvas.to_uint8()
