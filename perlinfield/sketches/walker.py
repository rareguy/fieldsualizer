"""Port of art-automata/walker: self-avoiding wandering lines that branch and die on contact."""
from __future__ import annotations

import random

import numpy as np

from ..kernels import alloc_id, seed_kernel_rng, walker_steps
from ..ofutil import OfNoise, draw_label, paper_grain
from .base import Sketch

SIZE = 2000          # the simulation always runs in the original 2000px space
TABLE = 129          # resolution of the precomputed noise table over the unit square
STEP_BLOCK = 100     # simulation steps per sketch step
CAPACITY = 300_000   # maximum simultaneous walkers
MAX_IDS = 2_000_000  # id table size; ids are recycled in video, so this only bounds live + recently dead lines


class Walker(Sketch):
    name = "walker"
    method = "walkers"
    description = "Lines that wander, branch and stop when they touch another line."
    base_size = 2000
    default_steps = 150                # each step is STEP_BLOCK simulation steps
    options = {
        "label": "print the seed under the artwork (default True)",
        "trail": "video: how many simulation steps a line stays visible (default 2500)",
        "steps_per_frame": "video: simulation steps between frames (default 60)",
        "warmup": "video: simulation steps run before the first frame (default 9000)",
        "min_walkers": "video: lines are respawned whenever fewer than this many are alive, so the picture never empties out (default 100)",
    }

    def __init__(self, *args, label: bool = True, trail: int = 2500, steps_per_frame: int = 60,
                 warmup: int = 9000, min_walkers: int = 100, **kwargs):
        self.min_walkers = int(min_walkers)
        self.label = bool(label)
        self.trail, self.steps_per_frame, self.warmup = int(trail), int(steps_per_frame), int(warmup)
        super().__init__(*args, **kwargs)

    # -- parameters that can change mid-run -----------------------------------
    def _randomise(self):
        u, rnd = self.rng.uniform, self.rnd
        self.acceleration = u(0.005, 0.4)
        self.circle_chance = u(-0.2, 0.4)
        if rnd() <= 0.3:
            self.circle_chance = u(0.8, 1)
        self.distortion = u(0, 1)
        self.distort_level = max(0.0, min(1.0, self.rng.normal(0, 0.25)))
        self.warp = max(0.0, min(1.0, self.rng.normal(1 if rnd() <= 0.3 else 0, 1)))
        self.speed = u(0.1, 0.35)
        self.spawn_chance = u(0.001, 0.015)
        self.direction = 1 if rnd() <= 0.5 else -1

    def setup(self):
        r = self.rng
        self.pyrng = random.Random(self.seed)
        self.rnd = self.pyrng.random
        of = OfNoise(self.seed)
        noise_seed = r.uniform(0, 1000)
        t = np.linspace(0, 1, TABLE)
        self.table = of.n3(t[:, None], t[None, :], noise_seed)       # [x, y]
        possible = [20, 45, 60, 90, 120, 160]
        self.angles = [possible[int(self.rnd() * len(possible))]
                       for _ in range(2 if self.rnd() <= 0.2 else 1)]
        self.changes = 0
        if self.rnd() <= 0.35:
            self.changes = int(self.rnd() * 3) + 1
        self._randomise()
        self.change_index = 1
        self.sim_t = 0
        self.id_state = np.array([1], dtype=np.int64)          # last id handed out
        self.in_use = np.zeros(MAX_IDS, dtype=np.uint8)
        self.death_t = np.full(MAX_IDS, -(2 ** 30), dtype=np.int32)
        count = int(self.rnd() * 40) + 1
        self.X, self.Y, self.A, self.SM = (np.zeros(CAPACITY) for _ in range(4))
        self.CI = np.zeros(CAPACITY, dtype=np.int64)
        self.SH = np.zeros(CAPACITY, dtype=np.int64)
        self.ID = np.zeros(CAPACITY, dtype=np.int64)
        self.PA = np.zeros(CAPACITY, dtype=np.int64)
        self.parent_of = np.zeros(MAX_IDS, dtype=np.int32)
        for j in range(count):
            self.X[j], self.Y[j] = self.rnd() * SIZE, self.rnd() * SIZE
            self.A[j] = int(self.rnd() * 10) * self._angle()
            self.ID[j] = self._new_id(0)
            if self.rnd() <= self.circle_chance:
                self.CI[j] = -1 if self.rnd() >= 0.5 else 1
            self.SM[j] = 0.2 + 1.8 * self.rnd()
            if self.rnd() <= 0.025:
                self.SM[j] = 8.0
            self.SH[j] = int(self.rnd() * 80)
        self.n = count
        self.vis = np.zeros((SIZE, SIZE), dtype=np.int32)
        self.vis_t = np.zeros((SIZE, SIZE), dtype=np.int32)
        self.count0 = count
        seed_kernel_rng(self.seed)
        self._make_canvas((255, 255, 255))
        m = int(round(self.px(100)))
        paper_grain(self.canvas.buf, r, m, self.width - m + 1, self.height - m + 1)
        self.base = self.canvas.buf.copy()
        self.ink = np.zeros((self.height, self.width), dtype=np.uint8)
        self.ink_t = np.zeros((self.height, self.width), dtype=np.int32)
        self.sim_t = 0

    def _angle(self):
        return self.angles[int(self.rnd() * len(self.angles))]

    def _new_id(self, trail):
        nid = int(alloc_id(self.id_state, self.in_use, self.death_t, self.sim_t, trail, MAX_IDS - 1))
        if nid:
            self.parent_of[nid] = 0                 # a recycled id must not keep an old parent
        return nid

    def _respawn(self, trail=0):
        """Keep the animation alive: replace walkers that died with new ones at random spots."""
        floor = max(self.count0, self.min_walkers)
        while self.n < floor and self.n < CAPACITY:
            nid = self._new_id(trail)
            if not nid:
                break
            j, rnd = self.n, self.rnd
            self.X[j], self.Y[j] = rnd() * SIZE, rnd() * SIZE
            self.A[j] = int(rnd() * 10) * self._angle()
            self.ID[j], self.PA[j] = nid, 0
            self.CI[j] = (-1 if rnd() >= 0.5 else 1) if rnd() <= self.circle_chance else 0
            self.SM[j] = 8.0 if rnd() <= 0.025 else 0.2 + 1.8 * rnd()
            self.SH[j] = int(rnd() * 80)
            self.n += 1

    def _run(self, nsteps, trail=0):
        self.n = walker_steps(
            nsteps, self.n, self.id_state, self.in_use, self.death_t, self.X, self.Y, self.A,
            self.SM, self.CI, self.SH,
            self.ID, self.PA, self.parent_of, self.vis, self.vis_t, trail, self.ink, self.ink_t,
            self.sim_t, self.table,
            SIZE, self.k, self.acceleration, self.circle_chance, self.distortion, self.distort_level,
            self.warp, self.speed, self.spawn_chance, self.direction,
            np.array(self.angles, dtype=np.float64))
        self.sim_t += nsteps

    def advance(self):
        if (self.change_index <= self.changes
                and self.done >= self.change_index * self.plan / (self.changes + 1)):
            self.change_index += 1
            self._randomise()
        self._run(STEP_BLOCK)

    def _draw_params(self, rng):
        return {}

    def begin_frame(self, P):
        pass

    def animate(self, frames, steps=None):
        """The simulation in motion: each frame shows only the last ``trail`` steps of every
        line, fading towards the tail, so the walkers appear to crawl across the page."""
        for _ in range(0, self.warmup, self.steps_per_frame):
            self._run(self.steps_per_frame, self.trail)
            self._respawn(self.trail)
        carry = 0.0
        for i in range(frames):
            if i:
                carry += self.steps_per_frame * self.multiplier(i)
                n, carry = int(carry), carry - int(carry)
                if n:
                    self._run(n, self.trail)
                    self._respawn(self.trail)
            yield self._image(fade=True)

    def image(self):
        return self._image(fade=False)

    def _image(self, fade):
        img = self.base.copy()
        painted = self.ink > 0
        shade = self.ink[painted, None].astype(np.float32) - 1
        if fade:
            alpha = np.clip(1.0 - (self.sim_t - self.ink_t[painted, None]) / self.trail, 0.0, 1.0)
            img[painted] = img[painted] * (1 - alpha) + shade * alpha
        else:
            img[painted] = shade
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        if self.label:
            img = draw_label(img, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (0, 0, 0))
        return img
