"""Port of art-automata/cell: stacked 1D cellular automata whose rule varies with noise."""
from __future__ import annotations

import numpy as np

from ..ofutil import OfNoise, draw_label, paper_grain
from .base import Sketch


class Cell(Sketch):
    name = "cell"
    method = "cellular automaton"
    description = "Elementary cellular automata, switching rules across the page by noise."
    base_size = 2000
    default_steps = 100
    options = {"label": "print the seed under the artwork (default True)"}

    def __init__(self, *args, label: bool = True, **kwargs):
        self.label = bool(label)
        super().__init__(*args, **kwargs)

    SCROLL = 0.1         # video: fraction of the grid height scrolled per epoch

    def _draw_params(self, rng):
        return {}

    def setup(self):
        r, g = self.rng, self.rng.g
        self.of = OfNoise(self.seed)
        self.noise_seed = r.uniform(0, 1000)
        self.res = res = int(r.uniform(150, 400))
        n = int(r.uniform(2, 8))
        self.params0 = self._param_cache[0] = {}
        self.coord_scale = r.uniform(1, 3)
        rnd_noise = r.uniform(0.001, 0.1)
        self.rules = np.array([int(r.uniform(0, 256)) for _ in range(n)])
        self.jitter_rng_seed = int(g.integers(0, 2 ** 31))
        self.first_row = g.random(res) <= 0.5
        self.rnd_noise = rnd_noise
        self.states = self._states(res)

        self._make_canvas((255, 255, 255))
        self.margin = int(round(self.px(100)))
        paper_grain(self.canvas.buf, r, self.margin, self.width - self.margin + 1,
                    self.height - self.margin + 1)
        self.base = self.canvas.buf.copy()

    def _states(self, rows):
        """Run the automaton for ``rows`` rows: each row is the previous one rewritten with the
        rule that the noise picks for each cell."""
        res, n = self.res, len(self.rules)
        gx, gy = np.meshgrid(np.arange(res), np.arange(rows), indexing="ij")
        total = 0.0
        for k, w in ((1, 1.0), (2, 0.5), (4, 0.25), (8, 0.125)):
            total = total + w * self.of.n3(gx / res * self.coord_scale * k,
                                           gy / res * self.coord_scale * k, self.noise_seed)
        jitter = np.stack([np.random.default_rng([self.jitter_rng_seed, y]).normal(1.0, self.rnd_noise, res)
                           for y in range(rows)], axis=1)       # per-row streams: taller grids extend shorter ones
        ind = np.clip(((n - 1) * np.minimum(1.0, total * jitter)).astype(int), 0, n - 1)
        states = np.zeros((res, rows), dtype=np.int64)
        states[:, 0] = self.first_row
        for y in range(1, rows):
            m = states[:, y - 1]
            left = np.zeros(res, dtype=np.int64)
            right = np.zeros(res, dtype=np.int64)
            left[1:] = m[:-1]
            right[:-1] = m[1:]
            states[:, y] = (self.rules[ind[:, y]] >> ((left << 2) + (m << 1) + right)) & 1
        return states

    def begin_frame(self, P):
        pass

    def animate(self, frames, steps=None):
        """Scroll down through a taller automaton; every frame is a window onto its output."""
        offsets = [self.frame_time(i) * self.SCROLL * self.res for i in range(frames)]
        self.states = self._states(self.res + int(np.ceil(max(offsets, default=0))) + 2)
        for off in offsets:
            yield self.image(offset=off, reveal=1.0)

    def advance(self):
        pass                                     # rows are revealed in image()

    def image(self, offset=0.0, reveal=None):
        if reveal is None:
            reveal = min(1.0, self.done / max(1, self.plan))
        visible = int(np.ceil(self.res * reveal))
        cell = (self.width - 2 * self.margin) / self.res
        sx = (np.arange(self.width) + 0.5 - self.margin) / cell
        sy = (np.arange(self.height) + 0.5 - self.margin) / cell
        ok_x = (sx >= 0) & (sx < self.res)
        ok_y = (sy >= 0) & (sy < min(visible, self.res))
        cx = np.floor(sx[ok_x]).astype(int)
        cy = np.floor(sy[ok_y] + offset).astype(int)
        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[np.ix_(ok_y, ok_x)] = self.states[np.ix_(cx, cy)].T.astype(bool)
        img = self.base.copy()
        img[mask] = 16
        out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        if self.label:
            out = draw_label(out, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (0, 0, 0))
        return out
