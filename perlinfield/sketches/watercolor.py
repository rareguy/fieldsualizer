"""Port of art-automata/watercolor, after Tyler Hobbs' generative watercolor technique."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..ofutil import draw_label, of_hsb
from .base import Sketch

VERTEX_COUNT = 6
FRAMES_PER_LAYER = 50
BASE = 2000


def _deform(vertices: np.ndarray, variation: np.ndarray, count: int, variance_mult: float, g):
    """Midpoint displacement of every edge, ``count`` times (``polygon::deform``)."""
    for _ in range(count):
        a, b = vertices[:-1], vertices[1:]
        mid = (a + b) / 2
        new_var = (variation[:-1] / 2 + variation[1:] / 2) * 0.9
        variance = variance_mult * new_var * np.hypot(*(a - b).T)
        new = mid + g.normal(0, 1, mid.shape) * variance[:, None]
        n = vertices.shape[0]
        out = np.empty((2 * n - 1, 2))
        out[0::2], out[1::2] = vertices, new
        outv = np.empty(2 * n - 1)
        outv[0::2], outv[1::2] = variation, new_var
        vertices, variation = out, outv
    return vertices, variation


class Watercolor(Sketch):
    supports_loop = True
    name = "watercolor"
    method = "watercolor"
    description = "Layers of translucent, repeatedly deformed polygons that bleed into clouds."
    base_size = 2000
    default_steps = FRAMES_PER_LAYER
    options = {"label": "print the seed under the artwork (default True)"}

    def __init__(self, *args, label: bool = True, **kwargs):
        self.label = bool(label)
        super().__init__(*args, **kwargs)

    def _draw_params(self, rng):
        """Base polygons (14 vertices per layer), their roughness and the layer colours."""
        g = rng.g
        step = BASE // VERTEX_COUNT
        n_layers = self.layers
        verts = np.zeros((n_layers, 2 * (VERTEX_COUNT + 1), 2))
        var = np.zeros((n_layers, 2 * (VERTEX_COUNT + 1)))
        colors = np.zeros((n_layers, 3))
        xs = np.arange(VERTEX_COUNT + 1) * step
        for i in range(1, n_layers + 1):
            y = BASE // (n_layers + 1) * i
            top = np.stack([xs + g.normal(0, 1, xs.size) * 20, y + g.normal(0, 1, xs.size) * self.ydev], 1)
            var_top = np.clip(np.where(g.random(xs.size) > self.dep_chance,
                                       g.normal(1, self.var_dev, xs.size), 0), 0, 1)
            y2 = y + self.yshift * rng.uniform(0.9, 1.1)
            bottom = np.stack([xs[::-1] + g.normal(0, 1, xs.size) * 20,
                               y2 + g.normal(0, 1, xs.size) * self.ydev], 1)
            var_bottom = np.clip(g.normal(1, 0.1, xs.size), 0, 1)
            verts[i - 1] = np.vstack([top, bottom])
            var[i - 1] = np.concatenate([var_top, var_bottom])
            aa = self.hues[int(rng.uniform(0, 3))]
            aa = (aa + int(rng.uniform(0, 20))) % 255
            dark_chance = 0.9 + (i - 1) / max(1, n_layers - 1) * (0.08 - 0.9)
            bright = rng.uniform(0, 25) if rng.uniform(0, 1) > dark_chance else rng.uniform(100, 200)
            colors[i - 1] = of_hsb(aa, rng.uniform(230, 250), bright)[:3]
        return dict(verts=verts, var=var, colors=colors)

    def setup(self):
        r = self.rng
        self.layers = int(r.uniform(7, 10))
        self.yshift = r.uniform(300, 500)
        self.ydev = r.uniform(30, 100)
        self.var_dev = r.uniform(0.1, 0.4)
        self.dep_chance = r.uniform(0.02, 0.08)
        self.variance_mult = r.uniform(0.55, 0.65)
        self.hues = [int(r.uniform(0, 255)), int(r.uniform(0, 255))]
        self.hues.append((self.hues[0] + 127 + int(r.uniform(0, 10))) % 255)
        self.params0 = self._param_cache[0] = self._draw_params(r)
        # the layer colours are set once by the seed and never animated
        self.layer_colors = self.params0.pop("colors")
        self._make_canvas((255, 255, 255))
        self.alpha_scale = 1.0
        self.begin_frame(self.params0)

    def begin_frame(self, P):
        """Deform each base polygon five times with fixed random streams (so a small change
        in the base gives a small change in the result) and clear the paper."""
        self.polygons = []
        for i in range(self.layers):
            g = np.random.default_rng([self.seed, 50, i])
            self.polygons.append(_deform(P["verts"][i], P["var"][i], 5, self.variance_mult, g))
        self.colors = [self.layer_colors[i] for i in range(self.layers)]
        self.counts = [0] * self.layers
        self.canvas.clear((255, 255, 255))
        self.frame_g = np.random.default_rng([self.seed, 99])
        self.alpha = 0.02

    def render_frame(self, t, steps=None):
        """Full painting at time t. Fewer wash passes are drawn, each proportionally stronger."""
        self.begin_frame(self.params_at(t))
        passes = self.frame_steps if steps is None else int(steps)
        passes = max(1, min(FRAMES_PER_LAYER, passes))
        self.alpha = 0.02 * FRAMES_PER_LAYER / passes
        self.done, self.plan = 0, passes
        for _ in range(passes):
            self.advance()
            self.done += 1
        return self.image()

    def advance(self):
        g, k = self.frame_g, self.k
        for i, (verts, var) in enumerate(self.polygons):
            if self.counts[i] >= FRAMES_PER_LAYER:
                continue
            self.counts[i] += 1
            v, _ = _deform(verts, var, 4, self.variance_mult, g)
            v = np.vstack([[0, v[0, 1]], v]) * k
            self._fill(v, self.colors[i])

    def _fill(self, pts, rgb):
        """Even-odd polygon fill blended at 2% alpha (restricted to the bounding box)."""
        x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 1, [self.width, self.height])
        if x1 <= x0 or y1 <= y0:
            return
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(mask).polygon([(float(a - x0), float(b - y0)) for a, b in pts], fill=255)
        a = np.minimum(1.0, np.asarray(mask, dtype=np.float32) / 255.0 * self.alpha)[..., None]
        region = self.canvas.buf[y0:y1, x0:x1]
        region[:] = region * (1 - a) + np.asarray(rgb, dtype=np.float32) * a

    def image(self):
        img = self.canvas.buf.copy()
        img = img * img / 255.0                        # multiply the picture by itself: more saturation
        m = int(round(self.px(100)))
        img[:m], img[-m:], img[:, :m], img[:, -m:] = 255, 255, 255, 255
        out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        if self.label:
            out = draw_label(out, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (0, 0, 0))
        return out
