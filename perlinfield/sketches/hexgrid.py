"""Port of art-automata/hexgrid: lines, curves and glyphs scattered over a triangle/square/hex grid."""
from __future__ import annotations

import math
import random
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..interp import cubic_scalar
from ..ofutil import OfNoise, draw_label, find_glyph_font, of_hsb, paper_grain
from .base import RATE_SPREAD, Sketch

RATE_LO, RATE_HI = RATE_SPREAD

SQ3 = math.sqrt(3) / 2          # the C++ macro `sq3` is sqrt(3)/2
SS = 2                          # supersampling factor for anti-aliased shapes
GLYPH_BLOCKS = [(0x2300, 0x23E8), (0x25FF, 0x25A0), (0x259F, 0x2500), (0x2190, 0x21FF)]


def _bezier(p, steps=20):
    t = np.linspace(0, 1, steps + 1)[:, None]
    p = np.asarray(p, dtype=float)
    return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3])


class Hexgrid(Sketch):
    name = "hexgrid"
    method = "hexgrid"
    description = "Random lines, filled Bezier curves and glyphs on a triangular, square or hex grid."
    base_size = 2000
    default_steps = 200
    default_pace = 0.005       # whole shapes appear and vanish, so move more gently
    supports_loop = True
    options = {
        "label": "print the seed under the artwork (default True)",
        "font": "TrueType font with arrows/box-drawing glyphs (default: auto-detect, else no glyphs)",
    }

    def __init__(self, *args, label: bool = True, font: Optional[str] = None, **kwargs):
        self.label = bool(label)
        self.font_path = find_glyph_font(font)
        super().__init__(*args, **kwargs)

    DRIFT = 0.5          # noise units the field slides per epoch

    @staticmethod
    def _palette(rng):
        """The three colours of the picture, set once by the seed: two random hues plus a third
        roughly opposite the first, each with its own saturation and brightness."""
        hues = [int(rng.uniform(0, 255)), int(rng.uniform(0, 255))]
        hues.append((hues[0] + 127 + int(rng.uniform(0, 10))) % 255)
        colors = []
        for h in hues:
            s = int(rng.uniform(50, 80) if rng.uniform(0, 1) <= 0.5 else rng.uniform(150, 190))
            b = int(rng.uniform(60, 100) if rng.uniform(0, 1) <= 0.5 else rng.uniform(170, 230))
            colors.append(of_hsb(h, s, b)[:3])
        return np.array(colors)

    def _draw_params(self, rng):
        """The three chances that decide which shapes are drawn (the palette is not animated)."""
        safe = 0.03
        return dict(line_chance=rng.uniform(safe, 1 - safe), fill_chance=rng.uniform(safe, 1 - safe),
                    letter_chance=rng.normal(0, 0.5))

    def setup(self):
        r = self.rng
        self.of = OfNoise(self.seed)
        self.ns = r.uniform(0, 1000)
        W = self.base_size
        self.palette = self._palette(r)                    # fixed for the seed, never animated
        self.params0 = self._param_cache[0] = self._draw_params(r)
        self.grid = ["triangle", "square", "hex"][int(r.uniform(0, 3))]
        r.uniform(0.03, 4)                                  # noise_mult, unused upstream
        gs = self.gs = r.uniform(35, 130)
        self.font_size = gs * 0.8
        self.N = int(r.uniform(0, 20)) + 1
        self.rotated = r.uniform(0, 1) <= 0.5

        xs, x = [], 0.0
        while x <= W:
            xs.append(x)
            x += gs * SQ3 * 2 if self.grid == "hex" else gs
        ys, y = [], 0.0
        while y <= W:
            ys.append(y)
            y += gs * SQ3 if self.grid == "triangle" else gs if self.grid == "square" else gs * 1.5
        self.xs, self.ys = xs, ys
        self.gx, self.gy = np.meshgrid(xs, ys, indexing="ij")
        # fixed per-cell noise offsets (the original adds fresh gaussian noise on every call)
        self.cell_gauss = r.g.normal(0, 0.2, size=(len(xs), len(ys), 2))
        self.n_strokes = int(r.uniform(0, self.N))          # a few long strokes across the page
        self.stroke_color = [int(r.uniform(0, 3)) for _ in range(self.n_strokes)]
        self.stroke_u = [r.uniform(0, 1) for _ in range(self.n_strokes)]

        self._make_canvas((255, 255, 255))
        paper_grain(self.canvas.buf, r, 0, self.width, self.height)
        self.base = self.canvas.buf.copy()
        self.margin = int(round(self.px(100)))
        self.font = None
        self._vcache, self._vprev = {}, {}
        self.prims = self._generate(0.0, self.params0)
        self._new_layer()
        self.drawn = 0

    def _new_layer(self):
        self.layer = Image.new("RGBA", (self.width * SS, self.height * SS), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)

    # -- pass 1: decide every primitive at time t, in the original's drawing order -------
    def _option_points(self, x, y, second):
        gs = self.gs
        if self.grid == "triangle":
            if second:
                return [(x + gs, y), (x + gs / 2, y - gs * SQ3), (x + gs * 1.5, y - gs * SQ3)]
            return [(x, y), (x + gs, y), (x + gs / 2, y - gs * SQ3)]
        if self.grid == "hex":
            return [(x, y), (x + gs * SQ3, y - gs / 2), (x + gs * SQ3 * 2, y),
                    (x, y + gs), (x + gs * SQ3, y + gs * 1.5), (x + gs * SQ3 * 2, y + gs)]
        return [(x, y), (x + gs, y), (x + gs, y + gs), (x, y + gs)]

    def _pick(self, x, y, rnd, second):
        gs = self.gs
        w = self._option_points(x, y, second)
        u = w[int(rnd() * len(w))]
        if self.grid == "triangle":
            return ((0 if int(y) // int(gs * SQ3) % 2 else gs / 2) + u[0], u[1])
        if self.grid == "hex":
            return ((0 if int(y) // int(gs * 1.5) % 2 else gs * SQ3) + u[0], u[1])
        return u

    def _verts(self, x, y, key, epoch, second):
        """The four corner picks of one shape for one epoch. Cached for this and the previous
        frame (a shape asks for the same epochs frame after frame)."""
        ck = (epoch, key, second)
        v = self._vcache.get(ck)
        if v is None:
            v = self._vprev.get(ck)
            if v is None:
                rr = random.Random(self.seed * 7919 + key * 104729 + epoch * 1299709)
                v = [self._pick(x, y, rr.random, second) for _ in range(4)]
            self._vcache[ck] = v
        return v

    def _clock(self, rate, t):
        """Epoch indices (previous, current, next, next+1) and fraction for a shape whose
        clock runs at ``rate``. Indices wrap when looping; None means before the first epoch."""
        L = self.loop_epochs
        if L:
            cycle = max(2, int(round(rate * L)))
            rate = cycle / L
        tau = t * rate
        e = int(tau // 1)
        eps = [e + d for d in (-1, 0, 1, 2)]
        if L:
            eps = [x % cycle for x in eps]
        return [x if x >= 0 else None for x in eps], tau - e

    @staticmethod
    def _path(sets, f):
        """Cubic through four corner sets (the first may be None), at fraction ``f``."""
        pm, p0, p1, p2 = sets
        out = []
        for j in range(4):
            out.append(tuple(
                cubic_scalar(None if pm is None else pm[j][c], p0[j][c], p1[j][c], p2[j][c], f)
                for c in (0, 1)))
        return out

    def _generate(self, t, P):
        """All primitives of the picture at time ``t`` (epochs).

        Every shape owns a stable random stream, so as the noise field drifts the picture
        changes smoothly: shapes appear and vanish where the noise crosses a threshold, and
        the Bezier control points glide between the corners picked for epoch e and e + 1.
        """
        W, N = self.base_size, self.N
        z = self.ns + self.DRIFT * self.slide(t)
        self._vprev, self._vcache = self._vcache, {}

        def base(zz):
            n = (self.of.n3(self.gx / W, self.gy / W, zz)
                 + 0.5 * self.of.n3(self.gx * 2 / W, self.gy * 2 / W, zz))
            return np.minimum(1.0, n)
        b0, b1, b2 = base(z), base(z + 1000), base(z + 2000)
        colors = self.palette
        line_c, fill_c, letter_c = float(P["line_chance"]), float(P["fill_chance"]), float(P["letter_chance"])
        use_glyphs = self.font_path is not None
        prims = []

        def shape(v, color, fill, line):
            if line:
                prims.append(("line", v[0], v[1], color))
                prims.append(("line", v[2], v[3], color))
            else:
                prims.append(("bez", v, color, fill))

        passes = 2 if self.grid == "triangle" else 1
        for ix, x in enumerate(self.xs):
            for iy, y in enumerate(self.ys):
                for second in range(passes):
                    n = int((b0[ix, iy] + self.cell_gauss[ix, iy, second]) * N)
                    for i in range(1, n + 1):
                        key = ((ix * 7349 + iy) * 131 + i) * 2 + second
                        rr = random.Random(self.seed * 1000003 + key)
                        g_color, g_fill, g_line, g_letter = (rr.gauss(0, 0.2) for _ in range(4))
                        epochs, f = self._clock(RATE_LO + (RATE_HI - RATE_LO) * rr.random(), t)
                        v = self._path([None if ep is None else self._verts(x, y, key, ep, second)
                                        for ep in epochs], f)
                        color = colors[min(2, max(0, int((b2[ix, iy] + g_color) * 3)))]
                        if use_glyphs and i == 1 and not second and b2[ix, iy] + g_letter <= letter_c:
                            blk = GLYPH_BLOCKS[int(rr.random() * len(GLYPH_BLOCKS))]
                            code = int(rr.uniform(0, blk[1] - blk[0]) + blk[0])
                            prims.append(("glyph", chr(code), (x, y), color))
                        shape(v, color, b0[ix, iy] + g_fill <= fill_c, b1[ix, iy] + g_line <= line_c)
        nx, ny = len(self.xs), len(self.ys)
        for j in range(self.n_strokes):
            ends = []
            epochs, f = self._clock(RATE_LO + (RATE_HI - RATE_LO) * random.Random(self.seed * 131 + j).random(), t)
            for ep in epochs:
                if ep is None:
                    ends.append(None)
                    continue
                rr = random.Random(self.seed * 31 + j * 977 + ep * 1299709)
                pts = []
                for _ in range(4):
                    cx, cy = int(rr.random() * nx), int(rr.random() * ny)
                    pts.append(self._pick(self.xs[cx], self.ys[cy], rr.random, False))
                ends.append(pts)
            shape(self._path(ends, f), colors[self.stroke_color[j]], False, self.stroke_u[j] <= line_c)
        return prims

    # -- pass 2: rasterise primitives ------------------------------------------------
    def _xf(self, p):
        """Apply the optional translate/scale/rotate of the C++ matrix stack, then to pixels."""
        x, y = float(p[0]), float(p[1])
        if self.rotated:
            c = s = math.sqrt(0.5)
            x, y = (x * c - y * s) * 1.3 + self.base_size / 2, (x * s + y * c) * 1.3 - self.base_size / 2
        return (x * self.k * SS, y * self.k * SS)

    def _rgb(self, c):
        return tuple(int(v) for v in c) + (255,)

    def _line(self, pts, color):
        self.draw.line([self._xf(p) for p in pts], fill=self._rgb(color), width=SS, joint="curve")

    def _glyph(self, ch, pos, color):
        if self.font is None:
            scale = (1.3 if self.rotated else 1.0) * self.k * SS
            self.font = ImageFont.truetype(self.font_path, max(4, int(round(self.font_size * scale))))
        l, t, r_, b = self.font.getbbox(ch)
        scale = (1.3 if self.rotated else 1.0) * self.k * SS
        rw, rh = (r_ - l) / scale, (b - t) / scale          # glyph box in grid units
        x, y = pos
        gx = x + (self.gs - rw) / 2
        gy = y - (self.gs - rh) / 2
        cx, cy = self._xf((gx, gy))
        T = int(self.font.size * 3)
        tile = Image.new("RGBA", (T, T), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((T / 2, T / 2), ch, font=self.font, fill=self._rgb(color), anchor="ls")
        if self.rotated:
            tile = tile.rotate(-45, resample=Image.BILINEAR)
        self.layer.alpha_composite(tile, (int(cx - T / 2), int(cy - T / 2)))

    def _draw_prim(self, prim):
        kind = prim[0]
        if kind == "line":
            self._line([prim[1], prim[2]], prim[3])
        elif kind == "bez":
            curve = _bezier(prim[1])
            if prim[3]:
                self.draw.polygon([self._xf(p) for p in curve], fill=self._rgb(prim[2]))
            self._line(curve, prim[2])
        else:
            try:
                self._glyph(prim[1], prim[2], prim[3])
            except (OSError, ValueError):
                pass

    def begin_frame(self, P):
        pass

    def render_frame(self, t, steps=None):
        """A complete picture at time ``t``: generate every shape, then draw them all."""
        self.prims = self._generate(t, self.params_at(t))
        self._new_layer()
        for prim in self.prims:
            self._draw_prim(prim)
        self.drawn = len(self.prims)
        return self.image()

    def advance(self):
        per = max(1, math.ceil(len(self.prims) / max(1, self.plan)))
        for prim in self.prims[self.drawn: self.drawn + per]:
            self._draw_prim(prim)
        self.drawn += per

    def image(self):
        small = self.layer.convert("RGBa").reduce(SS)
        arr = np.asarray(small, dtype=np.float32)
        out = arr[..., :3] + self.base * (1 - arr[..., 3:4] / 255.0)
        m = self.margin
        out[:m], out[-m:], out[:, :m], out[:, -m:] = 255, 255, 255, 255
        img = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        if self.label:
            img = draw_label(img, format(self.seed, "x"), (self.width / 2, self.height - self.px(50)),
                             self.px(30), (0, 0, 0))
        return img
