"""Helpers standing in for the openFrameworks calls used by the art-automata sketches."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .color import hsv_to_rgb
from .noise import PerlinFractal


class OfNoise:
    """Stand-in for ``ofNoise``: smooth noise with feature size ~1 unit, returned in [0, 1].

    openFrameworks uses simplex noise; this uses single-octave Perlin noise, which has the
    same scale and a similar value distribution.
    """

    def __init__(self, seed: int):
        self._p = PerlinFractal(seed + 77, octaves=1, frequency=1.0)

    def n3(self, x, y, z):
        return 0.5 + 0.5 * np.clip(self._p.noise3(x, y, z), -1.0, 1.0)

    def n4(self, x, y, z, w):
        """4D noise approximated by offsetting the 3D lattice by ``w``."""
        return self.n3(np.asarray(x) + w * 7.31, np.asarray(y) + w * 3.17, np.asarray(z) + w * 5.71)


def of_hsb(h, s, b, a=255.0):
    """``ofColor::setHsb``: all channels 0..255. Returns float RGBA."""
    r, g, bl = hsv_to_rgb(h / 255.0 * 360.0, s / 255.0, b / 255.0)
    return np.array([r, g, bl, a], dtype=np.float64)


def float_hsb(h, s, b):
    """``ofFloatColor::setHsb``: hue, saturation, brightness in 0..1. Accepts arrays."""
    h = np.asarray(h, dtype=np.float64) % 1.0
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    h6 = h * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    v = np.broadcast_to(np.asarray(b, dtype=np.float64), h.shape)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    bl = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, bl], axis=-1) * 255.0


def paper_grain(buf: np.ndarray, rng, lo: int, hi_x: int, hi_y: int, alpha: float = 60 / 255):
    """Speckled paper: gaussian grey dots at low alpha over ``buf[lo:hi_y, lo:hi_x]``."""
    shade = np.clip(np.trunc(rng.g.normal(240, 30, size=(hi_y - lo, hi_x - lo))), 0, 255)
    region = buf[lo:hi_y, lo:hi_x]
    region[:] = shade[..., None] * alpha + region * (1 - alpha)


def draw_label(img: np.ndarray, text: str, center, size: int, color) -> np.ndarray:
    pil = Image.fromarray(img)
    try:
        font = ImageFont.load_default(size=max(8, int(size)))
    except TypeError:                                  # Pillow < 10.1
        font = ImageFont.load_default()
    ImageDraw.Draw(pil).text(center, text, fill=tuple(int(c) for c in color), font=font, anchor="mm")
    return np.asarray(pil)


_GLYPH_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
]


def find_glyph_font(explicit: Optional[str] = None) -> Optional[str]:
    """A TrueType font that has arrows, box drawing and geometric shapes, if one exists."""
    candidates = [explicit] if explicit else []
    candidates += [os.environ.get("PERLINFIELD_FONT")] + _GLYPH_FONTS
    here = Path(__file__).resolve().parents[2]
    candidates += [str(p) for p in here.glob("art-automata/hexgrid/bin/data/segoe.ttf")]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def in_borders(x, y, width, height, margin, g):
    """The 100px frame test, with the original's gaussian jitter on each edge."""
    n = np.shape(x)
    return ((x > margin + g.normal(0, 2, n)) & (x < width - margin + g.normal(0, 2, n)) &
            (y > margin + g.normal(0, 2, n)) & (y < height - margin + g.normal(0, 2, n)))
