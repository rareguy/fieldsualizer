"""Colour helpers. Colours are float RGBA arrays with channels in 0..255."""
from __future__ import annotations

import numpy as np

from .rng import Rng


def constrain(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi) if isinstance(v, np.ndarray) else (lo if v < lo else hi if v > hi else v)


def mathmap(v, lo1, hi1, lo2, hi2):
    return (v - lo1) / (hi1 - lo1) * (hi2 - lo2) + lo2


def hsv_to_rgb(h: float, s: float, v: float):
    """Port of the C++ ``hsv2rgb``: h in degrees, s and v in 0..1, returns 0..255."""
    if s <= 0.0:
        return v * 255.0, v * 255.0, v * 255.0
    hh = 0.0 if h >= 360.0 else h
    hh /= 60.0
    i = int(hh)
    ff = hh - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * ff)
    t = v * (1.0 - s * (1.0 - ff))
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return r * 255.0, g * 255.0, b * 255.0


def hsv(h: float, s: float, v: float, a: float = 255.0) -> np.ndarray:
    r, g, b = hsv_to_rgb(h, s, v)
    return np.array([r, g, b, a], dtype=np.float64)


def rgba(r, g, b, a=255.0) -> np.ndarray:
    return np.array([r, g, b, a], dtype=np.float64)


def lerp_rgba(c1, c2, t):
    """SFML-style interpolate: per-channel linear mix, clamped to 0..255 and truncated.

    ``t`` may be a scalar or an array; ``c1``/``c2`` may be (4,) or (N, 4).
    The C++ code lets out-of-range values wrap (undefined behaviour); this clamps.
    """
    c1 = np.asarray(c1, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    out = c1 + t[..., None] * (c2 - c1)
    return np.floor(np.clip(out, 0.0, 255.0))


def random_palette(rng: Rng, length: int, alpha: float, sat: float, vib: float,
                   hue: float, core: int = 1):
    """Port of ``randomPalette``: golden-ratio core hues plus gaussian neighbours."""
    phi = 0.618033988749895
    palette, hues = [], []
    h = hue
    for _ in range(core):
        h = ((h / 360.0 + phi) % 1.0) * 360.0
        hues.append(h)
        palette.append(np.floor(hsv(h, sat, vib, int(alpha))))
    for _ in range(length - core):
        base = hues[rng.randint(0, core - 1)]
        h = rng.normal(base, 60)
        s = constrain(rng.normal(sat * 0.95, 0.3), 0.0, 1.0)
        v = constrain(rng.normal(vib * 0.95, 0.2), 0.0, 1.0)
        palette.append(np.floor(hsv(h, s, v, int(alpha))))
    return palette
