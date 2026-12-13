"""Smooth interpolation through a sequence of parameter sets.

A smoothstep blend between two sets slows every parameter to a stop at every set, so the
animation pulses from picture to picture. Here each parameter follows a Catmull-Rom cubic
through the sets instead: the slope at a set is the average slope of the two segments around
it, so the motion carries straight through and nothing rests at a set. Near a peak the curve
may swing a little past it (that is what keeps it moving); to stop a magnitude from straying far
out of its natural range, values are clamped to the range of the four neighbouring sets widened
by ``OVERSHOOT`` of its width.
"""
from __future__ import annotations

import numpy as np

OVERSHOOT = 0.35        # how far past its neighbours' range a value may swing, as a share of that range


def tangent(prev, cur, nxt):
    """Slope at ``cur``; ``prev`` is None at the very start (one-sided slope there)."""
    if prev is None:
        return nxt - cur
    return (nxt - prev) / 2


def hermite(p0, p1, m0, m1, s):
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)


def cubic(pm1, p0, p1, p2, s):
    """Value at fraction ``s`` (0..1) of the segment p0 -> p1, given the sets either side.

    ``pm1`` is the set before ``p0`` (None for the first segment). Arrays or scalars.
    """
    v = hermite(p0, p1, tangent(pm1, p0, p1), tangent(p0, p1, p2), s)
    known = [x for x in (pm1, p0, p1, p2) if x is not None]
    lo, hi = np.minimum.reduce(known), np.maximum.reduce(known)
    margin = OVERSHOOT * (hi - lo)
    return np.clip(v, lo - margin, hi + margin)


def cubic_scalar(pm1, p0, p1, p2, s):
    """Pure-python ``cubic`` for single floats (fast when called very many times)."""
    m0 = p1 - p0 if pm1 is None else (p1 - pm1) / 2
    m1 = (p2 - p0) / 2
    s2, s3 = s * s, s * s * s
    v = ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
         + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)
    known = (p0, p1, p2) if pm1 is None else (pm1, p0, p1, p2)
    lo, hi = min(known), max(known)
    margin = OVERSHOOT * (hi - lo)
    return min(max(v, lo - margin), hi + margin)


def unwrap_degrees(ref, x):
    """``x`` shifted by whole turns to lie within 180 degrees of ``ref``."""
    return ref + ((x - ref + 180.0) % 360.0) - 180.0
