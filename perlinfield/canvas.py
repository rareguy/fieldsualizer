"""Software rasteriser standing in for SFML's RenderTexture.

All drawing in the original is single pixels or tiny rectangles blended either with
SFML's default alpha blend or ``BlendAdd``. Both are done here with numpy on a float
RGB buffer (0..255), vectorised over whole batches of points.
"""
from __future__ import annotations

import numpy as np


class Canvas:
    def __init__(self, width: int, height: int, fill=(0, 0, 0)):
        self.w = int(width)
        self.h = int(height)
        self.buf = np.empty((self.h, self.w, 3), dtype=np.float32)
        self.buf[:] = np.asarray(fill, dtype=np.float32)[:3]
        self.flat = self.buf.reshape(-1, 3)

    # -- whole-canvas operations ---------------------------------------
    def clear(self, color):
        self.buf[:] = np.asarray(color, dtype=np.float32)[:3]

    def gradient_quad(self, tl, tr, br, bl):
        """Alpha-blend a full-canvas quad with per-corner RGBA (two Gouraud triangles)."""
        tl, tr, br, bl = (np.asarray(c, dtype=np.float32) for c in (tl, tr, br, bl))
        u = ((np.arange(self.w, dtype=np.float32) + 0.5) / self.w)[None, :]
        v = ((np.arange(self.h, dtype=np.float32) + 0.5) / self.h)[:, None]
        upper = (u >= v)[..., None]
        c_upper = tl + (u - v)[..., None] * (tr - tl) + v[..., None] * (br - tl)
        c_lower = tl + u[..., None] * (br - tl) + (v - u)[..., None] * (bl - tl)
        col = np.where(upper, c_upper, c_lower)
        a = col[..., 3:4] / 255.0
        self.buf *= (1.0 - a)
        self.buf += col[..., :3] * a
        np.clip(self.buf, 0, 255, out=self.buf)

    def blend_over(self, rgb, alpha):
        """Alpha blend a colour onto every pixel; ``alpha`` is an (H, W) array in 0..1."""
        a = np.asarray(alpha, dtype=np.float32)[..., None]
        self.buf *= (1.0 - a)
        self.buf += np.asarray(rgb, dtype=np.float32)[:3] * a

    def add_image(self, img):
        self.buf += img
        np.clip(self.buf, 0, 255, out=self.buf)

    def to_uint8(self) -> np.ndarray:
        return np.clip(np.rint(self.buf), 0, 255).astype(np.uint8)

    # -- point and rectangle drawing -----------------------------------
    def draw(self, x, y, rgba, mode: str = "add", size: int = 1, point: bool = False):
        """Draw ``size`` x ``size`` pixel rectangles with top-left at float (x, y).

        ``rgba`` is (4,) or (N, 4) with alpha in 0..255. ``mode`` is ``"add"`` or
        ``"alpha"``. With ``point=True`` the pixel containing (x, y) is used, like
        ``sf::Points``; otherwise rectangle rasterisation rules are used.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        rgba = np.asarray(rgba, dtype=np.float64)
        if rgba.ndim == 1:
            rgba = np.broadcast_to(rgba, (x.size, 4))
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.all():
            x, y, rgba = x[ok], y[ok], rgba[ok]
        if x.size == 0:
            return
        off = 0.0 if point else 0.5
        ix = np.floor(np.clip(x + off, -1e9, 1e9)).astype(np.int64)
        iy = np.floor(np.clip(y + off, -1e9, 1e9)).astype(np.int64)
        for dy in range(size):
            for dx in range(size):
                self._apply(ix + dx, iy + dy, rgba, mode)

    def _apply(self, ix, iy, rgba, mode):
        keep = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        if not keep.any():
            return
        if not keep.all():
            ix, iy, rgba = ix[keep], iy[keep], rgba[keep]
        flat_idx = iy * self.w + ix
        rgb = rgba[:, :3]
        a = np.clip(rgba[:, 3] / 255.0, 0.0, 1.0)
        if mode == "add":
            uniq, inv = np.unique(flat_idx, return_inverse=True)
            sums = np.empty((uniq.size, 3), dtype=np.float64)
            for c in range(3):
                sums[:, c] = np.bincount(inv, weights=rgb[:, c] * a, minlength=uniq.size)
            self.flat[uniq] = np.minimum(self.flat[uniq] + sums, 255.0)
        elif mode == "alpha":
            self._over(flat_idx, rgb, a)
        else:
            raise ValueError(f"unknown blend mode {mode!r}")

    def _over(self, flat_idx, rgb, a):
        """Exact sequential 'source over' for a batch, including repeated pixels.

        Points are sorted by pixel (stable, so draw order is kept). For a pixel hit by
        points 1..m in order: result = dst * prod(1 - a_i) + sum_i src_i a_i prod_{j>i}(1 - a_j).
        """
        order = np.argsort(flat_idx, kind="stable")
        idx, rgb, a = flat_idx[order], rgb[order], np.minimum(a[order], 0.999999)
        n = idx.size
        first = np.empty(n, dtype=bool)
        first[0] = True
        first[1:] = idx[1:] != idx[:-1]
        starts = np.nonzero(first)[0]
        gid = np.cumsum(first) - 1
        ends = np.append(starts[1:], n) - 1
        logs = np.log1p(-a)
        csum = np.cumsum(logs)
        suffix = csum[ends[gid]] - csum              # sum of log(1-a_j) for j after i in its group
        weight = a * np.exp(suffix)
        group_log = csum[ends] - (csum[starts] - logs[starts])
        trans = np.exp(group_log)
        pix = idx[starts]
        add = np.empty((starts.size, 3), dtype=np.float64)
        for c in range(3):
            add[:, c] = np.bincount(gid, weights=rgb[:, c] * weight, minlength=starts.size)
        self.flat[pix] = np.clip(self.flat[pix] * trans[:, None] + add, 0.0, 255.0)
