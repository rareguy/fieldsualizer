"""Hot loops. Uses numba when it is installed, otherwise plain Python."""
from __future__ import annotations

import math

import numpy as np

try:  # optional accelerator: pip install "perlinfield[fast]"
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover - depends on the environment
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn


@njit(cache=True)
def _orbit(n, a, f, p, v, x, y, t, out_x, out_y, out_d2):
    a0, a1, a2, a3, a4, a5 = a
    f0, f1, f2, f3, f4, f5 = f
    p0, p1, p2, p3, p4, p5 = p
    for i in range(n):
        xx = (a0 * math.pow(math.sin(f0 * x), p0)
              + a1 * math.pow(math.cos(f1 * y), p1)
              + a2 * math.pow(math.sin(f2 * t), p2))
        yy = (a3 * math.pow(math.cos(f3 * x), p3)
              + a4 * math.pow(math.sin(f4 * y), p4)
              + a5 * math.pow(math.sin(f5 * t), p5))
        t += v
        dx = (xx - x) * 10.0
        dy = (yy - y) * 10.0
        out_d2[i] = dx * dx + dy * dy
        x = xx
        y = yy
        out_x[i] = x
        out_y[i] = y
    return x, y, t


def attractor_orbit(n, a, f, p, v, x, y, t):
    """Iterate the sine/cosine-power attractor of fujii.cpp ``n`` times.

    x' = a0 sin(f0 x)^p0 + a1 cos(f1 y)^p1 + a2 sin(f2 t)^p2
    y' = a3 cos(f3 x)^p3 + a4 sin(f4 y)^p4 + a5 sin(f5 t)^p5

    Returns (xs, ys, d2, x, y, t) where ``d2`` is the squared length of ten times each
    step, the quantity the C++ code uses to pick colours.
    """
    xs = np.empty(n)
    ys = np.empty(n)
    d2 = np.empty(n)
    x, y, t = _orbit(int(n), tuple(map(float, a)), tuple(map(float, f)),
                     tuple(map(float, p)), float(v), float(x), float(y), float(t), xs, ys, d2)
    return xs, ys, d2, x, y, t


# ---------------------------------------------------------------------------
# 3D attractor of art-automata/fujii, with its extra periodic functions
# ---------------------------------------------------------------------------
@njit(cache=True)
def _fmod(x, y):
    return x - y * float(int(x / y))      # C fmod: result takes the sign of x


@njit(cache=True)
def _square(x):
    for _ in range(10):
        x = math.sin(x) * 2
    return x / 2


@njit(cache=True)
def _ssin(x, p):
    if p == -5:
        return _square(math.sin(x) * 2)
    elif p == -4:
        return (1.0 / math.cos(math.sin(x)) - 1.5) * 2
    elif p == -3:
        return math.cos(math.sin(x) * math.pi)
    elif p == -2:
        return math.sin(math.sin(x) * 2)
    elif p == -1:
        return abs(_fmod(x, 4.0) - 2) - 1
    elif p == 0:
        return math.asin(math.sin(x)) / (math.pi / 2)
    return math.pow(math.sin(x), p)


@njit(cache=True)
def _ccos(x, p):
    if p == -5:
        return _square(math.cos(x) * 2)
    elif p == -4:
        return (1.0 / math.cos(math.cos(x)) - 1.5) * 2
    elif p == -3:
        return math.cos(math.cos(x) * math.pi)
    elif p == -2:
        return math.sin(math.cos(x) * 2)
    elif p == -1:
        return abs(_fmod(x + 2, 4.0) - 2) - 1
    elif p == 0:
        return math.asin(math.cos(x)) / (math.pi / 2)
    return math.pow(math.cos(x), p)


@njit(cache=True)
def _orbit3(n, a, f, p1, p2, v, x, y, z, t, ox, oy, oz):
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 = a
    f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12 = f
    for i in range(n):
        xx = (a1 * _ssin(f1 * x, p1) + a2 * _ccos(f2 * y, p2)
              + a4 * _ssin(f4 * z, p1) + a5 * _ccos(f5 * t, p2))
        yy = (a6 * _ccos(f6 * x, p2) + a7 * _ssin(f7 * y, p1)
              + a8 * _ccos(f8 * z, p2) + a8 * _ssin(f8 * t, p1))
        zz = (a9 * _ssin(f9 * x, p1) + a10 * _ssin(f10 * y, p2)
              + a11 * _ccos(f11 * z, p1) + a12 * _ccos(f12 * t, p2))
        t += v
        x = xx
        y = yy
        z = zz
        ox[i] = x
        oy[i] = y
        oz[i] = z
    return x, y, z, t


def attractor_orbit3(n, a, f, p1, p2, v, x, y, z, t):
    """3D orbit with 12 amplitudes ``a`` / frequencies ``f`` (a[0] is a1).

    Returns (xs, ys, zs, x, y, z, t).
    """
    xs, ys, zs = np.empty(n), np.empty(n), np.empty(n)
    x, y, z, t = _orbit3(int(n), tuple(map(float, a)), tuple(map(float, f)), int(p1), int(p2),
                         float(v), float(x), float(y), float(z), float(t), xs, ys, zs)
    return xs, ys, zs, x, y, z, t


# ---------------------------------------------------------------------------
# art-automata/walker simulation
# ---------------------------------------------------------------------------
@njit(cache=True)
def seed_kernel_rng(seed):
    np.random.seed(seed)


@njit(cache=True)
def _lookup(table, u, v):
    n = table.shape[0] - 1
    fx = min(max(u, 0.0), 1.0) * n
    fy = min(max(v, 0.0), 1.0) * n
    i = min(int(fx), n - 1)
    j = min(int(fy), n - 1)
    a = fx - i
    b = fy - j
    return ((table[i, j] * (1 - a) + table[i + 1, j] * a) * (1 - b)
            + (table[i, j + 1] * (1 - a) + table[i + 1, j + 1] * a) * b)


@njit(cache=True)
def alloc_id(state, in_use, death_t, t, trail, max_id):
    """Hand out a walker id, or 0 if none is free.

    ``state[0]`` is the last id given. Stills (``trail == 0``) only count upwards, so ids are
    never reused. With a trail (video) the counter wraps and an id is reused once its previous
    owner has been dead for longer than the trail: by then every pixel that owner painted has
    faded from the occupancy map, so nothing can mistake the new walker for the old one. This
    keeps a video running for any length instead of running out of ids.
    """
    cand = state[0]
    for _ in range(256):
        cand += 1
        if cand > max_id:
            if trail <= 0:
                return 0
            cand = 1
        if in_use[cand] == 0 and (trail <= 0 or t - death_t[cand] > trail + 1):
            state[0] = cand
            in_use[cand] = 1
            return cand
    state[0] = cand
    return 0


@njit(cache=True)
def walker_steps(nsteps, n, state, in_use, death_t, X, Y, A, SM, CI, SH, ID, PA, parent_of, vis,
                 vis_t, trail, ink, ink_t, t0, table, size, k, acc, circle_chance, distortion,
                 distort_level, warp, speed, spawn, direction, angles):
    """Advance the walkers ``nsteps`` steps, painting each step into ``ink`` (shade + 1).

    A walker dies when it leaves the canvas or steps on a pixel owned by a walker that is
    not itself, its parent or one of its children. A child is recognised by
    ``parent_of[occupant] == own id``, which replaces the C++ per-walker child set.
    Dead walkers are removed by swapping in the last one. With ``trail > 0`` a line only blocks
    others for that many steps after it was drawn (used for video, where lines fade) and ids
    are recycled (see ``alloc_id``). Returns the new walker count.
    """
    cap = X.shape[0]
    max_id = parent_of.shape[0] - 1
    width = ink.shape[1]
    height = ink.shape[0]
    for step in range(nsteps):
        i = n - 1
        while i >= 0:
            if CI[i] == 0 and np.random.random() <= 0.0005:
                CI[i] = -1 if np.random.random() >= 0.5 else 1
            if np.random.random() <= 0.002:
                CI[i] = -CI[i]
            if CI[i] != 0:
                A[i] += CI[i] * acc
            noise = _lookup(table, X[i] / size, Y[i] / size) * distortion
            distort = 1 + noise * (np.random.random() * 1.3 - 1)
            aa = (A[i] * math.pi / 180 + distort * warp) * (1 - distort * distort * distort_level)
            stride = speed * SM[i] * direction
            X[i] += math.cos(aa) * stride
            Y[i] += math.sin(aa) * stride
            nid = 0
            if np.random.random() <= spawn and n < cap:
                nid = alloc_id(state, in_use, death_t, t0 + step, trail, max_id)
            if nid > 0:
                sign = 1.0 if np.random.random() < 0.5 else -1.0
                ang = angles[int(np.random.random() * angles.shape[0])]
                j = n
                n += 1
                X[j] = X[i]
                Y[j] = Y[i]
                A[j] = A[i] + sign * ang
                ID[j] = nid
                PA[j] = ID[i]
                parent_of[nid] = ID[i]
                CI[j] = 0
                if np.random.random() <= circle_chance:
                    CI[j] = -1 if np.random.random() >= 0.5 else 1
                SM[j] = 0.2 + 1.8 * np.random.random()
                if np.random.random() <= 0.025:
                    SM[j] = 8.0
                SH[j] = int(np.random.random() * 80)
            ix = int(X[i])
            iy = int(Y[i])
            dead = False
            if X[i] < 0 or Y[i] < 0 or ix >= size or iy >= size:
                dead = True
            else:
                occ = vis[ix, iy]
                live = occ != 0
                if live and trail > 0 and (t0 + step) - vis_t[ix, iy] > trail:
                    live = False                    # that line has faded away; it no longer blocks
                if live and occ != ID[i] and occ != PA[i] and parent_of[occ] != ID[i]:
                    dead = True
                else:
                    vis[ix, iy] = ID[i]
                    vis_t[ix, iy] = t0 + step
            if dead:
                in_use[ID[i]] = 0
                death_t[ID[i]] = t0 + step
                n -= 1
                X[i], Y[i], A[i], SM[i] = X[n], Y[n], A[n], SM[n]
                CI[i], SH[i], ID[i], PA[i] = CI[n], SH[n], ID[n], PA[n]
            i -= 1
        for i in range(n):
            x = X[i]
            y = Y[i]
            if (x > 100 + np.random.normal(0, 2) and x < size - 100 + np.random.normal(0, 2)
                    and y > 100 + np.random.normal(0, 2) and y < size - 100 + np.random.normal(0, 2)):
                px = int((x + np.random.normal(0, 1) * 0.05) * k + 0.5)
                py = int((y + np.random.normal(0, 1) * 0.05) * k + 0.5)
                if px >= 0 and px < width and py >= 0 and py < height:
                    ink[py, px] = SH[i] + 1
                    ink_t[py, px] = t0 + step
    return n
