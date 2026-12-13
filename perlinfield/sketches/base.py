"""Common sketch interface.

A sketch is built from a seed. ``setup()`` makes the random decisions that define its
structure and draws a first parameter set (epoch 0). The still image is that parameter set
rendered with ``advance()`` steps.

Video works on whole pictures: ``animate(frames)`` renders every frame as a complete image
from the algorithm. Time ``t`` is measured in epochs. Epoch ``k`` has its own random
parameter set (drawn from the seed). The parameters flow through those sets along smooth
curves with continuous velocity (see ``interp``). Every parameter has its own clock rate, so
they reach their sets at different moments and the animation is one steady flow, not a series
of transitions from picture to picture. Frame ``i`` is rendered at
``t = i * pace``, so frame 0 is the still image. ``make_loop`` closes the path so the video
repeats seamlessly.
Sketches that are simulations rather than pictures override ``animate`` and show the process
in motion instead.

The old behaviour, a time-lapse of one picture being drawn, is ``animate_timelapse``.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from PIL import Image

from ..canvas import Canvas
from ..interp import cubic, unwrap_degrees
from ..noise import PerlinFractal
from ..rng import Rng, random_seed

RATE_SPREAD = (0.6, 1.4)  # each parameter runs on its own clock, at this range of rates
DEFAULT_PACE = 0.01      # epochs per frame: one stretch between two parameter sets takes 100 frames


class Sketch:
    name = "sketch"
    method = "method"
    description = ""
    base_size = 2048                 # width the pixel constants of the C++ code were tuned for
    default_steps = 100
    frame_quality = 0.3              # share of default_steps used for each video frame
    default_pace = DEFAULT_PACE      # epochs per video frame; busier sketches use a smaller value
    supports_loop = False            # can the parameter path be closed into a seamless loop?
    #: constructor options exposed on the command line: name -> help text
    options: dict = {}

    def __init__(self, seed: Optional[int] = None, size: Optional[int] = None,
                 quality: float = 1.0, pace: Optional[float] = None):
        self.seed = random_seed() if seed is None else int(seed) % (2 ** 32)
        self.rng = Rng(self.seed)
        self.noise = PerlinFractal(self.seed)          # the project's global noise engine
        self.quality = float(quality)
        self.pace = float(self.default_pace if pace is None else pace)
        width = int(size) if size else self.base_size
        self.width = width - width % 2
        self.k = self.width / self.base_size           # pixel scale relative to the C++ build
        self.height = self.width
        self.canvas: Canvas
        self.done = 0
        self._param_cache = {}
        self._rate_cache = {}
        self.loop_epochs = 0             # >0: the parameter path closes after this many epochs
        self.speed_curve = None          # optional per-frame speed multipliers (audio reactive)
        self._phase = None
        self.setup()
        self.plan = self.total_steps     # steps the current render will run

    # -- to override ----------------------------------------------------
    def setup(self) -> None:
        raise NotImplementedError

    def advance(self) -> None:
        """Do one unit of work and draw it."""
        raise NotImplementedError

    def image(self) -> np.ndarray:
        """Current picture as uint8 HxWx3 (apply post-processing here if needed)."""
        return self.canvas.to_uint8()

    # -- parameter epochs -------------------------------------------------
    def _draw_params(self, rng: Rng) -> dict:
        """Draw one parameter set: a dict of floats / numpy arrays that can be blended.

        Keys ending in ``_hue`` are angles in degrees and blend along the short way round.
        """
        raise NotImplementedError

    def begin_frame(self, params: dict) -> None:
        """Apply ``params`` and reset all drawing state, ready for a full render."""
        raise NotImplementedError

    def _param_set(self, k: int) -> dict:
        """Parameter set of epoch ``k`` (k >= 0)."""
        if k not in self._param_cache:
            self._param_cache[k] = self._draw_params(self.rng.child(1000 + k))
        return self._param_cache[k]

    def _rates(self, key: str, shape) -> np.ndarray:
        """Clock rate of every component of parameter ``key`` (stable for the seed)."""
        if key not in self._rate_cache:
            g = np.random.default_rng([self.seed, 77, zlib.crc32(key.encode())])
            self._rate_cache[key] = g.uniform(*RATE_SPREAD, size=shape)
        return self._rate_cache[key]

    def params_at(self, t: float) -> dict:
        """Parameters at time ``t``.

        Component ``i`` of every parameter moves along a Catmull-Rom cubic through the epoch
        sets on its own clock ``tau_i = rate_i * t`` (continuous velocity, no stop at a set,
        clamped near the range of the sets). Angles (keys ending in ``_hue``) go the short
        way round. When looping, component ``i`` cycles through ``n_i`` sets and is back at
        its start exactly when the loop ends.
        """
        L = self.loop_epochs
        out = {}
        for key, base in self._param_set(0).items():
            base = np.atleast_1d(np.asarray(base, dtype=float))
            shape = base.shape
            rate = self._rates(key, shape)
            if L:
                cycle = np.maximum(2, np.rint(rate * L)).astype(int)
                rate = cycle / L
            tau = t * rate
            k = np.floor(tau).astype(int)
            f = tau - k

            def gather(d):
                j = k + d
                if L:
                    j = j % cycle
                vals = np.empty(shape)
                for jj in np.unique(j):
                    if jj >= 0:
                        m = j == jj
                        vals[m] = np.atleast_1d(np.asarray(self._param_set(int(jj))[key], dtype=float))[m]
                return vals, j < 0

            pm, before_start = gather(-1)
            p0, _ = gather(0)
            p1, _ = gather(1)
            p2, _ = gather(2)
            if key.endswith("_hue"):
                p1 = unwrap_degrees(p0, p1)
                p2 = unwrap_degrees(p1, p2)
                pm = unwrap_degrees(p0, pm)
            pm = np.where(before_start, 2 * p0 - p1, pm)    # at the very start: one-sided slope
            val = cubic(pm, p0, p1, p2, f)
            if key.endswith("_hue"):
                val = val % 360
            out[key] = val.reshape(np.shape(self._param_set(0)[key]))
        return out

    # -- seamless loops -----------------------------------------------------
    def make_loop(self, frames: int) -> int:
        """Close the parameter path so ``frames`` frames repeat seamlessly.

        The last frame is followed by frame 0 and the motion carries straight on. The pace is
        adjusted slightly so that the video spans a whole number of epochs; returns that number.
        """
        if not self.supports_loop:
            raise ValueError(f"{self.name} cannot loop")
        total = self.phase(frames)
        epochs = max(2, int(round(self.pace * total)))
        self.pace = epochs / total
        self.loop_epochs = epochs
        self._param_cache = {0: self.params0}
        return epochs

    def slide(self, t: float) -> float:
        """Distance travelled by a drift that is linear in time normally and back-and-forth
        (still starting at speed 1) when looping, so it returns to its start."""
        if not self.loop_epochs:
            return t
        L = self.loop_epochs
        return L / (2 * np.pi) * np.sin(2 * np.pi * t / L)

    # -- animation speed ---------------------------------------------------
    def set_speed_curve(self, curve) -> None:
        """Per-frame speed multipliers (1.0 = the normal pace). ``curve[i]`` is how fast the
        animation moves on the way *into* frame ``i``, so frame 0 is always at time 0."""
        self.speed_curve = np.asarray(curve, dtype=float)
        steps = self.speed_curve.copy()
        steps[:1] = 0.0
        self._phase = np.cumsum(steps)

    def multiplier(self, i: int) -> float:
        if self.speed_curve is None:
            return 1.0
        return float(self.speed_curve[min(max(i, 0), len(self.speed_curve) - 1)])

    def phase(self, i: int) -> float:
        """Animation progress at frame ``i``, in 'normal frames' (``i`` without a speed curve)."""
        if self._phase is None:
            return float(i)
        if i < len(self._phase):
            return float(self._phase[max(i, 0)])
        return float(self._phase[-1] + (i - len(self._phase) + 1) * self.speed_curve[-1])

    def frame_time(self, i: int) -> float:
        """Time of frame ``i`` in epochs."""
        return self.pace * self.phase(i)

    # -- driver ---------------------------------------------------------
    @property
    def total_steps(self) -> int:
        return max(1, int(round(self.default_steps * self.quality)))

    @property
    def frame_steps(self) -> int:
        return max(1, int(round(self.default_steps * self.frame_quality * self.quality)))

    def _make_canvas(self, fill=(0, 0, 0)):
        self.height -= self.height % 2
        self.canvas = Canvas(self.width, self.height, fill)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.advance()
            self.done += 1

    def render(self, steps: Optional[int] = None) -> np.ndarray:
        steps = self.total_steps if steps is None else int(steps)
        self.plan = steps
        self.run(max(0, steps - self.done))
        return self.image()

    def render_frame(self, t: float, steps: Optional[int] = None) -> np.ndarray:
        """One complete picture at time ``t`` (in epochs)."""
        self.begin_frame(self.params_at(t))
        self.done = 0
        self.plan = self.frame_steps if steps is None else int(steps)
        self.run(self.plan)
        return self.image()

    def animate(self, frames: int, steps: Optional[int] = None) -> Iterator[np.ndarray]:
        """``frames`` complete pictures, each a full render at a slightly later time."""
        for i in range(frames):
            yield self.render_frame(self.frame_time(i), steps)

    def animate_timelapse(self, frames: int, steps: Optional[int] = None) -> Iterator[np.ndarray]:
        """Snapshots of one picture being drawn (the build-up), cross-faded if needed."""
        total = self.total_steps if steps is None else int(steps)
        self.plan = total
        if frames <= total:
            for f in range(1, frames + 1):
                target = max(1, int(round(f * total / frames)))
                self.run(max(0, target - self.done))
                yield self.image()
            return
        prev = self.image().astype(np.float32)
        f = 1
        for j in range(1, total + 1):
            self.run(1)
            cur = self.image().astype(np.float32)
            while f <= frames and -(-f * total // frames) == j:
                t = f * total / frames - (j - 1)
                yield np.clip(np.rint(prev + (cur - prev) * t), 0, 255).astype(np.uint8)
                f += 1
            prev = cur

    # -- output ---------------------------------------------------------
    def save(self, path, steps: Optional[int] = None) -> str:
        img = self.render(steps)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(path)
        return f"{path}#method={self.method}#seed={self.seed}"

    def px(self, v):
        """Scale a length from the C++ pixel space to this canvas."""
        return v * self.k

    @property
    def density(self) -> float:
        """Point-count multiplier that keeps brightness equal when the canvas is scaled."""
        return self.k * self.k
