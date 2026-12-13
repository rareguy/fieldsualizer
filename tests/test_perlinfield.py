import numpy as np
import pytest

import perlinfield
from perlinfield.canvas import Canvas
from perlinfield.flame import FlameContext, FieldTree
from perlinfield.noise import PerlinFractal
from perlinfield.rng import Rng
from perlinfield.video import write_video

SMALL = dict(size=96, quality=0.05)


def test_noise_is_deterministic_and_bounded():
    a, b = PerlinFractal(1), PerlinFractal(1)
    x = np.linspace(-500, 500, 400)
    va = a.noise3(x, x * 0.7, 3.0)
    assert np.array_equal(va, b.noise3(x, x * 0.7, 3.0))
    assert np.abs(va).max() <= 1.0
    assert np.abs(a.noise2(x, x)).max() <= 1.0
    assert isinstance(a.noise3(1.0), float)


def test_alpha_blend_matches_sequential_composition():
    c = Canvas(4, 4, (100, 100, 100))
    xs, ys = np.array([1, 1, 1]), np.array([2, 2, 2])
    cols = np.array([[255, 0, 0, 128], [0, 255, 0, 64], [0, 0, 255, 200]], dtype=float)
    c.draw(xs, ys, cols, mode="alpha", point=True)
    expect = np.array([100.0] * 3)
    for r, g, b, a in cols:
        expect = np.array([r, g, b]) * a / 255 + expect * (1 - a / 255)
    assert np.allclose(c.buf[2, 1], expect, atol=1e-3)


def test_additive_blend_accumulates_and_clamps():
    c = Canvas(3, 3)
    c.draw(np.zeros(10), np.zeros(10), [255, 255, 255, 128], mode="add", point=True)
    assert c.buf[0, 0, 0] == 255
    c.draw([5], [5], [255, 255, 255, 255], mode="add", point=True)   # off canvas, ignored


@pytest.mark.parametrize("style", ["flame", "field"])
def test_every_registered_function_runs(style):
    ctx = FlameContext(Rng(5), style, noise=PerlinFractal(5))
    x = np.linspace(-2, 2, 50)
    for fn in ctx.variations.values():
        out = fn(ctx, x, x[::-1], 1.0)
        assert out[0].shape == out[1].shape == x.shape
    for fn in ctx.extrapolations.values():
        assert fn(ctx, x, 1.0)[0].shape == x.shape
    for fn in ctx.truncations.values():
        assert fn(ctx, x, x).shape == x.shape


def test_field_tree_evaluates():
    for seed in range(30):
        ctx = FlameContext(Rng(seed), "field", noise=PerlinFractal(seed))
        tree = FieldTree(ctx).create(5, 3, 2)
        vx, vy = tree.resolve(np.linspace(-3, 3, 20), np.linspace(3, -3, 20))
        assert vx.shape == vy.shape == (20,)
        assert tree.describe()


@pytest.mark.parametrize("name", sorted(perlinfield.SKETCHES))
def test_sketch_renders_and_is_seed_deterministic(name):
    a = perlinfield.create(name, seed=11, **SMALL).render()
    b = perlinfield.create(name, seed=11, **SMALL).render()
    c = perlinfield.create(name, seed=12, **SMALL).render()
    assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3
    assert a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.std() > 0


@pytest.mark.parametrize("name", sorted(perlinfield.SKETCHES))
def test_animation_yields_requested_frames(name, tmp_path):
    sk = perlinfield.create(name, seed=4, **SMALL)
    frames = list(sk.animate(3))
    assert len(frames) == 3
    path = tmp_path / "out.mp4"
    n = write_video(iter(frames), path, fps=10)
    assert n == 3 and path.stat().st_size > 0


def _blurred(a):
    from PIL import ImageFilter, Image
    return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(3)), dtype=float)


def _dist(a, b):
    return float(np.abs(_blurred(a) - _blurred(b)).mean())


@pytest.mark.parametrize("name", ["fujii", "galaxies", "fujii3d", "hexgrid", "watercolor", "field",
                                  "flow", "perlin"])
def test_video_frames_are_full_renders_that_morph_gradually(name):
    sk = perlinfield.create(name, seed=3, size=128, quality=0.2)
    f0, f1, far = sk.render_frame(0.0), sk.render_frame(0.01), sk.render_frame(0.6)
    assert f0.std() > 0 and far.std() > 0                       # each frame is a whole picture
    assert _dist(f0, f1) < _dist(f0, far)                       # neighbours are closer than distant frames
    assert np.array_equal(f0, sk.render_frame(0.0))             # rendering a frame is deterministic


def test_smaller_pace_means_smaller_steps():
    def param_step(pace):
        sk = perlinfield.create("fujii", seed=5, size=64, quality=0.1, pace=pace)
        return float(np.abs(sk.params_at(2 * pace)["a"] - sk.params_at(pace)["a"]).sum())
    assert param_step(0.002) < param_step(0.05) / 10

    def image_step(pace):
        sk = perlinfield.create("hexgrid", seed=5, size=128, quality=0.2, pace=pace)
        a, b = list(sk.animate(3))[1:]
        return _dist(a, b)
    assert image_step(0.002) < image_step(0.05)


def test_video_is_not_a_timelapse():
    sk = perlinfield.create("hexgrid", seed=4, size=128, quality=0.2)
    frames = list(sk.animate(4))
    # a time-lapse would start nearly empty; every frame here already has the whole drawing
    ink = [float((255 - f.astype(int).mean(axis=2)).mean()) for f in frames]
    assert min(ink) > 0.5 * max(ink)


@pytest.mark.parametrize("name", ["fujii", "cell", "hexgrid", "watercolor", "walker"])
def test_timelapse_mode_still_available_and_cross_fades(name):
    sk = perlinfield.create(name, seed=9, **SMALL)
    frames = list(sk.animate_timelapse(24, steps=4))
    assert len(frames) == 24
    assert sum(not np.array_equal(a, b) for a, b in zip(frames, frames[1:])) >= 12


def test_defaults():
    from perlinfield.sketches.base import DEFAULT_PACE
    assert DEFAULT_PACE == 0.01
    assert perlinfield.SKETCHES["hexgrid"](seed=1, size=64).pace == 0.005
    assert perlinfield.SKETCHES["fujii"](seed=1, size=64).pace == 0.01
    assert perlinfield.SKETCHES["fujii"](seed=1, size=64, pace=0.002).pace == 0.002
    assert perlinfield.SKETCHES["fujii-animated"](seed=1, size=64).speed == 0.1
    assert perlinfield.SKETCHES["fractal"](seed=1, size=64, search=2).t_step == 0.1
    assert perlinfield.SKETCHES["fractal"](seed=1, size=64, search=2).keyframe_every == 1


def _speed(sk, t, key, eps=1e-3):
    a, b = sk.params_at(t - eps), sk.params_at(t + eps)
    return np.abs(np.asarray(b[key]) - np.asarray(a[key])).sum() / (2 * eps)


def test_motion_does_not_stop_at_the_parameter_sets():
    sk = perlinfield.create("galaxies", seed=3, size=64, quality=0.1)
    at_set = np.mean([_speed(sk, k, "a") for k in (1, 2, 3, 4)])
    mid = np.mean([_speed(sk, k + 0.5, "a") for k in (1, 2, 3, 4)])
    assert at_set > 0.5 * mid                   # a smoothstep blend would give ~0 here


def test_parameters_stay_near_the_range_of_their_neighbouring_sets():
    from perlinfield.interp import OVERSHOOT
    sk = perlinfield.create("fujii", seed=3, size=64, quality=0.1)
    for k in range(1, 5):
        around = np.array([sk._param_set(k + d)["a"] for d in (-1, 0, 1, 2)])
        lo, hi = around.min(axis=0), around.max(axis=0)
        margin = OVERSHOOT * (hi - lo)
        for f in np.linspace(0, 1, 11):
            v = sk.params_at(k + f)["a"]
            assert np.all(v >= lo - margin - 1e-9) and np.all(v <= hi + margin + 1e-9)


@pytest.mark.parametrize("name", ["fujii", "galaxies", "fujii3d", "hexgrid", "watercolor", "field",
                                  "flow", "perlin"])
def test_loop_closes_the_motion(name):
    sk = perlinfield.create(name, seed=6, size=96, quality=0.2)
    epochs = sk.make_loop(40)
    assert epochs >= 2 and sk.frame_time(40) == pytest.approx(epochs)
    a, b = sk.params_at(0.0), sk.params_at(float(epochs))
    for key in a:
        assert np.allclose(a[key], b[key])
    first, wrapped = sk.render_frame(0.0), sk.render_frame(sk.frame_time(40))
    assert np.array_equal(first, wrapped)               # frame 40 is frame 0 again


def test_loop_is_refused_where_it_cannot_work():
    sk = perlinfield.create("cell", seed=1, size=64)
    with pytest.raises(ValueError):
        sk.make_loop(10)
    from perlinfield.cli import main
    with pytest.raises(SystemExit):
        main(["video", "walker", "--seed", "1", "--size", "64", "--frames", "3", "--loop"])


def test_motion_is_steady_not_pulsing():
    """Parameters run on different clocks, so the overall speed does not beat once per epoch."""
    sk = perlinfield.create("galaxies", seed=3, size=64, quality=0.1)
    speeds = [_speed(sk, t, "a") for t in np.linspace(1, 7, 121)]
    assert max(speeds) / min(speeds) < 2.0          # one shared clock gave about 3x and more


def test_hexgrid_palette_is_set_by_the_seed_and_never_changes():
    sk = perlinfield.create("hexgrid", seed=21, size=96, quality=0.2)
    assert "colors" not in sk.params_at(0.7)               # not part of the animated parameters
    palette = {tuple(int(v) for v in c) for c in sk.palette}
    assert len(palette) == 3
    for t in (0.0, 0.3, 1.7, 4.2):
        used = set()
        for prim in sk._generate(t, sk.params_at(t)):
            color = prim[3] if prim[0] != "bez" else prim[2]
            used.add(tuple(int(v) for v in color))
        assert used and used <= palette                     # only the seed's three colours, ever
    other = perlinfield.create("hexgrid", seed=22, size=96, quality=0.2)
    assert not np.array_equal(sk.palette, other.palette)    # a different seed, a different tone


MORPHING = ["fujii", "galaxies", "fujii3d", "hexgrid", "watercolor", "field", "flow", "perlin"]


@pytest.mark.parametrize("name", MORPHING)
def test_colour_is_not_an_animated_parameter(name):
    sk = perlinfield.create(name, seed=11, size=64, quality=0.1)
    for t in (0.0, 1.3, 4.1):
        assert not [k for k in sk.params_at(t) if any(w in k for w in ("hue", "pal", "color"))]


def test_colours_are_identical_at_every_time():
    def colours(sk, t):
        sk.begin_frame(sk.params_at(t))
        return {"fujii": lambda: np.array(sk.colors),
                "fujii3d": lambda: np.array(sk.hues),
                "perlin": lambda: np.array(sk.pal),
                "watercolor": lambda: np.array(sk.colors)}[sk.name]()
    for name in ("fujii", "fujii3d", "perlin", "watercolor"):
        sk = perlinfield.create(name, seed=13, size=64, quality=0.1)
        first = colours(sk, 0.0)
        for t in (0.7, 2.2, 5.9):
            assert np.array_equal(first, colours(sk, t)), name


def test_fujii_animated_keeps_its_tone_unless_asked_to_rotate():
    still = perlinfield.create("fujii-animated", seed=3, size=96)
    h0 = still.hue
    list(still.animate(5))
    assert still.hue == h0
    turning = perlinfield.create("fujii-animated", seed=3, size=96, rotate_hue=True)
    h1 = turning.hue
    list(turning.animate(5))
    assert turning.hue != h1
