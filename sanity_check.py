#!/usr/bin/env python3
"""Pre-render sanity check for perlinfield. Run it before a long render:

    python sanity_check.py                      # environment + a tiny render of every sketch
    python sanity_check.py --audio song.mp3     # also check that the audio file can be decoded
    python sanity_check.py --estimate hexgrid --size 2000 --frames 900 --fps 30
                                                # time one frame and predict the total render time
    python sanity_check.py --output-dir ./out   # also check that ./out is writable, with free space
    python sanity_check.py --pytest             # also run the unit tests

It writes only to a temporary folder (and probes --output-dir with a file it removes again).
Exit code 0 means every check passed; warnings do not fail the run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV_PYTHON = HERE / ".venv" / "bin" / "python"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
results = []


def report(status, name, detail=""):
    results.append(status)
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""))


def check_python():
    v = sys.version_info
    if v >= (3, 9):
        report(PASS, "python", f"{v.major}.{v.minor}.{v.micro}")
    else:
        report(FAIL, "python", f"{v.major}.{v.minor} found, 3.9 or newer needed")


def check_packages():
    ok = True
    for module, pip_name, required in (("numpy", "numpy", True), ("PIL", "Pillow", True),
                                       ("imageio", "imageio", True),
                                       ("imageio_ffmpeg", "imageio-ffmpeg", True),
                                       ("numba", "numba", False)):
        try:
            mod = __import__(module)
            report(PASS, f"package {pip_name}", getattr(mod, "__version__", "installed"))
        except ImportError:
            if required:
                ok = False
                report(FAIL, f"package {pip_name}", f"missing. Run: pip install -r requirements.txt")
            else:
                report(WARN, f"package {pip_name}",
                       "missing. Renders still work, but walker, fractal and the attractors are much slower")
    return ok


def check_package_import():
    try:
        import perlinfield
        from perlinfield import SKETCHES
        report(PASS, "perlinfield package", f"version {perlinfield.__version__}, {len(SKETCHES)} sketches")
        return True
    except Exception as err:  # noqa: BLE001
        report(FAIL, "perlinfield package", f"cannot be imported: {err}")
        return False


def check_numba():
    from perlinfield.kernels import HAS_NUMBA
    if HAS_NUMBA:
        report(PASS, "numba acceleration", "on")
    else:
        report(WARN, "numba acceleration", "off (pip install numba)")


def check_ffmpeg():
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            report(PASS, "ffmpeg", out.stdout.splitlines()[0])
        else:
            report(FAIL, "ffmpeg", f"{exe} did not run: {out.stderr.strip()[:200]}")
    except Exception as err:  # noqa: BLE001
        report(FAIL, "ffmpeg", f"not available: {err}")


def check_output_dir(path):
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".perlinfield_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError as err:
        report(FAIL, f"output dir {path}", f"not writable: {err}")
        return
    free_gb = shutil.disk_usage(path).free / 1e9
    status = PASS if free_gb >= 5 else WARN
    report(status, f"output dir {path}", f"writable, {free_gb:.1f} GB free" +
           ("" if status == PASS else " (long videos can take several GB)"))


def smoke_render(tmp):
    """Render every sketch tiny and check the picture is not blank."""
    import numpy as np
    import perlinfield
    for name in perlinfield.SKETCHES:
        started = time.time()
        try:
            sk = perlinfield.create(name, seed=1, size=96, quality=0.05)
            img = sk.render()
            if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                report(FAIL, f"render {name}", f"unexpected image {img.shape} {img.dtype}")
            elif int(img.max()) == int(img.min()):
                report(FAIL, f"render {name}", "image is a single flat colour")
            else:
                report(PASS, f"render {name}", f"{img.shape[1]}x{img.shape[0]}, {time.time() - started:.1f}s")
        except Exception as err:  # noqa: BLE001
            report(FAIL, f"render {name}", f"{type(err).__name__}: {err}")


def smoke_video(tmp):
    """Write a 3-frame GIF and MP4, and check determinism (same seed, same picture)."""
    import numpy as np
    import perlinfield
    try:
        a = perlinfield.create("galaxies", seed=5, size=96, quality=0.05).render()
        b = perlinfield.create("galaxies", seed=5, size=96, quality=0.05).render()
        report(PASS if np.array_equal(a, b) else FAIL, "same seed gives same image")
    except Exception as err:  # noqa: BLE001
        report(FAIL, "same seed gives same image", f"{type(err).__name__}: {err}")
    for ext in ("gif", "mp4"):
        out = Path(tmp) / f"smoke.{ext}"
        try:
            sk = perlinfield.create("galaxies", seed=5, size=96, quality=0.05)
            n = perlinfield.write_video(sk.animate(3), out, fps=10)
            if n == 3 and out.exists() and out.stat().st_size > 0:
                report(PASS, f"write .{ext}", f"{n} frames, {out.stat().st_size} bytes")
            else:
                report(FAIL, f"write .{ext}", f"wrote {n} frames, file missing or empty")
        except Exception as err:  # noqa: BLE001
            report(FAIL, f"write .{ext}", f"{type(err).__name__}: {err}")


def check_audio(path):
    from perlinfield import audio
    try:
        started = time.time()
        frames = max(1, min(150, int(audio.audio_length(path) * 30)))   # stay inside the file
        reactive = audio.analyse(path, 30, frames)
        report(PASS, f"audio {path}", f"decoded in {time.time() - started:.1f}s; {reactive.summary()}")
        if reactive.envelope.mean() < 0.02:
            report(WARN, "audio bass", "almost no 20-80 Hz energy; the video will barely move. "
                                       "Try --audio-floor higher or --bass-low/--bass-high")
    except Exception as err:  # noqa: BLE001
        report(FAIL, f"audio {path}", f"{type(err).__name__}: {err}")


def _human(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def estimate(name, size, frames, fps):
    import perlinfield
    try:
        sk = perlinfield.create(name, seed=1, size=size)
        started = time.time()
        next(iter(sk.animate(1)))
        per_frame = time.time() - started
        total = per_frame * frames
        mb = frames * (size * size * 3) / 1e6
        report(PASS, f"estimate {name} {size}px",
               f"first frame {per_frame:.1f}s (includes numba warm-up on a cold cache), "
               f"{frames} frames ~ {_human(total)}, {frames / fps:.1f}s of video at {fps} fps, "
               f"raw frame data {mb / 1000:.1f} GB streamed through ffmpeg")
    except Exception as err:  # noqa: BLE001
        report(FAIL, f"estimate {name}", f"{type(err).__name__}: {err}")


def run_pytest():
    print("\nrunning pytest ...")
    code = subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=HERE)
    report(PASS if code == 0 else FAIL, "pytest", "all tests passed" if code == 0 else f"exit code {code}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Sanity check to run before rendering with perlinfield.")
    p.add_argument("--audio", type=Path, help="audio file to test-decode")
    p.add_argument("--output-dir", type=Path, help="folder you plan to render into")
    p.add_argument("--estimate", metavar="SKETCH", help="time one frame of this sketch and predict the render time")
    p.add_argument("--size", type=int, default=1024, help="canvas width for --estimate (default 1024)")
    p.add_argument("--frames", type=int, default=120, help="frame count for --estimate (default 120)")
    p.add_argument("--fps", type=int, default=30, help="fps for --estimate (default 30)")
    p.add_argument("--pytest", action="store_true", help="also run the unit tests")
    args = p.parse_args(argv)

    # Same convenience as ./perlinfield.py: fall back to the local .venv if dependencies are missing.
    try:
        import numpy, PIL, imageio  # noqa: F401,E401
    except ImportError:
        in_venv = os.path.realpath(sys.prefix) == os.path.realpath(HERE / ".venv")
        if VENV_PYTHON.exists() and not in_venv:
            os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:])

    print("perlinfield sanity check\n")
    check_python()
    if check_packages() and check_package_import():
        check_numba()
        check_ffmpeg()
        if args.output_dir:
            check_output_dir(args.output_dir)
        if args.audio:
            check_audio(args.audio)
        with tempfile.TemporaryDirectory() as tmp:
            smoke_render(tmp)
            smoke_video(tmp)
        if args.estimate:
            estimate(args.estimate, args.size, args.frames, args.fps)
        if args.pytest:
            run_pytest()
    failed = results.count(FAIL)
    print(f"\n{results.count(PASS)} passed, {results.count(WARN)} warnings, {failed} failed")
    print("Ready to render." if not failed else "Fix the failures above before rendering.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
