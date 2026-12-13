"""Command line interface: ``perlinfield list | render | video``."""
from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

from . import SKETCHES, audio, create, write_video
from .kernels import HAS_NUMBA
from .rng import random_seed
from .sketches.base import DEFAULT_PACE


def _parse_options(items):
    options = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        try:
            options[key.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            options[key.strip()] = value
    return options


def _common(p):
    p.add_argument("sketch", choices=sorted(SKETCHES))
    p.add_argument("--seed", type=int, help="random seed (default: time based, printed on exit)")
    p.add_argument("--size", type=int, help="canvas width in pixels (default: the original size)")
    p.add_argument("--quality", type=float, default=1.0,
                   help="multiplier for the amount of drawing work (default 1.0)")
    p.add_argument("--set", dest="options", action="append", metavar="KEY=VALUE",
                   help="sketch specific option, see `perlinfield list` (repeatable)")
    p.add_argument("-o", "--output", type=Path, help="output file")


def _frame_count(args) -> int:
    """--duration, else --frames, else the length of the audio, else 120."""
    if args.duration:
        return max(1, int(round(args.duration * args.fps)))
    if args.frames:
        return args.frames
    if args.audio:
        return max(1, int(round(audio.audio_length(args.audio) * args.fps)))
    return 120


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="perlinfield", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the available sketches and their options")

    p = sub.add_parser("render", help="render a still image")
    _common(p)
    p.add_argument("--steps", type=int, help="number of simulation steps (default: per sketch)")

    p = sub.add_parser("video", help="render an animation: every frame is a full render")
    _common(p)
    p.add_argument("--frames", type=int,
                   help="number of frames (default 120, or the length of --audio)")
    p.add_argument("--fps", type=int, default=30, help="frames per second (default 30)")
    p.add_argument("--duration", type=float,
                   help="video length in seconds; sets the number of frames from --fps")
    p.add_argument("--pace", type=float,
                   help="how fast the animation flows: how many epochs of the parameter path each frame "
                        f"covers (default {DEFAULT_PACE:g}, i.e. about 100 frames per epoch; some "
                        "sketches default lower). Smaller is slower")
    p.add_argument("--steps", type=int,
                   help="drawing steps per frame (default: 30%% of the sketch's still image)")
    p.add_argument("--loop", action="store_true",
                   help="close the motion into a seamless loop: the last frame flows straight back "
                        "into the first (not for cell, circle, walker, fractal, fujii-animated)")
    p.add_argument("--timelapse", action="store_true",
                   help="instead film one picture being drawn (the build-up)")
    g = p.add_argument_group("audio reactivity",
                             "speed up the animation on bass: the 20-80 Hz amplitude of an audio "
                             "file sets how fast the parameters move in every frame")
    g.add_argument("--audio", type=Path, metavar="FILE",
                   help="audio file (mp3, wav, flac, m4a, ogg...). Becomes the soundtrack too")
    g.add_argument("--audio-floor", type=float, default=0.1,
                   help="speed in silence, as a multiple of the normal pace (default 0.1)")
    g.add_argument("--audio-boost", type=float, default=4.0,
                   help="extra speed at the loudest bass: speed = floor + boost * bass (default 4)")
    g.add_argument("--bass-low", type=float, default=audio.BASS_LOW,
                   help="bass band lower edge in Hz (default 20)")
    g.add_argument("--bass-high", type=float, default=audio.BASS_HIGH,
                   help="bass band upper edge in Hz (default 80)")
    g.add_argument("--attack", type=float, default=0.6,
                   help="how fast the envelope rises on a hit, 0..1 per frame (default 0.6)")
    g.add_argument("--release", type=float, default=0.12,
                   help="how fast the envelope falls back, 0..1 per frame (default 0.12)")
    g.add_argument("--mute", action="store_true", help="do not add the audio to the output video")
    return parser


def _list():
    print(f"numba acceleration: {'on' if HAS_NUMBA else 'off (pip install numba)'}\n")
    for name, cls in SKETCHES.items():
        print(f"{name}\n    {cls.description}\n    default size {cls.base_size}px")
        for opt, text in cls.options.items():
            print(f"    --set {opt}=...   {text}")
        print()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        _list()
        return 0

    seed = args.seed if args.seed is not None else random_seed()
    options = _parse_options(args.options)
    if args.command == "video" and args.pace is not None:
        options.setdefault("pace", args.pace)
    try:
        sketch = create(args.sketch, seed=seed, size=args.size, quality=args.quality, **options)
    except TypeError as err:
        if "unexpected keyword argument" not in str(err):
            raise
        raise SystemExit(f"{args.sketch} does not accept that option ({err}). "
                         f"Run `perlinfield list` to see its options.")
    started = time.time()

    if args.command == "render":
        out = args.output or Path(f"{args.sketch}_{sketch.seed}.png")
        print(sketch.save(out, args.steps))
    else:
        out = args.output or Path(f"{args.sketch}_{sketch.seed}.mp4")
        total_frames = _frame_count(args)
        reactive = None
        if args.audio:
            if args.timelapse:
                raise SystemExit("--audio needs the default morphing video, not --timelapse")
            reactive = audio.analyse(args.audio, args.fps, total_frames, args.audio_floor,
                                     args.audio_boost, args.bass_low, args.bass_high,
                                     args.attack, args.release)
            sketch.set_speed_curve(reactive.speed)
            sys.stderr.write(reactive.summary() + "\n")
        if args.loop:
            if args.timelapse or not sketch.supports_loop:
                ok = ", ".join(n for n, c in SKETCHES.items() if c.supports_loop)
                raise SystemExit(f"--loop does not work for {args.sketch}" +
                                 (" with --timelapse" if sketch.supports_loop else "") + f". Supported: {ok}")
            epochs = sketch.make_loop(total_frames)
            sys.stderr.write(f"loop: {total_frames} frames cover {epochs} epochs of the parameter path\n")
        make = sketch.animate_timelapse if args.timelapse else sketch.animate
        frames = make(total_frames, args.steps)

        def progress(n):
            sys.stderr.write(f"\rframe {n}/{total_frames}")
            sys.stderr.flush()

        count = write_video(frames, out, fps=args.fps, on_frame=progress)
        sys.stderr.write("\n")
        if reactive and not args.mute:
            if out.suffix.lower() == ".gif":
                sys.stderr.write("note: GIF has no sound, the audio was only used for the speed\n")
            else:
                audio.add_audio_track(out, args.audio, count / args.fps)
        print(f"{out}#method={sketch.method}#seed={sketch.seed}#frames={count}")
    sys.stderr.write(f"done in {time.time() - started:.1f}s\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
