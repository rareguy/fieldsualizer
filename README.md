# fieldsualizer

Seeded, randomly generated abstract art in Python. Every image is a function of a seed, and every
sketch can also be rendered as a video or GIF. Drawing is done with numpy, so no GPU or window is
needed.

![galaxies](docs/examples/01_basic.gif)

## Contents

1. [Install](#install)
2. [Sanity check before rendering](#sanity-check-before-rendering)
3. [Quick start](#quick-start)
4. [Sketches](#sketches)
5. [How video works](#how-video-works)
6. [Parameter reference](#parameter-reference)
7. [Scenarios, one per parameter](#scenarios)
8. [Python API](#python-api)
9. [Project layout](#project-layout)
10. [Tests](#tests)
11. [License](#license)

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # numpy, Pillow, imageio, imageio-ffmpeg, numba (optional), pytest (optional)
# or, as a package that also gives you the `perlinfield` command:
pip install -e ".[fast]"             # "fast" adds numba
```

* Python 3.9 or newer.
* Video uses the ffmpeg binary bundled with `imageio-ffmpeg`. Nothing else is needed.
* `numba` is optional but strongly recommended. `walker` needs it to run its default step count in
  reasonable time, and `fractal` and the attractor sketches are much faster with it.

`./perlinfield.py` runs without installing (it falls back to a local `.venv` if the current Python lacks
the dependencies). After `pip install -e .` the same commands work as `perlinfield ...` or
`python -m perlinfield ...`.

## Sanity check before rendering

Long renders can run for hours, so check the setup first:

```bash
python sanity_check.py
```

It verifies the Python version, the packages, numba, the ffmpeg binary, then renders every sketch at
96 px, checks that none is blank, checks that the same seed gives the same image, and writes a
3-frame GIF and MP4. It prints `PASS`, `WARN` or `FAIL` per check and exits non-zero on a failure.
It only writes to a temporary folder.

Optional checks for the render you are about to start:

```bash
python sanity_check.py --audio song.mp3                 # can the file be decoded, and does it have bass?
python sanity_check.py --output-dir ./out               # is it writable, and is there disk space?
python sanity_check.py --estimate hexgrid --size 2000 --frames 900 --fps 30
                                                        # time one frame, predict the total time
python sanity_check.py --pytest                         # also run the unit tests
```

`--estimate` times the first frame, which includes numba's one-time compile. Treat the prediction as an
upper bound for the first run.

## Quick start

```bash
./perlinfield.py list                                    # sketches and their options
./perlinfield.py render hexgrid --seed 42 --size 1024    # -> hexgrid_42.png
./perlinfield.py video  hexgrid --seed 42 --frames 120   # -> hexgrid_42.mp4
./perlinfield.py video  galaxies --seed 7 -o galaxies.gif
```

The same seed gives the same image or video. Without `--seed` one is chosen from the clock and
printed on the last line as `path#method=...#seed=...` (videos add `#frames=...`).

## Sketches

| name | still image | what flows in the video | loop |
|---|---|---|---|
| `fujii` | orbit of a sine/cosine power map, accumulated as dust | amplitudes, frequencies, drive speed, hues | yes |
| `fujii-animated` | one frame of an already animated attractor | noise-driven drift (`speed`, `overlay`, `rotate_hue`) | no |
| `galaxies` | ten attractors squashed into discs | the coefficients of all ten attractors | yes |
| `circle` | colonies of attracting particles | *simulation*: the colonies in motion, with fading trails | no |
| `perlin` | flow field driven by a random variation formula | the formula's parameters and the palette | yes |
| `fractal` | multi-fractal flame with bloom and grain | the coefficients, through noise time (`t_step`) | no |
| `cell` | stacked 1D cellular automata, rule chosen by noise | scrolls down through the automaton (chaotic, so it cannot be morphed) | no |
| `fujii3d` | 3D Fujii attractor through a pinhole camera | coefficients, drive speed, hues | yes |
| `hexgrid` | lines, curves and glyphs on a triangle, square or hex grid | the noise field drifts, control points glide, the chances of lines, fills and glyphs shift | yes |
| `walker` | branching lines that stop on contact | *simulation*: lines crawl across the page and fade, for as long as you like | no |
| `watercolor` | layers of deformed translucent polygons | the base shapes and colours of every layer | yes |
| `field` | 3D fractal flames with depth of field | flame coefficients, camera, depth of field | yes |
| `flow` | particles in a 3D noise field | field coefficients, speed, and the noise field drifting | yes |

Default canvas width differs per sketch (1000 to 2048 px). `./perlinfield.py list` prints it.

## How video works

**Every frame is a complete picture produced by the algorithm**, not a snapshot of one picture being
drawn. `--frames 120` renders 120 full images and joins them into one video.

The seed fixes the structure of the artwork (grid type, number of layers, formula, exponents...). The
numbers inside it (coefficients, noise offsets, palette, camera...) come from a series of random
parameter sets called epochs, drawn from the seed. Epoch 0 is the still image. The animation is one
continuous flow through that series:

* Each parameter follows a smooth curve (a Catmull-Rom cubic) through its values, so its velocity is
  continuous and it carries straight through every epoch instead of easing to a stop.
* Every parameter runs on its own clock, between 0.6x and 1.4x the base rate. They pass their epochs at
  different moments, so nothing pulses once per epoch and the overall speed stays steady.
* The flow never needs to end: ask for as many frames as you like.
* **Colours never animate.** The seed sets the colour tone once and every frame uses it. What flows is
  shape, structure and how much of each colour appears. (`fujii-animated` can rotate its hue with
  `--set rotate_hue=True`.)
* Frame 0 is the still image's parameter set, rendered with fewer steps.
* Every frame is a full render, so a video costs about `frames x one still`. To keep that reasonable
  each frame uses 30% of the drawing work of a still. `--steps` changes it, `--quality` scales it,
  `--size` shrinks the canvas. `fractal` and `field` are the slowest.
* **Simulations** (`circle`, `walker`) show the process in motion instead. `cell` scrolls.

The output container follows the extension of `-o`: `.mp4`, `.mov`, `.m4v`, `.mkv` (H.264), `.webm`, or
`.gif`. Frame sizes are cropped to even numbers because H.264 requires it. Without `-o` the file is
`<sketch>_<seed>.png` for `render` and `<sketch>_<seed>.mp4` for `video`.

### Audio reactive video

```bash
./perlinfield.py video hexgrid --seed 42 --audio song.mp3 -o hexgrid.mp4
```

The 20-80 Hz amplitude of the audio is measured for every video frame and sets how far the animation
moves on the way into that frame: bass hits make the picture surge forward, quiet stretches slow it
almost to a stop. The audio also becomes the soundtrack of the video (`--mute` skips that, and GIF has no
sound).

* The video is as long as the audio, unless you give `--frames` or `--duration`.
* `speed = floor + boost * bass`, with `bass` in 0..1. The `--audio-floor` (default 0.1) is the speed in
  silence, and `--audio-floor + --audio-boost` (default 4.1) is the speed at the loudest bass, both as
  multiples of the normal pace (`--pace`).
* `--attack` and `--release` (0..1 per frame, default 0.6 and 0.12) shape the envelope: it jumps up quickly
  on a hit and falls back slowly.
* The envelope is scaled against the loud parts of the track (95th percentile), and a track with almost no
  bass stays calm.
* Any format ffmpeg reads works: mp3, wav, flac, m4a, ogg...
* For `circle` and `walker` it changes how many simulation steps run between frames, for `cell` the scroll
  speed, for `fractal` the noise time, for `fujii-animated` the drift and hue turn.
* `--timelapse` cannot be combined with `--audio`.

## Parameter reference

### `perlinfield list`

Prints numba status, then every sketch with its description, default size and `--set` options.

### `perlinfield render SKETCH [options]`

| parameter | default | meaning |
|---|---|---|
| `SKETCH` | required | one of the sketches above |
| `--seed N` | clock | random seed. Printed on exit |
| `--size N` | per sketch | canvas width in pixels (the canvas is square). Pixel constants scale with it |
| `--quality X` | `1.0` | multiplier for the amount of drawing work |
| `--steps N` | per sketch | number of drawing steps |
| `--set KEY=VALUE` | none | sketch option, repeatable. Values are read as Python literals (`True`, `0.5`, `10`), otherwise as text |
| `-o, --output FILE` | `<sketch>_<seed>.png` | output file |

### `perlinfield video SKETCH [options]`

Takes the same `SKETCH`, `--seed`, `--size`, `--quality`, `--steps`, `--set`, `-o` as `render` (default
output `<sketch>_<seed>.mp4`; here `--steps` is per frame), plus:

| parameter | default | meaning |
|---|---|---|
| `--frames N` | 120, or the audio length | number of frames |
| `--fps N` | `30` | frames per second |
| `--duration S` | none | length in seconds. Overrides `--frames` |
| `--pace X` | `0.01` (`hexgrid` 0.005) | epochs of the parameter path covered per frame. About 100 frames per epoch at the default. Smaller is slower |
| `--loop` | off | close the path so the last frame flows into the first. Only for sketches marked "yes" under `loop` |
| `--timelapse` | off | film one picture being drawn from nothing instead of morphing |
| `--audio FILE` | none | audio file that drives the speed, and becomes the soundtrack |
| `--audio-floor X` | `0.1` | speed in silence, as a multiple of the normal pace |
| `--audio-boost X` | `4.0` | extra speed at the loudest bass |
| `--bass-low HZ` | `20` | lower edge of the bass band |
| `--bass-high HZ` | `80` | upper edge of the bass band |
| `--attack X` | `0.6` | how fast the envelope rises on a hit (0..1 per frame) |
| `--release X` | `0.12` | how fast the envelope falls back (0..1 per frame) |
| `--mute` | off | do not add the audio to the output video |

### Sketch options (`--set KEY=VALUE`)

| sketch | option | default | meaning |
|---|---|---|---|
| `cell`, `field`, `flow`, `fujii3d`, `watercolor` | `label` | `True` | print the seed on the artwork |
| `hexgrid` | `label` | `True` | print the seed under the artwork |
| `hexgrid` | `font` | auto-detect | TrueType font with arrow and box-drawing glyphs. Looks for Arial Unicode, DejaVu Sans or Segoe, and draws no glyphs if none is found |
| `walker` | `label` | `True` | print the seed under the artwork |
| `walker` | `trail` | `2500` | video: simulation steps a line stays visible |
| `walker` | `steps_per_frame` | `60` | video: simulation steps between frames |
| `walker` | `warmup` | `9000` | video: simulation steps run before the first frame |
| `walker` | `min_walkers` | `100` | video: lines are respawned whenever fewer than this many are alive |
| `circle` | `trail` | `120` | video: simulation steps each particle leaves a trail for |
| `circle` | `steps_per_frame` | `2` | video: simulation steps between frames |
| `circle` | `warmup` | `150` | video: simulation steps run before the first frame |
| `fractal` | `points` | `800000` | points sampled per fractal at 2000 px |
| `fractal` | `search` | `100` | coefficient sets tried when picking the best one |
| `fractal` | `t_step` | `0.1` | noise time added per video frame. Larger morphs faster |
| `fractal` | `keyframe_every` | `1` | render only every Nth frame and cross-fade the rest |
| `fractal` | `frame_points` | `points/4` | points per fractal for each video frame |
| `fujii-animated` | `speed` | `0.1` | how fast parameters drift and the hue turns |
| `fujii-animated` | `overlay` | `False` | draw the current coefficients on the frame |
| `fujii-animated` | `prime` | `True` | start from the orbit's final bounding box instead of zooming in |
| `fujii-animated` | `rotate_hue` | `False` | turn the colours around the colour wheel as it plays |
| `fujii`, `galaxies`, `perlin` | none | | only the common parameters apply |

`pace` can also be given with `--set pace=...`, and `perlinfield video --pace` is the same thing.
An unknown option stops the program with a pointer to `perlinfield list`.

## Scenarios

Each scenario is a command you can paste, followed by the GIF it produced. All GIFs here are 256 px at 15 fps
so they stay small. For real work use a larger `--size` and 30 fps. Run the commands from this folder (they use the
bundled `./perlinfield.py`). Output lands in `docs/examples/`.

### 1. Basic video: `sketch`, `--seed`, `--size`, `--frames`, `--fps`, `-o`

```bash
./perlinfield.py video galaxies --seed 7 --size 256 --frames 30 --fps 15 -o docs/examples/01_basic.gif
```
![basic](docs/examples/01_basic.gif)

A still image of the same seed is `render`, with `--steps` setting the drawing work:

```bash
./perlinfield.py render galaxies --seed 7 --size 512 --steps 40 -o docs/examples/still_galaxies.png
```
![still](docs/examples/still_galaxies.png)

### 2. Length in seconds and speed: `--duration`, `--pace`

`--duration 2 --fps 15` gives 30 frames and overrides `--frames`. `--pace 0.03` is six times the default
`hexgrid` pace, so the shapes change quickly.

```bash
./perlinfield.py video hexgrid --seed 11 --size 256 --duration 2 --fps 15 --pace 0.03 -o docs/examples/02_duration_pace.gif
```
![duration and pace](docs/examples/02_duration_pace.gif)

### 3. Seamless loop: `--loop`

The pace is nudged so the 40 frames cover a whole number of epochs, and the last frame flows back into the
first. The command prints how many epochs it used.

```bash
./perlinfield.py video galaxies --seed 3 --size 256 --frames 40 --fps 15 --loop -o docs/examples/03_loop.gif
```
![loop](docs/examples/03_loop.gif)

### 4. Drawing work per frame: `--steps`, `--quality`

`--steps 60` sets the steps of every frame directly. `--quality 0.5` scales the amount of drawing in each step.
More work gives denser, smoother frames and a longer render.

```bash
./perlinfield.py video fujii --seed 5 --size 256 --frames 30 --fps 15 --steps 60 --quality 0.5 -o docs/examples/04_steps_quality.gif
```
![steps and quality](docs/examples/04_steps_quality.gif)

### 5. Time-lapse: `--timelapse`

One picture being drawn from nothing, instead of a morphing sequence.

```bash
./perlinfield.py video fujii --seed 5 --size 256 --frames 30 --fps 15 --timelapse -o docs/examples/05_timelapse.gif
```
![timelapse](docs/examples/05_timelapse.gif)

### 6. Audio reactive: `--audio`, `--audio-floor`, `--audio-boost`, `--bass-low`, `--bass-high`, `--attack`, `--release`, `--mute`

`docs/examples/bass_demo.wav` is a 4 second test tone: a 50 Hz pulse twice per second over a quiet 880 Hz tone. The
video is 4 seconds because `--frames` and `--duration` are not given. The picture surges on each pulse. `--mute`
skips the soundtrack. A GIF has none anyway, so with a `.mp4` output you would use `--mute` to keep the video silent.

```bash
./perlinfield.py video galaxies --seed 7 --size 256 --fps 15 \
    --audio docs/examples/bass_demo.wav --audio-floor 0.05 --audio-boost 6 \
    --bass-low 30 --bass-high 70 --attack 0.8 --release 0.2 --mute \
    -o docs/examples/06_audio_reactive.gif
```
![audio reactive](docs/examples/06_audio_reactive.gif)

With your own song and sound, drop `--mute`:

```bash
./perlinfield.py video hexgrid --seed 42 --audio song.mp3 -o hexgrid.mp4
```

The stderr line `audio 4.0s, bass envelope mean ..., speed x..` summarises what the analysis measured.
Keep `--frames` or `--duration` within the audio length (`--fps` times the seconds), otherwise the analysis
can fail. See [Known issues](#known-issues).

### 7. Drifting attractor: `fujii-animated` with `speed`, `overlay`, `prime`, `rotate_hue`

`speed=0.5` drifts five times faster than the default, `overlay=True` prints the coefficients, `prime=False`
zooms in from zero as the original did, `rotate_hue=True` turns the colours around the wheel.

```bash
./perlinfield.py video fujii-animated --seed 4 --size 256 --frames 40 --fps 15 \
    --set speed=0.5 --set overlay=True --set prime=False --set rotate_hue=True \
    -o docs/examples/07_fujii_animated.gif
```
![fujii-animated](docs/examples/07_fujii_animated.gif)

### 8. Fractal flame: `points`, `search`, `t_step`, `keyframe_every`, `frame_points`

A cheaper search (`search=20`), fast morphing (`t_step=0.3`), and only every 4th frame rendered with the others
cross-faded (`keyframe_every=4`).

```bash
./perlinfield.py video fractal --seed 9 --size 256 --frames 24 --fps 15 \
    --set points=800000 --set search=20 --set t_step=0.3 --set keyframe_every=4 --set frame_points=400000 \
    -o docs/examples/08_fractal.gif
```
![fractal](docs/examples/08_fractal.gif)

### 9. Hexgrid: `label`, `font`

`label=False` hides the seed text. `font=` points at a TrueType font that has arrows and box-drawing glyphs
(this path is the macOS one; on Linux try `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf`).

```bash
./perlinfield.py video hexgrid --seed 2 --size 256 --frames 30 --fps 15 \
    --set label=False --set "font=/System/Library/Fonts/Supplemental/Arial Unicode.ttf" \
    -o docs/examples/09_hexgrid.gif
```
![hexgrid](docs/examples/09_hexgrid.gif)

### 10. Walker simulation: `label`, `trail`, `steps_per_frame`, `warmup`, `min_walkers`

Shorter trails (`trail=600`), 40 simulation steps between frames, a short warm-up and at least 60 live lines.
The defaults (2500, 60, 9000, 100) suit large canvases.

```bash
./perlinfield.py video walker --seed 6 --size 256 --frames 30 --fps 15 \
    --set label=False --set trail=600 --set steps_per_frame=40 --set warmup=1500 --set min_walkers=60 \
    -o docs/examples/10_walker.gif
```
![walker](docs/examples/10_walker.gif)

### 11. Circle simulation: `trail`, `steps_per_frame`, `warmup`

```bash
./perlinfield.py video circle --seed 8 --size 256 --frames 30 --fps 15 \
    --set trail=60 --set steps_per_frame=3 --set warmup=40 \
    -o docs/examples/11_circle.gif
```
![circle](docs/examples/11_circle.gif)

### 12. Hiding the seed label: `label` on `cell`, `field`, `flow`, `fujii3d`, `watercolor`

The same `--set label=False` works on all five.

```bash
./perlinfield.py video cell --seed 12 --size 256 --frames 30 --fps 15 --set label=False -o docs/examples/12_cell_label_off.gif
```
![cell](docs/examples/12_cell_label_off.gif)

### 13. Python API with a speed curve: `pace`, `set_speed_curve`, `animate`, `write_video`

The script is `docs/examples/api_example.py`. The curve starts slow, bursts in the middle and settles again.

```bash
python docs/examples/api_example.py
```
![api](docs/examples/13_api_speed_curve.gif)

### Sketches that need no option

`fujii`, `galaxies` and `perlin` only take the common parameters, which scenarios 1 to 6 cover. For example,
`./perlinfield.py video perlin --seed 5 --size 256 --frames 20 --loop -o perlin.gif`.

## Python API

```python
import perlinfield

sk = perlinfield.create("perlin", seed=123, size=1024, quality=1.0, pace=0.005)   # **options = the --set keys
img = sk.render()                      # uint8 array, height x width x 3
sk.save("perlin.png", steps=None)      # PNG, returns "path#method=...#seed=..."

sk.make_loop(120)                      # optional: seamless loop over 120 frames (raises if not supported)
perlinfield.write_video(sk.animate(120), "perlin.mp4", fps=30, on_frame=print)
```

| call | purpose |
|---|---|
| `perlinfield.create(name, seed, size, quality, **options)` | build a sketch. `pace=` and every `--set` key are keyword arguments |
| `perlinfield.SKETCHES` | dict of name to sketch class. Each has `.description`, `.options`, `.base_size`, `.supports_loop` |
| `sk.render(steps=None)` | one still as a numpy array |
| `sk.save(path, steps=None)` | render and write an image |
| `sk.animate(frames, steps=None)` | iterator of full-render frames |
| `sk.animate_timelapse(frames, steps=None)` | iterator of one picture being drawn |
| `sk.make_loop(frames)` | close the path into a loop, returns the epoch count |
| `sk.set_speed_curve(curve)` | per-frame speed multipliers, 1.0 is the normal pace |
| `perlinfield.write_video(frames, path, fps=30, on_frame=None)` | write mp4/mov/mkv/webm/gif, returns the frame count |
| `perlinfield.audio.analyse(path, fps, frames, ...)` | bass envelope and speed curve from an audio file |
| `perlinfield.audio.audio_length(path)` | length of a file in seconds |
| `perlinfield.audio.add_audio_track(video, audio, seconds)` | mux audio into a finished video |

Audio-driven video from Python:

```python
from perlinfield import audio, create, write_video
sk = create("galaxies", seed=7, size=720)
fps = 30
n = int(audio.audio_length("song.mp3") * fps)
sk.set_speed_curve(audio.analyse("song.mp3", fps, n).speed)
write_video(sk.animate(n), "galaxies.mp4", fps=fps)
audio.add_audio_track("galaxies.mp4", "song.mp3", n / fps)
```

## Project layout

```
perlinfield.py          run without installing
sanity_check.py         pre-render check
requirements.txt        dependencies
pyproject.toml          package metadata, `perlinfield` command
LICENSE                 MIT license of this project
THIRD_PARTY_LICENSES.md notices of the projects this one derives from
perlinfield/
  cli.py                list / render / video commands
  sketches/             one module per sketch, base.py holds the shared parameter-flow logic
  audio.py              bass analysis and soundtrack muxing
  video.py              mp4 / gif writer
  noise.py, ofutil.py   Perlin fractal noise and the smooth noise used by the grid sketches
  flame/, flame3d.py    flame variation library and 3D flame renderer
  kernels.py            numba kernels (with plain numpy fallbacks)
  canvas.py, color.py, interp.py, rng.py
tests/                  pytest suite
docs/examples/          GIFs and files used in this README
```

## Tests

```bash
pip install -r requirements.txt && pytest
```

`python sanity_check.py --pytest` runs the same suite after the environment checks.

## Known issues

* `--audio` with `--frames` or `--duration` longer than the audio can fail with an `IndexError` in
  `audio.bass_amplitude`. Keep the video within the audio length, or leave both options out so the video
  takes the audio's length.
* The output is not bit-identical to other implementations of these algorithms: this program uses numpy's random
  generator, so a seed is reproducible here only.

## License

perlinfield is released under the **MIT License**, see [LICENSE](LICENSE). Copyright (c) 2026 Rifqi Ramadhan.

It is a port of, and contains code derived from, these MIT licensed projects, whose copyright notices must stay
with copies of this software:

| project | copyright | used for |
|---|---|---|
| [perlinfieldbot](../perlinfieldbot) | (c) 2020 Dawid Alimowski | `fujii`, `fujii-animated`, `galaxies`, `circle`, `perlin`, `fractal`, and the flame variation library |
| [art-automata](../art-automata) | (c) 2019 Dawid Alimowski | `cell`, `fujii3d`, `hexgrid`, `walker`, `watercolor`, `field`, `flow` |
| [FastNoise](https://github.com/Auburn/FastNoise) | (c) 2017 Jordan Peck | `perlinfield/noise.py` ports its Perlin fractal noise |

The full texts are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The runtime dependencies (numpy, Pillow,
imageio, imageio-ffmpeg, numba) keep their own licenses, listed there too. The FFmpeg binary that
`imageio-ffmpeg` provides is LGPL or GPL depending on its build, and is run as a separate program.

Audio files you render with are your own responsibility: the song's copyright is not covered by this license.
