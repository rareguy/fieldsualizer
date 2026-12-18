# fieldsualizer

Seeded, randomly generated abstract art in Python. Every image is a function of a seed, and every
sketch can also be rendered as a video or GIF. Drawing is done with numpy, so no GPU or window is
needed.

![galaxies](docs/examples/galaxies.gif)

## Contents

1. [Install](#install)
2. [Sanity check before rendering](#sanity-check-before-rendering)
3. [Quick start](#quick-start)
4. [Sketches](#sketches)
5. [How video works](#how-video-works)
6. [Parameter reference](#parameter-reference)
7. [Examples, one per sketch](#examples)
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
sound). `docs/examples/bass_demo.wav` is a four-second test tone (a 50 Hz pulse twice per second) for trying
this out.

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

## Examples

Each example below shows one sketch, with the GIF it produced and the command that rendered it. All GIFs are
256 px at 15 fps so they stay small, except `fujii-animated`, which uses 512 px so its coefficient overlay is
readable. For real work use a larger `--size` and 30 fps. Run the commands from this folder (they use the
bundled `./perlinfield.py`); output lands in `docs/examples/`.

Where a sketch has its own `--set` options, the example uses them and explains their effect. The full list is
in [Parameter reference](#parameter-reference).

### `fujii`

```bash
./perlinfield.py video fujii --seed 7 --size 256 --frames 30 --fps 15 \
    --steps 120 --loop -o docs/examples/fujii.gif
```
![fujii](docs/examples/fujii.gif)

`fujii` has no sketch-specific `--set` options. The example uses two common video options: `--steps 120`
doubles the default 60 drawing steps per frame so the faint orbit builds up more fully, and `--loop` closes
the parameter path so the last frame flows back into the first.

### `fujii-animated`

```bash
./perlinfield.py video fujii-animated --seed 9 --size 512 --frames 30 --fps 15 \
    --set speed=0.5 --set overlay=True --set prime=True --set rotate_hue=True \
    -o docs/examples/fujii-animated.gif
```
![fujii-animated](docs/examples/fujii-animated.gif)

`speed=0.5` drifts the parameters five times faster than the default `0.1` and turns the hue five times
faster when hue rotation is enabled. `overlay=True` prints the current amplitude, frequency and power rows
over the frame (the 512 px canvas keeps that text readable). `prime=True` starts from the orbit's final
bounding box so the first frame already fits the whole shape; `prime=False` starts with a zero bounding box
and zooms in as the orbit settles. `rotate_hue=True` turns the palette around the colour wheel during playback.

### `galaxies`

```bash
./perlinfield.py video galaxies --seed 7 --size 256 --frames 30 --fps 15 \
    -o docs/examples/galaxies.gif
```
![galaxies](docs/examples/galaxies.gif)

`galaxies` has no sketch-specific `--set` options: the animation morphs the coefficients of all ten
attractors and the backdrop. It supports the common `--loop` option, and `--pace` controls how quickly the
discs change.

### `circle`

```bash
./perlinfield.py video circle --seed 5 --size 256 --frames 30 --fps 15 \
    --set trail=150 --set steps_per_frame=3 --set warmup=150 \
    -o docs/examples/circle.gif
```
![circle](docs/examples/circle.gif)

The three options control the simulation clock. `trail=150` keeps 150 past steps visible, producing longer
fading trails than the default 120. `steps_per_frame=3` advances the simulation by three steps between
frames, controlling how fast the particles move. `warmup=150` runs 150 simulation steps before frame 0 so
the colonies have already formed.

### `perlin`

```bash
./perlinfield.py video perlin --seed 7 --size 256 --frames 30 --fps 15 \
    -o docs/examples/perlin.gif
```
![perlin](docs/examples/perlin.gif)

`perlin` has no sketch-specific `--set` options. The video morphs the parameters inside its random variation
formula, which bends the flow field and changes the picture. Common `--loop`, `--pace` and `--audio` options
apply as usual.

### `fractal`

```bash
./perlinfield.py video fractal --seed 9 --size 256 --frames 24 --fps 15 \
    --set points=1600000 --set search=20 --set t_step=0.3 --set keyframe_every=4 \
    -o docs/examples/fractal.gif
```
![fractal](docs/examples/fractal.gif)

`points=1600000` sets the sampling budget per fractal for a full still render and also supplies the default
for `frame_points` (one quarter, or 400,000, here); `frame_points` can override the per-frame count directly.
`search=20` tries fewer candidate coefficient sets while choosing the fractal structure, making setup faster
than the default 100. `t_step=0.3` adds 0.3 noise time per video frame (three times the default 0.1), so the
flames morph more quickly. `keyframe_every=4` renders only every fourth frame and cross-fades the frames in
between, which cuts render time.

### `cell`

```bash
./perlinfield.py video cell --seed 12 --size 256 --frames 30 --fps 15 \
    --set label=False -o docs/examples/cell.gif
```
![cell](docs/examples/cell.gif)

`cell` has one sketch option: `label`. The default `label=True` prints the seed beneath the artwork;
`label=False` hides it. Video scrolls down through a taller cellular automaton, because switching rules by
noise is chaotic rather than smoothly interpolated.

### `fujii3d`

```bash
./perlinfield.py video fujii3d --seed 7 --size 256 --frames 24 --fps 15 \
    -o docs/examples/fujii3d.gif
```
![fujii3d](docs/examples/fujii3d.gif)

The video morphs a 3D attractor's coefficients, drive speed and hues. `label=True` (the default) prints the
seed at the bottom; pass `--set label=False` to hide it. The sketch also supports `--loop`.

### `hexgrid`

```bash
./perlinfield.py video hexgrid --seed 11 --size 256 --frames 30 --fps 15 --pace 0.02 \
    --set label=False -o docs/examples/hexgrid.gif
```
![hexgrid](docs/examples/hexgrid.gif)

`--pace 0.02` moves four times faster than the `hexgrid` default of 0.005 epochs per frame, so shapes and
control points change visibly over the clip. `label=False` hides the seed text beneath the artwork. The
second sketch option is `font`: give a TrueType font path with arrows and box-drawing glyphs (for example
`--set font=/path/to/font.ttf`) to control which glyphs are drawn. Without it, the sketch checks common
Arial Unicode, DejaVu Sans and Segoe fonts and omits glyphs if none is found.

### `walker`

```bash
./perlinfield.py video walker --seed 6 --size 256 --frames 30 --fps 15 \
    --set label=False --set trail=600 --set steps_per_frame=40 \
    --set warmup=1500 --set min_walkers=60 \
    -o docs/examples/walker.gif
```
![walker](docs/examples/walker.gif)

`trail=600` keeps each line visible for 600 simulation steps (shorter than the default 2500, so the branches
stay crisp at this size). `steps_per_frame=40` runs 40 simulation steps between frames, setting the crawl
speed. `warmup=1500` grows the first network before frame 0, and `min_walkers=60` respawns lines whenever
fewer than 60 are alive so the picture does not empty out. `label=False` hides the seed text.

### `watercolor`

```bash
./perlinfield.py video watercolor --seed 5 --size 256 --frames 24 --fps 15 \
    -o docs/examples/watercolor.gif
```
![watercolor](docs/examples/watercolor.gif)

The animation morphs the base polygons and deformation of every translucent layer; the palette is fixed by
the seed. Its one sketch option is `label`: `label=True` prints the seed under the artwork (as here), and
`--set label=False` hides it. The sketch supports `--loop`.

### `field`

```bash
./perlinfield.py video field --seed 2 --size 256 --frames 24 --fps 15 \
    -o docs/examples/field.gif
```
![field](docs/examples/field.gif)

The video morphs the flame coefficients, camera and depth-of-field. `label=True` (the default, shown here)
prints the seed on the artwork; pass `--set label=False` to remove it. The sketch supports `--loop`.

### `flow`

```bash
./perlinfield.py video flow --seed 5 --size 256 --frames 30 --fps 15 --steps 120 \
    -o docs/examples/flow.gif
```
![flow](docs/examples/flow.gif)

`--steps 120` raises the drawing work per frame from the default 36 steps to 120, giving the particles longer,
brighter trails as the noise field drifts. `label=True` (the default, shown here) prints the seed at the
bottom; pass `--set label=False` to hide it. The sketch supports `--loop`.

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

A runnable example that saves a still and writes a speed-curve animation is in
`docs/examples/api_example.py`; run `python docs/examples/api_example.py` from the project folder.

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
