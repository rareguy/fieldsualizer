# Third-party licenses

perlinfield is a Python port of two MIT licensed projects by Dawid Alimowski, and its noise
code is a port of a third MIT licensed library. MIT requires the copyright notice and permission
text to be kept with copies of the code, so they are reproduced below. perlinfield's own license
is in `LICENSE` (MIT as well).

| Component | Used in perlinfield | License | Copyright |
|---|---|---|---|
| perlinfieldbot | `fujii`, `fujii-animated`, `galaxies`, `circle`, `perlin`, `fractal` sketches, the flame variation library | MIT | 2020 Dawid Alimowski |
| art-automata | `cell`, `fujii3d`, `hexgrid`, `walker`, `watercolor`, `field`, `flow` sketches | MIT | 2019 Dawid Alimowski |
| FastNoise | `perlinfield/noise.py` is a vectorised port of its `PerlinFractal` | MIT | 2017 Jordan Peck |

`PerlinNoise.h` (Ryo Suzuki, MIT) is bundled with perlinfieldbot but is not ported, so its notice
is not required here.

## perlinfieldbot

    MIT License

    Copyright (c) 2020 Dawid Alimowski

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## art-automata

    MIT License

    Copyright (c) 2019 Dawid Alimowski

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## FastNoise

    MIT License

    Copyright(c) 2017 Jordan Peck

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions :

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Runtime dependencies (installed with pip, not bundled)

| Package | License |
|---|---|
| numpy | BSD-3-Clause |
| Pillow | MIT-CMU (HPND) |
| imageio | BSD-2-Clause |
| imageio-ffmpeg | BSD-2-Clause. It downloads or bundles an FFmpeg binary, which is licensed under LGPL or GPL depending on the build (the macOS build used here includes libx264, so GPL). The binary is only run as a separate process; check its license before redistributing it with your own software. |
| numba (optional) | BSD-2-Clause |
| pytest (optional) | MIT |

## Ideas credited by the original sources

The art-automata sources cite these references, and the port follows them: the flame fractal papers
(flam3 / Draves, Clemson thesis), inconvergent's depth-of-field article, GenerateMe's blog, how-to-build-du-e on Tumblr
(Fujii), Tyler Hobbs's watercolor essay and Kjetil Golid's work (watercolor), and a Twitter GIF that inspired `walker`.
