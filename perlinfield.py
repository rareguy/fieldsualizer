#!/usr/bin/env python3
"""Run perlinfield without installing it:  ./perlinfield.py perlin --seed 42

If numpy/Pillow/imageio are missing from the current Python but a local .venv exists,
the script re-runs itself with the .venv interpreter.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(HERE, ".venv", "bin", "python")

try:
    import numpy, PIL, imageio  # noqa: F401,E401
except ImportError:
    in_venv = os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(HERE, ".venv"))
    if os.path.exists(VENV_PYTHON) and not in_venv:
        os.execv(VENV_PYTHON, [VENV_PYTHON, os.path.abspath(__file__)] + sys.argv[1:])
    sys.exit("Missing dependencies. Run: pip install numpy Pillow imageio imageio-ffmpeg "
             "(optional: numba)")

if HERE not in sys.path:
    sys.path.insert(0, HERE)

from perlinfield.cli import main  # the perlinfield/ package, not this file

if __name__ == "__main__":
    sys.exit(main())
