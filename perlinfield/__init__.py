"""perlinfield: Python port of perlinfieldbot (seeded generative abstract art)."""
from .sketches import SKETCHES, Sketch
from .video import write_video

__version__ = "0.1.0"


def create(name: str, seed=None, size=None, quality: float = 1.0, **options) -> Sketch:
    """Build a sketch by name, e.g. ``create("fractal", seed=42, size=1024)``."""
    try:
        cls = SKETCHES[name]
    except KeyError:
        raise ValueError(f"unknown sketch {name!r}; choose from {', '.join(SKETCHES)}") from None
    return cls(seed=seed, size=size, quality=quality, **options)


__all__ = ["SKETCHES", "Sketch", "create", "write_video", "__version__"]
