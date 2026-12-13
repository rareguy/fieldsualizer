"""Write frame sequences to video (mp4/webm/mov via ffmpeg) or GIF."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
from PIL import Image


def write_video(frames: Iterable[np.ndarray], path, fps: int = 30,
                on_frame: Optional[Callable[[int], None]] = None) -> int:
    """Consume ``frames`` (uint8 HxWx3 arrays) and write them to ``path``.

    The container is chosen from the extension. Returns the number of frames written.
    Frame sizes are cropped to even numbers so H.264 / yuv420p accepts them.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    count = 0
    if ext == ".gif":
        images = []
        for frame in frames:
            images.append(Image.fromarray(_even(frame)))
            count += 1
            if on_frame:
                on_frame(count)
        if not images:
            raise ValueError("no frames to write")
        images[0].save(path, save_all=True, append_images=images[1:],
                       duration=int(round(1000 / fps)), loop=0)
        return count

    import imageio.v2 as imageio  # imported lazily so stills work without ffmpeg

    kwargs = dict(fps=fps, macro_block_size=1)
    if ext in (".mp4", ".mov", ".m4v", ".mkv"):
        kwargs.update(codec="libx264", pixelformat="yuv420p", quality=8)
    writer = imageio.get_writer(str(path), **kwargs)
    try:
        for frame in frames:
            writer.append_data(_even(frame))
            count += 1
            if on_frame:
                on_frame(count)
    finally:
        writer.close()
    if count == 0:
        raise ValueError("no frames to write")
    return count


def _even(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return np.ascontiguousarray(frame[: h - h % 2, : w - w % 2])
