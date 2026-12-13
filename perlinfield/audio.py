"""Audio reactivity: turn the bass of an audio file into a per-frame speed curve.

ffmpeg (the binary bundled with ``imageio-ffmpeg``) decodes any common format (mp3, wav,
flac, m4a, ogg...) so no extra Python dependency is needed.

Pipeline: decode to mono -> for each video frame take a window of audio around that frame
-> amplitude of the 20-80 Hz band (FFT) -> normalise to 0..1 -> attack/release smoothing
-> speed multiplier ``floor + boost * envelope``.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 11025        # plenty for a 20-80 Hz band, and cheap to decode
BASS_LOW = 20.0            # default bass band, in Hz
BASS_HIGH = 80.0
MIN_REFERENCE = 0.03       # band amplitude (0.6 x a sine's amplitude) below which it counts as quiet


def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Whole file as mono float32 samples in -1..1 at ``sample_rate``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"audio file not found: {path}")
    cmd = [_ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
           "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError(f"could not decode audio from {path}: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def bass_amplitude(samples: np.ndarray, sample_rate: int, fps: float, frames: int,
                   low: float = BASS_LOW, high: float = BASS_HIGH, window: int = 2048) -> np.ndarray:
    """Amplitude of the ``low``..``high`` Hz band around each video frame (unnormalised).

    Frame ``i`` looks at ``window`` samples centred on time ``i / fps``; past the end of the
    audio the signal is treated as silence.
    """
    if not 0 < low < high < sample_rate / 2:
        raise ValueError("need 0 < low < high < sample_rate / 2")
    hann = np.hanning(window).astype(np.float32)
    freqs = np.fft.rfftfreq(window, 1.0 / sample_rate)
    band = (freqs >= low) & (freqs <= high)
    padded = np.concatenate([np.zeros(window, np.float32), samples, np.zeros(window, np.float32)])
    out = np.empty(frames)
    chunk = 256
    for start in range(0, frames, chunk):
        idx = np.arange(start, min(frames, start + chunk))
        first = (idx / fps * sample_rate).astype(np.int64) - window // 2 + window
        seg = padded[first[:, None] + np.arange(window)[None, :]] * hann
        spec = np.abs(np.fft.rfft(seg, axis=1))[:, band]
        out[idx] = np.sqrt((spec ** 2).sum(axis=1)) / window * 2      # ~ amplitude of the band
    return out


def normalise(amplitude: np.ndarray) -> np.ndarray:
    """Scale to 0..1 against the loud parts (95th percentile), so one stray peak does not
    flatten everything else. The reference never drops below ``MIN_REFERENCE`` (about -26 dBFS),
    so a track with almost no bass stays calm instead of having its noise stretched to full range."""
    ref = max(float(np.percentile(amplitude, 95)), MIN_REFERENCE)
    return np.clip(amplitude / ref, 0.0, 1.0)


def smooth(envelope: np.ndarray, attack: float = 0.6, release: float = 0.12) -> np.ndarray:
    """Rise quickly on a bass hit, fall back slowly (per-frame exponential smoothing)."""
    out = np.empty_like(envelope)
    y = 0.0
    for i, x in enumerate(envelope):
        y += (attack if x > y else release) * (x - y)
        out[i] = y
    return out


@dataclass
class BassReactive:
    """Bass envelope and the speed multipliers derived from it."""
    envelope: np.ndarray        # 0..1 per frame
    speed: np.ndarray           # multiplier per frame (1.0 = the sketch's normal pace)
    duration: float             # seconds of audio

    def summary(self) -> str:
        return (f"audio {self.duration:.1f}s, bass envelope mean {self.envelope.mean():.2f}, "
                f"speed x{self.speed.min():.2f}..x{self.speed.max():.2f} (mean x{self.speed.mean():.2f})")


def analyse(path, fps: float, frames: int, floor: float = 0.1, boost: float = 4.0,
            low: float = BASS_LOW, high: float = BASS_HIGH, attack: float = 0.6,
            release: float = 0.12) -> BassReactive:
    """Per-frame speed multipliers for a video of ``frames`` frames at ``fps``.

    ``speed = floor + boost * envelope``: ``floor`` is the pace in silence (as a share of the
    normal pace), ``floor + boost`` the pace at the loudest bass.
    """
    samples = decode_audio(path)
    raw = bass_amplitude(samples, SAMPLE_RATE, fps, frames, low, high)
    env = smooth(normalise(raw), attack, release)
    return BassReactive(env, floor + boost * env, len(samples) / SAMPLE_RATE)


def audio_length(path) -> float:
    return len(decode_audio(path)) / SAMPLE_RATE


def add_audio_track(video_path, audio_path, seconds: float) -> None:
    """Replace ``video_path`` with a copy that has ``audio_path`` as its soundtrack.

    The video stream is copied untouched; the audio is cut to ``seconds`` and encoded as AAC
    (or Opus for webm).
    """
    video_path = Path(video_path)
    codec = "libopus" if video_path.suffix.lower() == ".webm" else "aac"
    tmp = video_path.with_name(video_path.stem + ".withaudio" + video_path.suffix)
    cmd = [_ffmpeg(), "-v", "error", "-y", "-i", str(video_path), "-i", str(audio_path),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", codec, "-t", f"{seconds:.3f}",
           str(tmp)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not add the audio: {proc.stderr.decode(errors='replace').strip()}")
    tmp.replace(video_path)
