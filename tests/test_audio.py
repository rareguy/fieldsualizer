import subprocess
import wave

import numpy as np
import pytest

import perlinfield
from perlinfield import audio
from perlinfield.cli import main

SR = 22050


def _wav(path, seconds, kick_until, tone_from=None):
    """60 Hz kicks every 0.25 s until ``kick_until``, and a loud 1 kHz tone from ``tone_from``."""
    t = np.arange(int(SR * seconds)) / SR
    x = np.zeros_like(t)
    for b in np.arange(0, kick_until, 0.25):
        m = (t >= b) & (t < b + 0.15)
        x[m] += np.sin(2 * np.pi * 60 * (t[m] - b)) * np.exp(-(t[m] - b) * 14)
    if tone_from is not None:
        x += np.where(t >= tone_from, 0.8, 0.0) * np.sin(2 * np.pi * 1000 * t)
    x = (x / max(np.abs(x).max(), 1e-9) * 0.9 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.tobytes())
    return path


def test_envelope_follows_bass_and_ignores_treble(tmp_path):
    wav = _wav(tmp_path / "a.wav", 4.0, kick_until=2.0, tone_from=2.0)
    r = audio.analyse(wav, fps=30, frames=120)
    assert r.envelope[:55].mean() > 0.4                    # kicks
    assert r.envelope[70:].mean() < 0.05                   # only a loud 1 kHz tone: not bass
    assert abs(r.duration - 4.0) < 0.05
    assert r.speed.min() >= 0.1 - 1e-9 and r.speed.max() <= 4.1 + 1e-9


def test_bass_band_is_configurable(tmp_path):
    wav = _wav(tmp_path / "a.wav", 2.0, kick_until=2.0)
    inside = audio.analyse(wav, 30, 60).envelope.mean()          # the default band
    outside = audio.analyse(wav, 30, 60, low=300, high=1000).envelope.mean()
    assert inside > 0.6 and outside < 0.25


def test_silence_gives_the_floor_speed(tmp_path):
    wav = _wav(tmp_path / "s.wav", 1.0, kick_until=0.0)
    r = audio.analyse(wav, 30, 30, floor=0.2, boost=3.0)
    assert np.allclose(r.speed, 0.2)


def test_missing_or_bad_audio_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        audio.decode_audio(tmp_path / "nope.wav")
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError):
        audio.decode_audio(bad)


def test_time_follows_the_speed_curve():
    sk = perlinfield.create("fujii", seed=1, size=64, quality=0.1)
    assert sk.frame_time(5) == pytest.approx(5 * sk.pace)          # no curve: constant pace
    sk.set_speed_curve([9.0, 1.0, 2.0, 0.0, 3.0])
    assert sk.frame_time(0) == 0.0                                 # frame 0 is always the still
    steps = [sk.frame_time(i + 1) - sk.frame_time(i) for i in range(4)]
    assert steps == pytest.approx([1 * sk.pace, 2 * sk.pace, 0.0, 3 * sk.pace])


def test_animate_renders_frames_at_those_times(monkeypatch):
    sk = perlinfield.create("hexgrid", seed=1, size=64, quality=0.1)
    seen = []
    monkeypatch.setattr(sk, "render_frame", lambda t, steps=None: seen.append(t) or np.zeros((2, 2, 3), np.uint8))
    sk.set_speed_curve([1.0, 2.0, 0.5, 4.0])
    list(sk.animate(4))
    assert seen == pytest.approx([0.0, 2 * sk.pace, 2.5 * sk.pace, 6.5 * sk.pace])


@pytest.mark.parametrize("name", ["circle", "walker"])
def test_simulations_freeze_when_speed_is_zero(name):
    sk = perlinfield.create(name, seed=2, size=96, warmup=30, steps_per_frame=10) \
        if name == "walker" else perlinfield.create(name, seed=2, size=96, warmup=5)
    sk.set_speed_curve([1.0, 0.0, 0.0, 1.0])
    f = list(sk.animate(4))
    assert np.array_equal(f[0], f[1]) and np.array_equal(f[1], f[2])    # nothing moved
    assert not np.array_equal(f[2], f[3])                               # then it moves again


def test_cli_adds_soundtrack_and_matches_audio_length(tmp_path):
    wav = _wav(tmp_path / "a.wav", 1.0, kick_until=1.0)
    out = tmp_path / "v.mp4"
    assert main(["video", "cell", "--seed", "1", "--size", "96", "--fps", "10",
                 "--audio", str(wav), "-o", str(out)]) == 0
    import imageio_ffmpeg
    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(out)],
                          capture_output=True, text=True).stderr
    assert "Video: h264" in info and "Audio: aac" in info
    import imageio.v2 as imageio
    assert sum(1 for _ in imageio.get_reader(str(out))) == 10          # 1 s of audio at 10 fps


def test_cli_mute_and_gif_skip_the_soundtrack(tmp_path):
    wav = _wav(tmp_path / "a.wav", 1.0, kick_until=1.0)
    out = tmp_path / "m.mp4"
    main(["video", "cell", "--seed", "1", "--size", "96", "--fps", "5", "--audio", str(wav),
          "--mute", "-o", str(out)])
    import imageio_ffmpeg
    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(out)],
                          capture_output=True, text=True).stderr
    assert "Audio:" not in info
    assert main(["video", "cell", "--seed", "1", "--size", "96", "--fps", "5", "--audio", str(wav),
                 "-o", str(tmp_path / "g.gif")]) == 0


def test_default_bass_band_is_20_to_80_hz(tmp_path):
    assert (audio.BASS_LOW, audio.BASS_HIGH) == (20.0, 80.0)
    from perlinfield.cli import build_parser
    args = build_parser().parse_args(["video", "fujii"])
    assert (args.bass_low, args.bass_high) == (20.0, 80.0)

    def tone(freq):
        t = np.arange(SR * 2) / SR
        x = (0.8 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
        path = tmp_path / f"t{freq}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(x.tobytes())
        return path
    raw = lambda f: audio.bass_amplitude(audio.decode_audio(tone(f)), audio.SAMPLE_RATE, 30, 30).mean()
    assert raw(50) > 0.3                 # inside the band
    assert raw(150) < 0.05               # in the old 20-200 Hz band, now excluded
