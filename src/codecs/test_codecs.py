"""Checks on a synthetic clip; needs ffmpeg. Run with: pytest src/codecs"""

import os
import shutil

import numpy as np
import pytest
import soundfile as sf

from src.codecs.apply_codecs import RATE, encode_args, ffmpeg_path, make_version
from src.evaluation import load_config

pytestmark = pytest.mark.skipif(not (os.environ.get("FFMPEG") or shutil.which("ffmpeg")), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def versions(tmp_path_factory):
    """A 3.21 s, 48 kHz stereo clip with energy at 500 Hz and 6 kHz, in every configured version."""
    folder, ffmpeg = tmp_path_factory.mktemp("codecs"), ffmpeg_path()
    t = np.arange(int(3.21 * 48000)) / 48000
    x = (0.2 * np.sin(2 * np.pi * 500 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t)) * (1 + np.sin(2 * np.pi * 3 * t)) / 2
    sf.write(folder / "raw.wav", np.stack([x, x], 1), 48000)
    out = {"original": folder / "original" / "clip.wav"}
    make_version(ffmpeg, folder / "raw.wav", out["original"], {})
    for codec, settings in load_config()["codecs"].items():
        if codec != "original":
            out[codec] = folder / codec / "clip.wav"
            make_version(ffmpeg, out["original"], out[codec], settings)
    return {k: sf.read(p) for k, p in out.items()}


def band(audio, low, high):
    power = np.abs(np.fft.rfft(audio)) ** 2
    f = np.fft.rfftfreq(len(audio), 1 / RATE)
    return power[(f >= low) & (f < high)].sum()


def test_format_and_length(versions):
    for audio, rate in versions.values():
        assert rate == RATE and audio.ndim == 1
        assert abs(len(audio) / rate - 3.21) < 0.05


def test_versions_line_up_in_time(versions):
    """No codec delay: the envelope of each version peaks at the same time as the original's."""
    a = versions["original"][0]
    for codec, (b, _) in versions.items():
        n = min(len(a), len(b))
        smooth = [np.convolve(np.abs(v[:n]), np.ones(800) / 800, "same") for v in (a, b)]
        lag = np.argmax(np.correlate(*[s[::80] - s.mean() for s in smooth], "full")) - (len(smooth[0][::80]) - 1)
        assert abs(lag * 80 / RATE) <= 0.02, codec


def test_g711_removes_everything_above_4_khz(versions):
    original, g711 = versions["original"][0], versions["g711"][0]
    assert band(original, 5500, 6500) > 0.1 * band(original, 400, 600)
    assert band(g711, 4500, 8000) < 1e-3 * band(g711, 400, 600)


def test_config_settings_reach_ffmpeg():
    args, ext = encode_args({"codec": "libopus", "bitrate": "12k", "application": "voip"})
    assert ext == ".opus" and args[args.index("-b:a") + 1] == "12k" and args[-1] == "voip"
