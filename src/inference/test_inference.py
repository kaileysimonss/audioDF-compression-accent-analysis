"""Checks that don't need the model weights. Run with: pytest src/inference"""

import numpy as np
import pytest
import soundfile as sf

from src.inference.audio import WINDOW, fix_length, load_clip


def test_long_clip_keeps_its_first_samples():
    x = np.arange(WINDOW + 500, dtype=np.float32)
    assert np.array_equal(fix_length(x), x[:WINDOW])


@pytest.mark.parametrize("n", [1, 999, WINDOW // 2, WINDOW - 1, WINDOW])
def test_short_clip_is_repeated(n):
    x = np.arange(n, dtype=np.float32)
    y = fix_length(x)
    assert len(y) == WINDOW
    assert np.array_equal(y, x[np.arange(WINDOW) % n])


def test_empty_and_wrong_rate_are_errors(tmp_path):
    with pytest.raises(ValueError):
        fix_length(np.zeros(0, dtype=np.float32))
    sf.write(tmp_path / "a.wav", np.zeros(800), 8000)
    with pytest.raises(ValueError):
        load_clip(tmp_path / "a.wav")
