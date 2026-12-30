"""Checks for the RQ2 table, on toy data with hand-worked answers.

Run from the repo root: pytest experiments/rq2_compression_gap
"""

import pandas as pd
import pytest

from rq2_fpr_change_by_accent import compute_table

CONFIG = {
    "seed": 42,
    "models": ["ssl"],
    "reporting": {"min_speakers": 2, "reference_accent": {"globe": "us"}},
    "bootstrap": {"n_samples": 200, "ci": 0.95},
}


def toy_scores():
    """Clips flagged as (original, opus_12k, g711).

    us changes by +25 pp with Opus and 0 with G.711; scottish by +75 pp and -25 pp.
    """
    speakers = [
        ("us", "u1", [(0, 1, 0), (0, 0, 0)]), ("us", "u2", [(1, 1, 1)]),
        ("scottish", "s1", [(0, 1, 0)]), ("scottish", "s2", [(1, 1, 0), (0, 1, 0)]),
    ]
    return pd.DataFrame([
        dict(clip_id=f"{spk}_{i}", speaker_id=spk, accent=accent, dataset="globe", split="test", codec=codec, model="ssl", score=score)
        for accent, spk, clips in speakers for i, clip in enumerate(clips)
        for codec, score in zip(("original", "opus_12k", "g711"), clip)
    ])


@pytest.mark.parametrize("codec, us, scottish", [("opus_12k", 25, 75), ("g711", 0, -25)])
def test_change_and_gap(codec, us, scottish):
    table, _ = compute_table(toy_scores(), {"ssl": 0.5}, CONFIG)
    t = table[table["codec"] == codec].set_index("accent")
    assert t.loc["us", "change_pp"] == pytest.approx(us)
    assert t.loc["scottish", "change_pp"] == pytest.approx(scottish)
    assert t.loc["scottish", "gap_pp"] == pytest.approx(scottish - us)
    assert t.loc["us", "gap_pp"] == 0 and pd.isna(t.loc["us", "p_value"])
    assert (t["fpr_codec"] - t["fpr_original"]).to_list() == pytest.approx(t["change_pp"].to_list())


def test_missing_version_is_an_error():
    scores = toy_scores()
    with pytest.raises(ValueError):
        compute_table(scores.drop(scores[(scores["clip_id"] == "s1_0") & (scores["codec"] == "g711")].index), {"ssl": 0.5}, CONFIG)
