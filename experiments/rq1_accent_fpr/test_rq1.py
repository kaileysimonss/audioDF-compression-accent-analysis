"""Checks for the RQ1 table, on toy data with hand-worked answers.

Run from the repo root: pytest experiments/rq1_accent_fpr
"""

import pandas as pd
import pytest
import yaml

from rq1_fpr_by_accent import COLUMNS, compute_table, main

CONFIG = {
    "seed": 42,
    "models": ["aasist", "ssl"],
    "reporting": {"min_speakers": 2, "reference_accent": {"globe": "us"}},
    "bootstrap": {"n_samples": 200, "ci": 0.95},
}
THRESHOLDS = {"aasist": 0.5, "ssl": 0.5}


def toy_scores():
    """us: 25% FPR. scottish: 75%, where counting clips instead of speakers would give 80%. welsh: 1 speaker."""
    speakers = [
        ("us", "u1", [1, 0]), ("us", "u2", [0]),
        ("scottish", "s1", [1, 1, 1]), ("scottish", "s2", [1, 0]),
        ("welsh", "w1", [1]),
    ]
    rows = [
        dict(clip_id=f"{spk}_{i}", speaker_id=spk, accent=accent, dataset="globe", split="test", codec=codec, model=model, score=score)
        for model in ("aasist", "ssl") for codec in ("original", "opus_12k", "g711")
        for accent, spk, scores in speakers for i, score in enumerate(scores)
    ]
    # A validation speaker, always flagged, that must not be counted.
    rows += [{**r, "speaker_id": "v1", "clip_id": "v1_0", "split": "validation", "score": 1} for r in rows if r["clip_id"] == "u2_0"]
    return pd.DataFrame(rows)


def test_fpr_and_difference():
    table, dropped = compute_table(toy_scores(), THRESHOLDS, CONFIG)
    t = table[(table["model"] == "ssl") & (table["codec"] == "g711")].set_index("accent")
    assert t.loc["us", "fpr"] == pytest.approx(25)
    assert t.loc["scottish", "fpr"] == pytest.approx(75)
    assert t.loc["scottish", "diff_pp"] == pytest.approx(50)
    assert (t.loc["scottish", "n_speakers"], t.loc["scottish", "n_clips"]) == (2, 5)
    assert t.loc["us", "diff_pp"] == 0 and pd.isna(t.loc["us", "p_value"])
    assert dropped == {("globe", "welsh"): 1} and "welsh" not in t.index


def test_one_model_at_a_time_matches_all(tmp_path):
    toy_scores().to_csv(tmp_path / "scores.csv", index=False)
    pd.DataFrame({"model": ["aasist", "ssl"], "threshold": [0.5, 0.5]}).to_csv(tmp_path / "thresholds.csv", index=False)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(CONFIG))

    def run(model, out):
        main(["--model", model, "--scores", str(tmp_path / "scores.csv"), "--thresholds", str(tmp_path / "thresholds.csv"),
              "--config", str(tmp_path / "config.yaml"), "--out", str(tmp_path / out)])
        return pd.read_csv(tmp_path / out)

    both = run("all", "a.csv")
    run("ssl", "b.csv")
    run("aasist", "b.csv")
    again = run("ssl", "b.csv")
    assert list(both.columns) == COLUMNS
    pd.testing.assert_frame_equal(both, again)
    assert both["p_holm"].notna().sum() == 6  # scottish x 2 models x 3 codecs
