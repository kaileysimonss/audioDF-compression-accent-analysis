"""Checks for RQ3 on toy data with hand-worked answers.

Run from the repo root: pytest experiments/rq3_clip_flips
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from rq3_clip_flips import ALL, compute_tables, main, reportable_accents

CONFIG = {
    "seed": 42,
    "models": ["aasist", "ssl"],
    "reporting": {"min_speakers": 2},
    "bootstrap": {"n_samples": 200, "ci": 0.95},
}
THRESHOLD = 0.0  # flagged = score >= 0


def clip(dataset, accent, speaker, clip_id, original, opus, g711, model="aasist", split="test"):
    """One clip's three versions. Each flag is True (flagged) or False (accepted)."""
    base = dict(clip_id=clip_id, speaker_id=speaker, accent=accent, accent_shared=None,
                dataset=dataset, split=split, model=model)
    return [{**base, "codec": c, "score": 1.0 if f else -1.0}
            for c, f in (("original", original), ("opus_12k", opus), ("g711", g711))]


def toy_scores(model="aasist"):
    """The README example (speakers A, B, C) under G.711, plus Opus flags, in GLOBE.

    Accent x has A and B; accent y has C and D; accent z has only E (too small).
      A: a1..a4, original flags a4.  G.711 flags a1.         Opus flags a1, a2.
      B: b1, original accepts.       G.711 flags b1.         Opus accepts b1.
      C: c1, original flags.         G.711 flags c1.         Opus accepts c1.
      D: d1, original accepts.       nothing flagged.
      E: e1, original accepts.       G.711 flags e1.         Opus flags e1.
    """
    r = []
    r += clip("globe", "x", "A", "a1", False, True, True, model)
    r += clip("globe", "x", "A", "a2", False, True, False, model)
    r += clip("globe", "x", "A", "a3", False, False, False, model)
    r += clip("globe", "x", "A", "a4", True, True, False, model)
    r += clip("globe", "x", "B", "b1", False, False, True, model)
    r += clip("globe", "y", "C", "c1", True, False, True, model)
    r += clip("globe", "y", "D", "d1", False, False, False, model)
    r += clip("globe", "z", "E", "e1", False, True, True, model)
    return pd.DataFrame(r)


def flagged(scores):
    out = scores.copy()
    out["flagged"] = out["score"] >= THRESHOLD
    return out


def row(table, **keys):
    sel = np.ones(len(table), dtype=bool)
    for k, v in keys.items():
        sel &= table[k] == v
    assert sel.sum() == 1, keys
    return table[sel].iloc[0]


def test_readme_example_g711():
    flips, _, _ = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    x = row(flips, accent="x", codec="g711")
    # A: 1 of 3 accepted clips flipped; B: 1 of 1.
    assert x["flip_rate"] == pytest.approx((1 / 3 + 1) / 2 * 100)
    assert x["n_speakers"] == 2 and x["n_clips"] == 5 and x["n_speakers_excluded"] == 0
    assert x["n_accepted"] == 4 and x["n_flipped"] == 2
    # y: C has no accepted clip -> left out; D: 0 of 1.
    y = row(flips, accent="y", codec="g711")
    assert y["n_speakers_excluded"] == 1 and y["flip_rate"] == pytest.approx(0.0)


def test_all_row_averages_speakers_directly():
    flips, _, _ = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    a = row(flips, accent=ALL, codec="g711")
    # Speakers with accepted clips: A 1/3, B 1, D 0, E 1 (E's accent is too small but still counted).
    assert a["flip_rate"] == pytest.approx((1 / 3 + 1 + 0 + 1) / 4 * 100)
    assert a["n_speakers"] == 5 and a["n_speakers_excluded"] == 1
    # Newly flagged over all clips: A 1/4, B 1, C 0, D 0, E 1. Newly accepted: A 1/4.
    assert a["newly_flagged_pp"] == pytest.approx((1 / 4 + 1 + 0 + 0 + 1) / 5 * 100)
    assert a["newly_accepted_pp"] == pytest.approx((1 / 4) / 5 * 100)


def test_small_accent_has_no_row():
    flips, _, dropped = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    assert set(flips["accent"]) == {ALL, "x", "y"}
    assert dropped == {"globe": {"z": 1}}
    original = toy_scores().query("codec == 'original'")
    assert reportable_accents(original, 2) == (["x", "y"], {"z": 1})


def test_ci_brackets_rate_and_is_zero_without_flips():
    flips, _, _ = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    for _, r in flips.iterrows():
        assert r["ci_low"] <= r["flip_rate"] <= r["ci_high"]
    y_opus = row(flips, accent="y", codec="opus_12k")  # only D counted, and D doesn't flip
    assert (y_opus["flip_rate"], y_opus["ci_low"], y_opus["ci_high"]) == (0.0, 0.0, 0.0)


def test_codec_difference_is_paired_by_speaker():
    _, diffs, _ = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    d = row(diffs, dataset="globe", model="aasist")
    # Opus per speaker: A 2/3, B 0, D 0, E 1. G.711: A 1/3, B 1, D 0, E 1.
    assert d["flip_rate_opus_12k"] == pytest.approx((2 / 3 + 0 + 0 + 1) / 4 * 100)
    assert d["flip_rate_g711"] == pytest.approx((1 / 3 + 1 + 0 + 1) / 4 * 100)
    assert d["diff_pp"] == pytest.approx((-1 / 3 + 1 + 0 + 0) / 4 * 100)
    assert d["n_speakers"] == 4
    assert d["diff_ci_low"] <= d["diff_pp"] <= d["diff_ci_high"]
    assert 0 <= d["p_value"] <= 1


def test_validation_rows_ignored_by_main(tmp_path):
    extra = pd.DataFrame(clip("globe", "x", "V", "v1", False, True, True, split="validation"))
    paths = write_inputs(tmp_path, pd.concat([toy_scores(), extra]))
    flips, _ = main(["--model", "aasist", *paths])
    assert row(flips, accent=ALL, codec="g711")["n_speakers"] == 5


def test_mismatched_clips_raise():
    scores = toy_scores()
    scores = scores[~((scores["clip_id"] == "a2") & (scores["codec"] == "g711"))]
    with pytest.raises(ValueError, match="same clips"):
        compute_tables(flagged(scores), ["aasist"], CONFIG)


def test_reproducible():
    a = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    b = compute_tables(flagged(toy_scores()), ["aasist"], CONFIG)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])


def write_inputs(tmp_path, scores):
    scores_path, thresholds_path, config_path = tmp_path / "scores.csv", tmp_path / "thr.csv", tmp_path / "config.yaml"
    scores.to_csv(scores_path, index=False)
    pd.DataFrame({"model": ["aasist", "ssl"], "threshold": [THRESHOLD, THRESHOLD]}).to_csv(thresholds_path, index=False)
    config_path.write_text(yaml.safe_dump(CONFIG))
    return ["--scores", str(scores_path), "--thresholds", str(thresholds_path),
            "--out-dir", str(tmp_path), "--config", str(config_path)]


def test_single_model_keeps_other_rows_and_holm_uses_merged_table(tmp_path):
    paths = write_inputs(tmp_path, pd.concat([toy_scores("aasist"), toy_scores("ssl")]))
    main(["--model", "aasist", *paths])
    flips, diffs = main(["--model", "ssl", *paths])
    assert set(flips["model"]) == {"aasist", "ssl"} and set(diffs["model"]) == {"aasist", "ssl"}
    assert len(diffs) == 2
    # Holm over both rows: the smaller p is multiplied by 2 (capped at 1).
    p = diffs["p_value"].sort_values().to_numpy()
    assert diffs["p_holm"].min() == pytest.approx(min(1.0, 2 * p[0]))
    saved = pd.read_csv(tmp_path / "rq3_codec_difference.csv")
    assert {"p_holm", "significant_holm"} <= set(saved.columns)


def test_missing_threshold_raises(tmp_path):
    paths = write_inputs(tmp_path, toy_scores())
    pd.DataFrame({"model": ["ssl"], "threshold": [0.0]}).to_csv(tmp_path / "thr.csv", index=False)
    with pytest.raises(ValueError, match="calibration"):
        main(["--model", "aasist", *paths])
