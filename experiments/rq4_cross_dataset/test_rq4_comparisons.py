"""Checks for the RQ4 FPR comparisons on toy data with hand-worked answers.

Run from the repo root: pytest experiments/rq4_cross_dataset
"""

import pandas as pd
import pytest
import yaml

import rq4_dataset_comparison as dataset_cmp
import rq4_detector_comparison as detector_cmp
from rq4_common import agreement, check_groups, eligible_groups, group_key, load_test_rows

CONFIG = {
    "seed": 42,
    "models": ["aasist", "ssl"],
    "reporting": {"min_speakers": 2},
    "bootstrap": {"n_samples": 200, "ci": 0.95},
}


def clip(dataset, accent, shared, speaker, clip_id, original, opus, model, split="test"):
    """One clip's three versions. Flags: True = flagged (score 1), False = accepted (score -1).
    G.711 never changes the decision."""
    base = dict(clip_id=clip_id, speaker_id=speaker, accent=accent, accent_shared=shared,
                dataset=dataset, split=split, model=model)
    return [{**base, "codec": c, "score": 1.0 if f else -1.0}
            for c, f in (("original", original), ("opus_12k", opus), ("g711", original))]


def toy_scores():
    """AASIST under Opus:
      GLOBE scottish: gA clips (F->T, F->F) change 1/2; gB (F->T) change 1.  Mean 0.75.
      OpenSLR scottish: oA (F->F) 0; oB (F->T) 1.                             Mean 0.5.
      England: no flips; OpenSLR's two speakers have different accents (merged group).
      Irish: 2 GLOBE speakers, 1 OpenSLR speaker -> left out.
    SSL never flips (every change 0). An unmapped GLOBE accent is present too.
    """
    r = []
    for model in ("aasist", "ssl"):
        flip = model == "aasist"
        r += clip("globe", "scottish_english", "scottish_english", "gA", "ga1", False, flip, model)
        r += clip("globe", "scottish_english", "scottish_english", "gA", "ga2", False, False, model)
        r += clip("globe", "scottish_english", "scottish_english", "gB", "gb1", False, flip, model)
        r += clip("openslr83", "scottish_english", "scottish_english", "oA", "oa1", False, False, model)
        r += clip("openslr83", "scottish_english", "scottish_english", "oB", "ob1", False, flip, model)
        r += clip("globe", "england_english", "england_english", "gC", "gc1", False, False, model)
        r += clip("globe", "england_english", "england_english", "gD", "gd1", True, True, model)
        r += clip("openslr83", "southern_england_english", "england_english", "oC", "oc1", False, False, model)
        r += clip("openslr83", "northern_england_english", "england_english", "oD", "od1", False, False, model)
        r += clip("globe", "irish_english", "irish_english", "gE", "ge1", False, False, model)
        r += clip("globe", "irish_english", "irish_english", "gF", "gf1", False, False, model)
        r += clip("openslr83", "irish_english", "irish_english", "oE", "oe1", False, False, model)
        r += clip("globe", "us_english", None, "gU", "gu1", False, False, model)
    return pd.DataFrame(r)


def flagged_test(scores=None):
    test, groups, dropped = load_test_rows(toy_scores() if scores is None else scores, 2)
    test = test.copy()
    test["flagged"] = test["score"] >= 0
    return test, groups, dropped


def row(table, **keys):
    sel = pd.Series(True, index=table.index)
    for k, v in keys.items():
        sel &= table[k] == v
    assert sel.sum() == 1, keys
    return table[sel].iloc[0]


# --- Groups ------------------------------------------------------------------------


def test_groups_and_small_group_left_out():
    _, groups, dropped = flagged_test()
    assert groups == ["england_english", "scottish_english"]
    assert dropped == {"irish_english": {"globe": 2, "openslr83": 1}}


def test_group_key_rule():
    test, _, _ = flagged_test()
    eng = test[test["accent_shared"] == "england_english"]
    assert group_key(eng[eng["dataset"] == "globe"], "england_english") == "england_english"
    assert group_key(eng[eng["dataset"] == "openslr83"], "england_english") == "england_english"
    scot = test[(test["accent_shared"] == "scottish_english") & (test["dataset"] == "openslr83")]
    assert group_key(scot, "scottish_english") == "scottish_english"


def test_check_groups_errors():
    scores = toy_scores()
    with pytest.raises(ValueError, match="No row has"):
        check_groups(scores.assign(accent_shared=None))
    one_dataset = scores[~((scores["accent_shared"] == "irish_english") & (scores["dataset"] == "openslr83"))]
    with pytest.raises(ValueError, match="no speakers in"):
        check_groups(one_dataset)
    partly = scores.copy()
    partly.loc[partly["clip_id"] == "ga1", "accent_shared"] = None
    with pytest.raises(ValueError, match="partly mapped"):
        check_groups(partly)
    several = scores.copy()
    several.loc[several["clip_id"] == "ga1", "accent_shared"] = "england_english"
    with pytest.raises(ValueError, match="several"):
        check_groups(several)


def test_validation_rows_not_counted():
    extra = pd.DataFrame(clip("globe", "scottish_english", "scottish_english", "gV", "gv1", False, True,
                              "aasist", split="validation"))
    test, _, _ = flagged_test(pd.concat([toy_scores(), extra]))
    assert "gV" not in set(test["speaker_id"])


# --- Agreement -----------------------------------------------------------------------


def test_agreement_labels():
    assert agreement(2, (1, 3), 5, (0.5, 9)) == "same_direction"
    assert agreement(-2, (-3, -1), -5, (-9, -0.5)) == "same_direction"
    assert agreement(2, (1, 3), -5, (-9, -0.5)) == "opposite"
    assert agreement(2, (1, 3), 0.1, (-1, 2)) == "inconclusive"
    assert agreement(0, (0, 0), 0, (0, 0)) == "inconclusive"


# --- Dataset comparison ----------------------------------------------------------------


def test_dataset_comparison_values():
    test, groups, _ = flagged_test()
    table = dataset_cmp.compute_table(test, groups, ["aasist"], CONFIG)
    r = row(table, codec="opus_12k", accent_shared="scottish_english")
    assert r["change_globe_pp"] == pytest.approx(75.0)
    assert r["change_openslr83_pp"] == pytest.approx(50.0)
    assert r["diff_pp"] == pytest.approx(25.0)
    assert r["n_speakers_globe"] == 2 and r["n_speakers_openslr83"] == 2
    assert r["fpr_original_globe"] == 0.0
    # GLOBE per-speaker changes are 0.5 and 1, so every draw lies in [50, 100] pp.
    assert 50 <= r["change_globe_ci_low"] <= r["change_globe_ci_high"] <= 100
    assert 0 <= r["p_value"] <= 1
    # England: GLOBE gD flagged on original -> FPR (0 + 1) / 2.
    eng = row(table, codec="opus_12k", accent_shared="england_english")
    assert eng["fpr_original_globe"] == pytest.approx(50.0)


def test_no_change_gives_zero_ci_and_inconclusive():
    test, groups, _ = flagged_test()
    table = dataset_cmp.compute_table(test, groups, ["aasist"], CONFIG)
    for _, r in table[table["codec"] == "g711"].iterrows():
        assert (r["change_globe_pp"], r["change_globe_ci_low"], r["change_globe_ci_high"]) == (0, 0, 0)
        assert r["agreement"] == "inconclusive"
        assert r["p_value"] == 1.0


def write_inputs(tmp_path, scores):
    paths = {k: tmp_path / v for k, v in (("scores", "scores.csv"), ("thresholds", "thr.csv"), ("config", "config.yaml"))}
    scores.to_csv(paths["scores"], index=False)
    pd.DataFrame({"model": ["aasist", "ssl"], "threshold": [0.0, 0.0]}).to_csv(paths["thresholds"], index=False)
    paths["config"].write_text(yaml.safe_dump(CONFIG))
    return [f"--{k}={v}" for k, v in paths.items()]


def test_dataset_single_model_keeps_other_rows_and_holm_uses_merged_table(tmp_path):
    args = write_inputs(tmp_path, toy_scores())
    out = tmp_path / "rq4_dataset.csv"
    dataset_cmp.main(["--model", "aasist", f"--out={out}", *args])
    merged = dataset_cmp.main(["--model", "ssl", f"--out={out}", *args])
    full = dataset_cmp.main([f"--out={tmp_path / 'full.csv'}", *args])
    assert len(merged) == 8  # 2 models x 2 codecs x 2 groups
    pd.testing.assert_frame_equal(merged, full)
    assert {"p_holm", "significant_holm"} <= set(pd.read_csv(out).columns)


def test_missing_threshold_raises(tmp_path):
    args = write_inputs(tmp_path, toy_scores())
    pd.DataFrame({"model": ["ssl"], "threshold": [0.0]}).to_csv(tmp_path / "thr.csv", index=False)
    with pytest.raises(ValueError, match="calibration"):
        dataset_cmp.main(["--model", "aasist", f"--out={tmp_path / 'x.csv'}", *args])
    with pytest.raises(ValueError, match="aasist"):
        detector_cmp.main([f"--out={tmp_path / 'y.csv'}", *args])


# --- Detector comparison ----------------------------------------------------------------


def test_detector_comparison_values_and_match_dataset_table():
    test, groups, _ = flagged_test()
    det = detector_cmp.compute_table(test, groups, CONFIG)
    ds = dataset_cmp.compute_table(test, groups, ["aasist", "ssl"], CONFIG)

    r = row(det, dataset="globe", codec="opus_12k", accent_shared="scottish_english")
    assert r["change_aasist_pp"] == pytest.approx(75.0) and r["change_ssl_pp"] == 0.0
    assert r["diff_pp"] == pytest.approx(-75.0)  # SSL minus AASIST
    assert r["n_speakers"] == 2
    assert -100 <= r["diff_ci_low"] <= r["diff_ci_high"] <= -50
    assert r["agreement"] == "inconclusive"  # SSL's CI is (0, 0)

    # The same change and CI appear in both tables (same functions and rng keys).
    d = row(ds, model="aasist", codec="opus_12k", accent_shared="scottish_english")
    for col in ("pp", "ci_low", "ci_high"):
        assert r[f"change_aasist_{col}"] == pytest.approx(d[f"change_globe_{col}"])


def test_detector_mismatched_clips_raise():
    scores = toy_scores()
    scores = scores[~((scores["model"] == "ssl") & (scores["clip_id"] == "ga2") & (scores["codec"] == "opus_12k"))]
    test, groups, _ = flagged_test(scores)
    with pytest.raises(ValueError, match="same"):
        detector_cmp.compute_table(test, groups, CONFIG)


def test_detector_main_writes_corrected_table(tmp_path):
    args = write_inputs(tmp_path, toy_scores())
    out = tmp_path / "rq4_detector.csv"
    table = detector_cmp.main([f"--out={out}", *args])
    assert len(table) == 8  # 2 datasets x 2 codecs x 2 groups
    saved = pd.read_csv(out)
    assert {"p_holm", "significant_holm"} <= set(saved.columns)
    assert list(saved["dataset"].unique()) == ["globe", "openslr83"]
