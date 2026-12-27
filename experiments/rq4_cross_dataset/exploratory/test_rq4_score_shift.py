"""Checks for the exploratory RQ4 score-shift analysis, on toy data with hand-worked answers.

Run from the repo root: pytest experiments/rq4_cross_dataset/exploratory
"""

import numpy as np
import pandas as pd
import pytest

from rq4_score_shift import (
    ANALYSIS_LABEL,
    clip_score_shifts,
    compute_shift_table,
    eligible_groups,
    group_key,
    main,
    speaker_shifts,
)

CONFIG = {
    "seed": 42,
    "models": ["aasist", "ssl"],
    "reporting": {"min_speakers": 2},
    "bootstrap": {"n_samples": 200, "ci": 0.95},
}


def rows(dataset, accent, shared, speaker, clip, original, shifts, model="aasist", split="test"):
    """One clip's three versions: original score, plus original + shift for each codec."""
    out = [dict(clip_id=clip, speaker_id=speaker, accent=accent, accent_shared=shared, dataset=dataset,
                split=split, codec="original", model=model, score=original)]
    for codec, shift in zip(("opus_12k", "g711"), shifts):
        out.append({**out[0], "codec": codec, "score": original + shift})
    return out


def toy_scores(model="aasist"):
    """Scottish English in both datasets, 2 speakers each; Irish with 1 OpenSLR speaker.

    GLOBE scottish: speaker gA has two clips with opus shifts 1 and 3 (mean 2),
    speaker gB one clip with opus shift 10. Speaker-weighted shift = (2 + 10) / 2 = 6
    (a clip-weighted mean would give 14 / 3). OpenSLR scottish: shifts 1 and 1 -> 1.
    """
    r = []
    r += rows("globe", "scottish_english", "scottish_english", "gA", "g1", 0.0, (1, 0), model)
    r += rows("globe", "scottish_english", "scottish_english", "gA", "g2", 5.0, (3, 0), model)
    r += rows("globe", "scottish_english", "scottish_english", "gB", "g3", -2.0, (10, 0), model)
    r += rows("openslr83", "scottish_english", "scottish_english", "oA", "o1", 1.0, (1, 0), model)
    r += rows("openslr83", "scottish_english", "scottish_english", "oB", "o2", 1.0, (1, 0), model)
    r += rows("globe", "irish_english", "irish_english", "gC", "g4", 0.0, (2, 0), model)
    r += rows("globe", "irish_english", "irish_english", "gD", "g5", 0.0, (2, 0), model)
    r += rows("openslr83", "irish_english", "irish_english", "oC", "o3", 0.0, (2, 0), model)
    return pd.DataFrame(r)


def test_clip_shift_is_compressed_minus_original():
    shifts = clip_score_shifts(toy_scores(), "opus_12k").set_index("clip_id")["shift"]
    assert shifts["g1"] == 1 and shifts["g2"] == 3 and shifts["g3"] == 10


def test_speakers_weighted_equally():
    shifts = clip_score_shifts(toy_scores(), "opus_12k")
    group = shifts[(shifts["dataset"] == "globe") & (shifts["accent_shared"] == "scottish_english")]
    per_speaker = speaker_shifts(group)
    assert per_speaker.to_dict() == {"gA": 2.0, "gB": 10.0}
    assert per_speaker.mean() == pytest.approx(6.0)  # not 14/3


def test_table_values_and_difference():
    table, _ = compute_shift_table(toy_scores(), ["aasist"], CONFIG)
    row = table[(table["codec"] == "opus_12k") & (table["accent_shared"] == "scottish_english")].iloc[0]
    assert row["shift_globe"] == pytest.approx(6.0)
    assert row["shift_openslr83"] == pytest.approx(1.0)
    assert row["diff_globe_minus_openslr83"] == pytest.approx(5.0)
    # OpenSLR speakers both shift by exactly 1, so every draw is 1 and the CI is (1, 1).
    assert row["shift_openslr83_ci_low"] == pytest.approx(1.0) and row["shift_openslr83_ci_high"] == pytest.approx(1.0)
    # GLOBE draws lie between the two speakers' values, so the difference CI lies in [2-1, 10-1].
    assert 1.0 <= row["diff_ci_low"] <= row["diff_ci_high"] <= 9.0
    assert row["n_speakers_globe"] == 2 and row["n_clips_globe"] == 3
    assert row["analysis"] == ANALYSIS_LABEL


def test_no_shift_gives_zero():
    table, _ = compute_shift_table(toy_scores(), ["aasist"], CONFIG)
    g711 = table[table["codec"] == "g711"]
    assert np.allclose(g711[["shift_globe", "shift_openslr83", "diff_ci_low", "diff_ci_high"]], 0.0)


def test_small_groups_left_out():
    # Irish has 1 OpenSLR speaker, below min_speakers = 2, so only Scottish is kept.
    test = toy_scores()
    kept, dropped = eligible_groups(test[test["codec"] == "original"], 2)
    assert kept == ["scottish_english"]
    assert dropped == {"irish_english": {"globe": 2, "openslr83": 1}}
    table, _ = compute_shift_table(test, ["aasist"], CONFIG)
    assert set(table["accent_shared"]) == {"scottish_english"}


def test_validation_speakers_excluded():
    scores = pd.concat([
        toy_scores(),
        pd.DataFrame(rows("globe", "scottish_english", "scottish_english", "gV", "gv1", 0.0, (100, 0), split="validation")),
    ])
    table, _ = compute_shift_table(scores, ["aasist"], CONFIG)
    row = table[(table["codec"] == "opus_12k")].iloc[0]
    assert row["shift_globe"] == pytest.approx(6.0) and row["n_speakers_globe"] == 2


def test_missing_version_raises():
    scores = toy_scores()
    scores = scores[~((scores["clip_id"] == "g1") & (scores["codec"] == "opus_12k"))]
    with pytest.raises(ValueError, match="lack an original"):
        clip_score_shifts(scores, "opus_12k")


def test_duplicate_rows_raise():
    scores = toy_scores()
    with pytest.raises(ValueError, match="duplicate"):
        clip_score_shifts(pd.concat([scores, scores.head(1)]), "opus_12k")


def test_group_key_rule():
    single = pd.DataFrame({"accent": ["scottish_english"] * 2})
    merged = pd.DataFrame({"accent": ["southern_england_english", "northern_england_english"]})
    assert group_key(single, "scottish_english") == "scottish_english"
    assert group_key(merged, "england_english") == "england_english"


def test_reproducible():
    a, _ = compute_shift_table(toy_scores(), ["aasist"], CONFIG)
    b, _ = compute_shift_table(toy_scores(), ["aasist"], CONFIG)
    pd.testing.assert_frame_equal(a, b)


def test_main_single_model_keeps_other_rows(tmp_path):
    scores = pd.concat([toy_scores("aasist"), toy_scores("ssl")])
    scores_path, out = tmp_path / "scores.csv", tmp_path / "shift.csv"
    scores.to_csv(scores_path, index=False)
    config_path = tmp_path / "config.yaml"
    import yaml
    config_path.write_text(yaml.safe_dump(CONFIG))

    main(["--scores", str(scores_path), "--out", str(out), "--config", str(config_path)])
    merged = main(["--model", "ssl", "--scores", str(scores_path), "--out", str(out), "--config", str(config_path)])
    assert set(merged["model"]) == {"aasist", "ssl"}
    assert len(merged) == 4  # 2 models x 2 codecs x 1 group
