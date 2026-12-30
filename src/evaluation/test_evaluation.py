"""Checks on toy data with answers worked out by hand. Run from the repo root: pytest src/evaluation"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    add_corrections,
    bootstrap_mean,
    bootstrap_p,
    calibrate_threshold,
    ci,
    flag_clips,
    fpr_change,
    replace_rows,
    rng_for,
    select_models,
    speaker_changes,
    speaker_flip_rates,
    speaker_rates,
    speaker_weighted_fpr,
)


# --- The six checks from README.md ---------------------------------------------------


def test_1_speaker_weighting():
    # Speaker A: 4 clips, all flagged. Speaker B: 1 clip, not flagged.
    df = pd.DataFrame({"speaker_id": ["A"] * 4 + ["B"], "flagged": [True] * 4 + [False]})
    assert speaker_weighted_fpr(df) == pytest.approx(0.5)  # not 0.8


def test_2_threshold():
    # 20 speakers, one clip each, scores 1..20, target 5% -> flag only the top clip.
    scores = np.arange(1, 21)
    speakers = [f"s{i}" for i in range(20)]
    assert calibrate_threshold(scores, speakers, 0.05) == 20


def test_3_bootstrap_no_variation():
    draws = bootstrap_mean(np.full(30, 0.1), 1000, rng_for(42, "x"))
    assert np.allclose(draws, 0.1)
    low, high = ci(draws)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)


def test_4_p_value():
    assert bootstrap_p(np.linspace(0.01, 1, 1000)) == 0.0
    centred = np.random.default_rng(0).normal(0, 1, 10_000)
    assert bootstrap_p(centred) > 0.9


def test_5_reproducibility():
    values = np.random.default_rng(1).random(50)
    a = bootstrap_mean(values, 200, rng_for(42, "globe", "aasist", "g711", "scottish"))
    b = bootstrap_mean(values, 200, rng_for(42, "globe", "aasist", "g711", "scottish"))
    c = bootstrap_mean(values, 200, rng_for(42, "globe", "aasist", "g711", "irish"))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_6_corrections():
    table = pd.DataFrame({"p_value": [0.01, 0.02, 0.04]})
    out = add_corrections(table)
    assert out["p_holm"].tolist() == pytest.approx([0.03, 0.04, 0.04])
    assert out["significant_holm"].tolist() == [True, True, True]


# --- Extra checks on edge cases -----------------------------------------------------


def test_rng_is_stable_across_runs():
    # Pinned value: fails if the seeding changes (e.g. someone switches to Python's hash(),
    # which differs between runs), since that would silently change every CI and p-value.
    assert rng_for(42, "globe", "aasist", "g711", "scottish").integers(0, 10**9) == 540013524


def test_threshold_speaker_weighting_and_ties():
    # A: scores 10,10 (weight 1/4 each), B: score 5 (weight 1/2). Target 0.5:
    # t=10 -> FPR 0.5 (both A clips, tied) -> allowed; t=5 -> 1.0. Threshold 10.
    assert calibrate_threshold([10, 10, 5], ["A", "A", "B"], 0.5) == 10
    # Target 0.4: t=10 gives 0.5 > 0.4, so nothing qualifies -> flags nothing, with a warning.
    with pytest.warns(UserWarning):
        t = calibrate_threshold([10, 10, 5], ["A", "A", "B"], 0.4)
    assert t > 10


def test_threshold_achieves_target_on_random_data():
    rng = np.random.default_rng(3)
    speakers = np.repeat([f"s{i}" for i in range(200)], rng.integers(1, 6, 200))
    scores = rng.normal(size=speakers.size)
    t = calibrate_threshold(scores, speakers, 0.05)
    df = pd.DataFrame({"speaker_id": speakers, "flagged": scores >= t})
    fpr = speaker_weighted_fpr(df)
    assert 0.04 <= fpr <= 0.05 + 1e-9


def test_flag_clips_and_rates():
    scores = pd.DataFrame(
        {
            "speaker_id": ["A", "A", "B"],
            "model": ["aasist"] * 3,
            "codec": ["original"] * 3,
            "score": [2.0, 0.5, 1.0],
        }
    )
    flagged = flag_clips(scores, {"aasist": 1.0})
    assert flagged["flagged"].tolist() == [True, False, True]  # score >= threshold
    assert speaker_rates(flagged).to_dict() == {"A": 0.5, "B": 1.0}
    with pytest.raises(ValueError):
        flag_clips(scores, {"ssl": 1.0})


def test_rates_refuse_mixed_codecs():
    df = pd.DataFrame({"speaker_id": ["A", "A"], "codec": ["original", "g711"], "flagged": [True, False]})
    with pytest.raises(ValueError):
        speaker_rates(df)


def test_speaker_changes():
    df = pd.DataFrame(
        {
            "speaker_id": ["A", "A", "A", "A", "B", "B"],
            "clip_id": ["a1", "a2", "a1", "a2", "b1", "b1"],
            "model": ["aasist"] * 6,
            "codec": ["original", "original", "g711", "g711", "original", "g711"],
            "flagged": [False, False, True, False, False, True],
        }
    )
    changes = speaker_changes(df, "g711")
    assert changes.to_dict() == {"A": 0.5, "B": 1.0}
    assert fpr_change(df, "g711") == pytest.approx(0.75)
    # Paired bootstrap of the changes is centred on the change.
    draws = bootstrap_mean(changes, 500, rng_for(42, "t"))
    assert draws.min() >= 0.5 and draws.max() <= 1.0
    # Speaker B's compressed clip is missing -> versions don't contain the same clips.
    with pytest.raises(ValueError):
        speaker_changes(df.drop(index=5), "g711")
    # No compressed rows at all.
    with pytest.raises(ValueError):
        speaker_changes(df[df["codec"] == "original"], "g711")


def flip_example():
    """The worked example from experiments/rq3_clip_flips/README.md."""
    clips = {"A": ["a1", "a2", "a3", "a4"], "B": ["b1"], "C": ["c1"]}
    flagged_original = {"a4", "c1"}
    flagged_compressed = {"a1", "b1", "c1"}
    rows = []
    for speaker, ids in clips.items():
        for clip in ids:
            rows.append(dict(speaker_id=speaker, clip_id=clip, model="aasist", codec="original",
                             flagged=clip in flagged_original))
            rows.append(dict(speaker_id=speaker, clip_id=clip, model="aasist", codec="g711",
                             flagged=clip in flagged_compressed))
    return pd.DataFrame(rows)


def test_speaker_flip_rates():
    df = flip_example()
    rates = speaker_flip_rates(df, "g711")
    assert list(rates.index) == ["A", "B"]  # C has no accepted clips: left out, not 0
    assert rates["A"] == pytest.approx(1 / 3) and rates["B"] == pytest.approx(1.0)
    assert rates.mean() == pytest.approx(2 / 3)
    # Newly flagged minus newly accepted, over all three speakers, equals fpr_change.
    newly_flagged = (1 / 4 + 1 + 0) / 3
    newly_accepted = (1 / 4 + 0 + 0) / 3
    assert newly_flagged == pytest.approx(0.41667, abs=1e-5) and newly_accepted == pytest.approx(0.08333, abs=1e-5)
    assert fpr_change(df, "g711") == pytest.approx(newly_flagged - newly_accepted)


def test_speaker_flip_rates_refuses_mismatched_clips():
    df = flip_example()
    missing = df[~((df["clip_id"] == "a2") & (df["codec"] == "g711"))]
    with pytest.raises(ValueError, match="same clips"):
        speaker_flip_rates(missing, "g711")
    with pytest.raises(ValueError, match="more than once"):
        speaker_flip_rates(pd.concat([df, df.head(1)]), "g711")
    with pytest.raises(ValueError, match="no 'g711'"):
        speaker_flip_rates(df[df["codec"] == "original"], "g711")


def test_corrections_skip_reference_rows():
    table = pd.DataFrame({"accent": ["us", "a", "b"], "p_value": [np.nan, 0.01, 0.5]})
    out = add_corrections(table)
    assert np.isnan(out.loc[0, "p_holm"])
    assert pd.isna(out.loc[0, "significant_holm"])
    assert out.loc[1, "p_holm"] == pytest.approx(0.02)  # 0.01 x m with m = 2, not 3


def test_select_models():
    config = {"models": ["aasist", "ssl"]}
    assert select_models("all", config) == ["aasist", "ssl"]
    assert select_models(None, config) == ["aasist", "ssl"]
    assert select_models("ssl", config) == ["ssl"]
    with pytest.raises(ValueError):
        select_models("whisper", config)


def test_replace_rows(tmp_path):
    path = tmp_path / "table.csv"
    replace_rows(path, pd.DataFrame({"model": ["aasist", "ssl"], "x": [1, 2]}), {"model": ["aasist", "ssl"]})
    merged = replace_rows(path, pd.DataFrame({"model": ["ssl"], "x": [9]}), {"model": ["ssl"]})
    assert merged.set_index("model")["x"].to_dict() == {"aasist": 1, "ssl": 9}
    assert pd.read_csv(path).shape == (2, 2)
    with pytest.raises(ValueError):  # new rows outside the key would duplicate rows
        replace_rows(path, pd.DataFrame({"model": ["aasist"], "x": [0]}), {"model": ["ssl"]})


# --- groups ---------------------------------------------------------------

def test_reportable_groups_counts_speakers_per_dataset():
    from src.evaluation import reportable_groups

    df = pd.DataFrame({
        "dataset": ["globe"] * 3 + ["openslr83"] * 3,
        "accent": ["scottish"] * 6,
        "speaker_id": ["a", "b", "b", "c", "c", "c"],  # 2 speakers in GLOBE, 1 (with 3 clips) in OpenSLR 83
    })
    kept, dropped = reportable_groups(df, 2)
    assert set(kept["dataset"]) == {"globe"} and len(kept) == 3
    assert dropped == {("openslr83", "scottish"): 1}


def test_reference_accents_needs_a_reportable_reference():
    from src.evaluation import reference_accents

    config = {"reporting": {"reference_accent": {"globe": "us"}}}
    df = pd.DataFrame({"dataset": ["globe"], "accent": ["us"]})
    assert reference_accents(df, config) == {"globe": "us"}
    with pytest.raises(ValueError, match="no reportable speakers"):
        reference_accents(df.assign(accent="scottish"), config)
    with pytest.raises(ValueError, match="No reporting.reference_accent"):
        reference_accents(df.assign(dataset="openslr83"), config)
