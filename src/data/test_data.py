"""Checks on made-up clips and on accent_map.csv. Run with: pytest src/data"""

import copy

import numpy as np
import pandas as pd
import pytest

from src.data import make_manifest as mm
from src.evaluation import load_config


def fake_clips(dataset, speakers):
    """speakers: {speaker: (label, number of clips)}"""
    rows = [(f"{dataset}_{s}_{i}", dataset, f"{dataset}_{s}", label, f"{dataset}/{s}/{i}", "")
            for s, (label, n) in speakers.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["clip_id", "dataset", "speaker_id", "accent_raw", "source_path", "gender"])


MAP = pd.DataFrame([("globe", "US", "us_english", ""), ("globe", "England", "england_english", "england_english"),
                    ("globe", "??", "", ""), ("openslr83", "southern_english", "southern_england_english", "england_english")],
                   columns=["dataset", "accent_raw", "accent", "accent_shared"])


@pytest.fixture
def clips():
    globe = fake_clips("globe", {**{f"us{i}": ("US", 7) for i in range(50)}, "one": ("England", 1), "odd": ("??", 5), "blank": ("", 5)})
    globe.loc[globe["speaker_id"] == "globe_one", "accent_raw"] = "England"
    mixed = fake_clips("globe", {"mixed": ("US", 4)})
    mixed.loc[0, "accent_raw"] = "England"
    return [pd.concat([globe, mixed], ignore_index=True), fake_clips("openslr83", {"s1": ("southern_english", 30)})]


def build(clips, length=lambda path: 4.0, raw=False):
    config = copy.deepcopy(load_config())
    config["include_common_voice"] = raw
    return mm.build(config, clips, MAP, measure=length)


def test_sampling_split_and_drops(clips):
    m = build(clips)
    assert set(m["speaker_id"]) == {*(f"globe_us{i}" for i in range(50)), "globe_one", "openslr83_s1"}
    assert m.groupby("speaker_id").size().loc[["globe_us0", "globe_one", "openslr83_s1"]].tolist() == [5, 1, 5]
    validation = m[m["split"] == "validation"]
    assert validation["speaker_id"].nunique() == 10   # 20% of 50
    assert set(validation["accent"]) == {"us_english"} and set(validation["dataset"]) == {"globe"}
    assert m.groupby("speaker_id")["split"].nunique().max() == 1
    assert m["clip_id"].is_unique and list(m.columns) == mm.COLUMNS


def test_common_voice_only_adds_rows(clips):
    without, m = build(clips), build(clips, raw=True)
    assert set(without["dataset"]) == {"globe", "openslr83"}
    pd.testing.assert_frame_equal(without, m[m["dataset"] != "common_voice"].reset_index(drop=True))


def test_common_voice_mirrors_globe_without_validation_speakers(clips):
    m = build(clips, raw=True)
    globe, raw = m[(m["dataset"] == "globe") & (m["split"] == "test")], m[m["dataset"] == "common_voice"]
    assert set(raw["split"]) == {"test"} and len(raw)
    same = lambda d, prefix: set(zip(d["clip_id"].str.removeprefix(prefix), d["speaker_id"].str.removeprefix(prefix), d["accent"]))
    assert same(globe, "globe_") == same(raw, "common_voice_")


def test_switching_the_validation_dataset_keeps_the_same_people(clips):
    config = copy.deepcopy(load_config())
    config["include_common_voice"] = True
    people = {}
    for name in ("globe", "common_voice"):
        config["split"]["validation_dataset"] = name
        m = mm.build(config, clips, MAP, measure=lambda path: 4.0)
        validation = m[m["split"] == "validation"]
        assert set(validation["dataset"]) == {name}
        people[name] = set(validation["speaker_id"].str.removeprefix(name + "_"))
        others = m.loc[m["split"] == "test", "speaker_id"].str.replace(r"^(globe|common_voice)_", "", regex=True)
        assert not people[name] & set(others)
    assert people["globe"] == people["common_voice"]


def test_same_result_whatever_the_input_order(clips):
    shuffled = [c.sample(frac=1, random_state=3) for c in clips]
    pd.testing.assert_frame_equal(build(clips), build(shuffled))


def test_short_and_unreadable_clips_are_replaced(clips):
    lengths = lambda path: 1.0 if path.endswith("/0") else np.nan if path.endswith("/1") else 4.0
    m = build(clips, lengths)
    assert (m[m["accent"] == "us_english"].groupby("speaker_id").size() == 5).all()   # 7 clips, 2 unusable
    assert "globe_one" not in set(m["speaker_id"]) and (m["duration_s"] == 4.0).all()


def test_unlisted_label_is_an_error(clips):
    clips[0].loc[0, "accent_raw"] = "new label"
    with pytest.raises(ValueError, match="accent_map"):
        build(clips)


def test_openslr83_speaker_needs_the_dialect_code():
    names = ["wef_12484_01482829612", "som_12484_00000000001"]
    assert len({mm.SLR83_NAME.match(n).groups()[:2] for n in names}) == 2
    assert mm.SLR83_NAME.match("wef_12484") is None


def test_accent_map():
    table, config = mm.load_accent_map(), load_config()
    used = table[table["accent"] != ""]
    shared = used[used["accent_shared"] != ""].groupby("accent_shared")["dataset"].nunique()
    assert (shared == 2).all()   # a shared group must exist in both datasets
    assert (used.groupby(["dataset", "accent"])["accent_shared"].nunique() == 1).all()
    assert config["split"]["validation_accent"] in set(used.loc[used["dataset"] == "globe", "accent"])   # Common Voice shares GLOBE's map
    assert set(table.loc[table["dataset"] == "openslr83", "accent_raw"]) == {n.rsplit("_", 1)[0] for n in mm.SLR83_ZIPS}
