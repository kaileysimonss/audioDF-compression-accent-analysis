"""Checks that the RQ4 figure is drawn from the dataset comparison table.

Run from the repo root: pytest experiments/rq4_cross_dataset
"""

import pytest

import rq4_dataset_comparison as dataset_cmp
from rq4_plot import main
from test_rq4_comparisons import toy_scores, write_inputs


def test_plot_all_and_one_model(tmp_path):
    args = write_inputs(tmp_path, toy_scores())
    table = tmp_path / "rq4_dataset.csv"
    dataset_cmp.main([f"--out={table}", *args])
    config = next(a for a in args if a.startswith("--config="))

    out = main([f"--table={table}", f"--out={tmp_path / 'all.png'}", config])
    assert out.exists() and out.stat().st_size > 0
    one = main(["--model", "ssl", f"--table={table}", f"--out={tmp_path / 'ssl.png'}", config])
    assert one.exists()


def test_plot_missing_model_raises(tmp_path):
    args = write_inputs(tmp_path, toy_scores())
    table = tmp_path / "rq4_dataset.csv"
    dataset_cmp.main(["--model", "aasist", f"--out={table}", *args])
    config = next(a for a in args if a.startswith("--config="))
    with pytest.raises(ValueError, match="ssl"):
        main(["--model", "ssl", f"--table={table}", f"--out={tmp_path / 'x.png'}", config])
