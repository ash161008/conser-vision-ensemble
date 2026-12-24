"""Tests that run the real command line, the way a user would."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).parent.parent
CLASSES = ["antelope_duiker", "bird", "blank", "civet_genet",
           "hog", "leopard", "monkey_prosimian", "rodent"]
IDS = [f"ZJ{i:06d}" for i in range(20)]
SCORES = {"model_0": 0.80, "model_1": 0.90, "model_2": 1.10}


@pytest.fixture
def data_dir(tmp_path):
    """Three synthetic models with scores 0.80, 0.90 and 1.10."""
    pred_dir = tmp_path / "data" / "predictions"
    pred_dir.mkdir(parents=True)
    for i, name in enumerate(SCORES):
        p = np.random.default_rng(i).dirichlet(np.ones(len(CLASSES)), len(IDS))
        pd.DataFrame(p, index=IDS, columns=CLASSES).to_csv(
            pred_dir / f"{name}.csv", index_label="id")
    pd.DataFrame(0.125, index=IDS, columns=CLASSES).to_csv(
        tmp_path / "data" / "submission_format.csv", index_label="id")
    write_scores(tmp_path / "data", SCORES)
    return tmp_path / "data"


def write_scores(data_dir, scores):
    pd.Series(scores, name="log_loss").to_csv(
        data_dir / "model_scores.csv", index_label="model")


def run_cli(data_dir, *args):
    """Run run.py. Returns (completed process, output DataFrame or None)."""
    out = data_dir.parent / "out" / "sub.csv"
    out.unlink(missing_ok=True)
    proc = subprocess.run(
        [sys.executable, str(REPO / "run.py"), "--data-dir", str(data_dir),
         "--out", str(out), *args],
        capture_output=True, text=True)
    return proc, pd.read_csv(out, index_col="id") if out.exists() else None


# --- --power and --prune-at ------------------------------------------------

def test_power_flag_changes_the_blend(data_dir):
    _, equal = run_cli(data_dir, "--strategy", "weighted", "--power", "0")
    _, steep = run_cli(data_dir, "--strategy", "weighted", "--power", "8")
    _, simple = run_cli(data_dir, "--strategy", "simple_average")
    np.testing.assert_allclose(equal, simple, atol=1e-12)
    assert np.abs(steep - equal).values.max() > 1e-3


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
@pytest.mark.parametrize("strategy", ["simple_average", "geometric_pruned"])
def test_bad_power_is_rejected(data_dir, strategy, value):
    proc, out = run_cli(data_dir, "--strategy", strategy, f"--power={value}")
    assert proc.returncode != 0
    assert "--power: must be a finite number, 0 or higher" in proc.stderr
    assert out is None


def test_prune_at_flag_changes_the_members(data_dir):
    default, _ = run_cli(data_dir)
    loose, _ = run_cli(data_dir, "--prune-at", "2.0")
    strict, _ = run_cli(data_dir, "--prune-at", "0.85")
    assert "members: 2" in default.stderr
    assert "members: 3" in loose.stderr
    assert "members: 1" in strict.stderr


# --- missing scores --------------------------------------------------------

@pytest.mark.parametrize(
    "strategy", ["weighted", "weighted_pruned", "geometric", "geometric_pruned"])
def test_scored_strategies_fail_without_a_scores_file(data_dir, strategy):
    (data_dir / "model_scores.csv").unlink()
    proc, out = run_cli(data_dir, "--strategy", strategy)
    assert proc.returncode != 0
    assert f"{strategy} needs model_scores.csv" in proc.stderr
    assert out is None


def test_simple_average_works_without_a_scores_file(data_dir):
    (data_dir / "model_scores.csv").unlink()
    proc, out = run_cli(data_dir, "--strategy", "simple_average")
    assert proc.returncode == 0
    assert out.shape == (len(IDS), len(CLASSES))


def test_loaded_model_without_a_score_is_an_error(data_dir):
    write_scores(data_dir, {"model_0": 0.80, "model_1": 0.90})
    proc, out = run_cli(data_dir)
    assert proc.returncode != 0
    assert "no score for" in proc.stderr and "model_2" in proc.stderr
    assert out is None


def test_blank_score_is_an_error(data_dir):
    write_scores(data_dir, {**SCORES, "model_2": None})
    proc, out = run_cli(data_dir)
    assert proc.returncode != 0
    assert "no score for" in proc.stderr and "model_2" in proc.stderr
    assert out is None


def test_extra_score_rows_are_ignored(data_dir):
    _, expected = run_cli(data_dir)
    write_scores(data_dir, {**SCORES, "not_loaded": 0.10})
    proc, out = run_cli(data_dir)
    assert proc.returncode == 0
    pd.testing.assert_frame_equal(out, expected)


# --- --strategy all --------------------------------------------------------

def test_strategy_all_succeeds_when_every_strategy_does(data_dir):
    proc, _ = run_cli(data_dir, "--strategy", "all")
    assert proc.returncode == 0
    assert len(list((data_dir.parent / "out").glob("submission_*.csv"))) == 5


def test_strategy_all_fails_if_any_strategy_fails(data_dir):
    """--prune-at 0.1 removes every model, so only the pruned strategies fail."""
    proc, _ = run_cli(data_dir, "--strategy", "all", "--prune-at", "0.1")
    assert proc.returncode != 0
    assert "2 of 5 strategies failed" in proc.stderr
    assert len(list((data_dir.parent / "out").glob("submission_*.csv"))) == 3


# --- --models --------------------------------------------------------------

def test_models_flag_loads_only_matching_files(data_dir):
    proc, out = run_cli(data_dir, "--models", "model_[01]", "--prune-at", "2.0")
    (data_dir / "predictions" / "model_2.csv").unlink()
    _, expected = run_cli(data_dir, "--prune-at", "2.0")
    assert "members: 2" in proc.stderr
    pd.testing.assert_frame_equal(out, expected)


def test_models_flag_accepts_the_csv_suffix(data_dir):
    proc, _ = run_cli(data_dir, "--models", "*_0.csv")
    assert "members: 1" in proc.stderr


def test_models_flag_ignores_files_it_did_not_choose(data_dir):
    (data_dir / "predictions" / "broken.csv").write_text("not,a,prediction\n1,2\n")
    proc, _ = run_cli(data_dir, "--models", "model_*")
    assert proc.returncode == 0, proc.stderr


def test_models_flag_fails_if_nothing_matches(data_dir):
    proc, out = run_cli(data_dir, "--models", "dinov2_*")
    assert proc.returncode != 0
    assert "no prediction CSVs matching 'dinov2_*'" in proc.stderr
    assert out is None


# --- --temperature ---------------------------------------------------------

def test_temperature_rescales_the_final_blend(data_dir):
    _, plain = run_cli(data_dir)
    _, sharp = run_cli(data_dir, "--temperature", "0.8")
    expected = plain ** (1 / 0.8)       # the same as softmax(log(p) / T)
    expected = expected.div(expected.sum(axis=1), axis=0)
    np.testing.assert_allclose(sharp, expected, rtol=0, atol=1e-12)
    assert np.abs(sharp - plain).values.max() > 1e-3


def test_temperature_defaults_to_no_change(data_dir):
    out = data_dir.parent / "out" / "sub.csv"
    run_cli(data_dir)
    default = out.read_bytes()
    run_cli(data_dir, "--temperature", "1.0")
    assert out.read_bytes() == default


def test_very_low_temperature_still_gives_valid_output(data_dir):
    proc, out = run_cli(data_dir, "--temperature", "0.001")
    assert proc.returncode == 0, proc.stderr
    assert "nan" not in proc.stderr and "Warning" not in proc.stderr
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_bad_temperature_is_rejected(data_dir, value):
    proc, out = run_cli(data_dir, f"--temperature={value}")
    assert proc.returncode != 0
    assert "--temperature: must be a finite number above 0" in proc.stderr
    assert out is None
