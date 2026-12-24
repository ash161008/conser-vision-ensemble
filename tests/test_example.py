"""The committed synthetic example must run through the real command line."""

import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).parent.parent
EXAMPLE = REPO / "examples" / "synthetic"


def test_synthetic_example_runs(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(REPO / "run.py"), "--data-dir", str(EXAMPLE),
         "--strategy", "all", "--out", str(tmp_path / "sub.csv")],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "dropped 1: ['model_c_fold0_preds']" in proc.stderr
    written = sorted(tmp_path.glob("submission_*.csv"))
    assert len(written) == 5
    fmt = pd.read_csv(EXAMPLE / "submission_format.csv", index_col="id")
    for path in written:
        out = pd.read_csv(path, index_col="id")
        assert out.index.equals(fmt.index) and list(out.columns) == list(fmt.columns)


def test_geometric_pruned_row_matches_a_hand_calculation(tmp_path):
    """EXAMPLE00, worked out here without using anything from src/.

    model_c (1.10) is pruned. The weights are 1/0.80^2 for model_a and 1/0.90^2
    for model_b, scaled to sum to 1: 81/145 and 64/145. Each class is then
    a^(81/145) * b^(64/145), and the row is divided by its sum. No value in
    this row is small enough to be clipped.
    """
    a = [0.1275, 0.1913, 0.0037, 0.0004, 0.1032, 0.3058, 0.1264, 0.1417]
    b = [0.0240, 0.0491, 0.0951, 0.0092, 0.1128, 0.2746, 0.0825, 0.3527]
    raw = [x ** (81 / 145) * y ** (64 / 145) for x, y in zip(a, b)]
    expected = [r / math.fsum(raw) for r in raw]

    out = tmp_path / "sub.csv"
    proc = subprocess.run(
        [sys.executable, str(REPO / "run.py"), "--data-dir", str(EXAMPLE),
         "--strategy", "geometric_pruned", "--out", str(out)],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    row = pd.read_csv(out, index_col="id").loc["EXAMPLE00"]
    assert row.tolist() == pytest.approx(expected, rel=0, abs=1e-12)
