"""The committed synthetic example must run through the real command line."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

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
