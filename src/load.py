"""Load per-fold prediction CSVs and align them to the submission format.

The alignment step is the important one. Fold CSVs are written by separate
training runs and are not guaranteed to share a row order or column order. If
they were stacked by position, model A's `bird` column could be averaged with
model B's `blank` column and the blend would be silently wrong - it would still
produce a valid-looking submission.

Reindexing every fold onto submission_format's index and columns forces a join
on image id and species name. Any id present in one file but not another
becomes NaN, which the guard below turns into a hard failure rather than a
quietly corrupt blend.
"""

import csv
import logging
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Fold CSVs hold float32 values, so rows sum to 1 only to about 2e-7.
ROW_SUM_TOL = 1e-6


def load_submission_format(path: Path) -> pd.DataFrame:
    """Read submission_format.csv - the canonical row and column order."""
    if not path.exists():
        raise FileNotFoundError(
            f"submission_format.csv not found at {path}. "
            "Set CONSER_DATA_DIR or pass --data-dir."
        )
    fmt = pd.read_csv(path)
    if "id" not in fmt.columns:
        raise ValueError(f"{path.name} has no id column")
    blank = int(fmt["id"].isna().sum())
    if blank:
        raise ValueError(f"{path.name} has {blank} row(s) with no id")
    fmt = fmt.set_index("id")
    duplicated = fmt.index[fmt.index.duplicated()]
    if len(duplicated):
        raise ValueError(
            f"{path.name} has duplicate ids such as {duplicated[:5].tolist()}")
    logger.info(
        "submission format: %d rows x %d classes", len(fmt), fmt.shape[1]
    )
    return fmt


def _check_field_counts(path: Path) -> None:
    """Raise if any row has more or fewer fields than the header.

    pandas accepts some of these: if every row has one extra field, it takes
    the first as the index and carries on.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            header = next(reader, [])
            for row in reader:
                if row and len(row) != len(header):
                    raise ValueError(
                        f"{path.name}, line {reader.line_num}: {len(row)} fields, "
                        f"but the header has {len(header)}"
                    )
        except csv.Error as e:
            raise ValueError(f"{path.name}, line {reader.line_num}: {e}") from e


def _check_values(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Raise if any row is not a valid probability distribution."""
    values = df.apply(pd.to_numeric, errors="coerce")
    checks = [
        ("NaN or infinite values", ~np.isfinite(values).all(axis=1)),
        ("values outside [0, 1]", ((values < 0) | (values > 1)).any(axis=1)),
        ("probabilities that do not sum to 1",
         (values.sum(axis=1) - 1).abs() > ROW_SUM_TOL),
    ]
    for problem, bad in checks:
        if bad.any():
            raise ValueError(
                f"{name}: {problem} in {int(bad.sum())} row(s), "
                f"ids such as {df.index[bad][:5].tolist()}"
            )
    return values


def load_preds(pred_dir: Path, submission_format: pd.DataFrame,
               pattern: str = "*") -> dict:
    """Load the prediction CSVs in `pred_dir`, aligned to the submission format.

    `pattern` is a wildcard matched against each filename, with or without .csv.

    Returns {model_name: ndarray of shape (n_images, n_classes)} where model_name
    is the filename stem.
    """
    if not pred_dir.exists():
        raise FileNotFoundError(f"predictions directory not found: {pred_dir}")

    files = sorted(pred_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no prediction CSVs found in {pred_dir}")

    files = [f for f in files
             if fnmatchcase(f.name, pattern) or fnmatchcase(f.stem, pattern)]
    if not files:
        raise FileNotFoundError(
            f"no prediction CSVs matching {pattern!r} in {pred_dir}")

    index, columns = submission_format.index, submission_format.columns
    preds = {}

    for fp in files:
        _check_field_counts(fp)
        df = pd.read_csv(fp)
        if "id" not in df.columns:
            raise ValueError(f"{fp.name} has no id column")
        df = df.set_index("id")

        missing_cols = set(columns) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"{fp.name} is missing expected class columns: {sorted(missing_cols)}"
            )

        extra_cols = set(df.columns) - set(columns)
        if extra_cols:
            raise ValueError(f"{fp.name} has unexpected columns: {sorted(extra_cols)}")

        duplicated = df.index[df.index.duplicated()]
        if len(duplicated):
            raise ValueError(
                f"{fp.name} has duplicate ids such as {duplicated[:5].tolist()}")

        extra_ids = df.index.difference(index)
        if len(extra_ids):
            raise ValueError(
                f"{fp.name} has ids not in the submission format, such as "
                f"{extra_ids[:5].tolist()}"
            )

        df = _check_values(df, fp.name)
        aligned = df.reindex(index=index, columns=columns)

        n_nan = int(aligned.isna().sum().sum())
        if n_nan:
            missing_ids = aligned.index[aligned.isna().any(axis=1)][:5].tolist()
            raise ValueError(
                f"{fp.name}: {n_nan} NaN cells after aligning to the submission "
                f"format - the file is missing rows for ids such as {missing_ids}. "
                "Blending would silently corrupt these rows."
            )

        preds[fp.stem] = aligned.values.astype(np.float64)
        logger.info("loaded %-32s %s", fp.name, aligned.shape)

    logger.info("loaded %d fold predictions", len(preds))
    return preds


def load_scores(path: Path, model_names) -> pd.Series:
    """Per-model validation log-loss, used for weighting and pruning.

    Returns None if the file does not exist; only simple_average can run then.
    Raises if a loaded model has no score, more than one, or one that is not a
    positive, finite number. Rows for other models are ignored, whatever they hold.
    """
    if not path.exists():
        logger.warning(
            "no model_scores.csv at %s - only simple_average can run", path)
        return None

    model_names = list(model_names)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("model") in model_names]

    scored = [r["model"] for r in rows if (r.get("log_loss") or "").strip()]
    unscored = [m for m in model_names if m not in scored]
    if unscored:
        raise ValueError(
            f"no score for {unscored} in {path}. Model names are the prediction "
            "filenames without .csv"
        )

    scores = {}
    for row in rows:
        name, text = row["model"], row["log_loss"]
        if name in scores:
            raise ValueError(f"more than one score for {name} in {path}")
        try:
            value = float(text)
        except (TypeError, ValueError):
            value = np.nan
        # DictReader puts surplus fields under None, e.g. "1,10" for 1.10.
        if None in row or not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"score for {name} in {path} must be one positive, finite number, "
                f"got {','.join([text or '', *row.get(None, [])])!r}"
            )
        scores[name] = value

    return pd.Series(scores).reindex(model_names)
