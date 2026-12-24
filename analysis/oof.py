"""Load validation ("out-of-fold") predictions: id, site, fold, label, one column per class."""

import numpy as np
import pandas as pd

INFO = ["id", "site", "fold", "label"]


def load_oof(path):
    """Returns (info table, probabilities, true class numbers, class names)."""
    table = pd.read_csv(path)
    classes = [c for c in table.columns if c not in INFO]
    p = table[classes].to_numpy(float)
    if table["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids")
    if table.groupby("site")["fold"].nunique().max() > 1:
        raise ValueError(f"{path}: a site appears in more than one fold")
    if not set(table["label"]) <= set(classes):
        raise ValueError(f"{path}: labels without a probability column")
    if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(axis=1), 1, atol=1e-5)):
        raise ValueError(f"{path}: rows are not valid probabilities")
    y = table["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    return table[INFO], p / p.sum(axis=1, keepdims=True), y, classes


def photo_loss(p, y):
    """Log loss of each photo."""
    return -np.log(p[np.arange(len(y)), y])
