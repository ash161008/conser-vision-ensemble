"""Fit one temperature on validation predictions and check it on held-out folds.

    python -m analysis.calibrate --oof oof_tta.csv --out output/temperature.csv

For each fold, T is fitted on the other four and scored on that fold. The final T
is fitted on every photo. The 95% intervals resample whole camera sites, because
photos from one site are alike; T is held fixed while resampling.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.oof import load_oof, photo_loss
from src.blend import apply_temperature


def fit_temperature(p, y, low=0.2, high=5.0, tol=1e-6):
    """The T with the lowest log loss, by golden-section search on log(T)."""
    def loss(log_t):
        return photo_loss(apply_temperature(p, np.exp(log_t)), y).mean()

    ratio = (5 ** 0.5 - 1) / 2
    a, b = np.log(low), np.log(high)
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    loss_c, loss_d = loss(c), loss(d)
    while b - a > tol:
        if loss_c < loss_d:
            b, d, loss_d = d, c, loss_c
            c = b - ratio * (b - a)
            loss_c = loss(c)
        else:
            a, c, loss_c = c, d, loss_d
            d = a + ratio * (b - a)
            loss_d = loss(d)
    return float(np.exp((a + b) / 2))


def site_interval(values, sites, rng, resamples=10_000):
    """95% interval for the mean of `values`, resampling whole sites."""
    totals = pd.DataFrame({"site": sites, "v": values}).groupby("site")["v"].agg(["sum", "count"])
    totals = totals.to_numpy()
    means = []
    for _ in range(resamples):
        picked = totals[rng.integers(0, len(totals), len(totals))]
        means.append(picked[:, 0].sum() / picked[:, 1].sum())
    return np.percentile(means, [2.5, 97.5])


def calibrate(info, p, y, seed=42):
    """One row per fold, then one for all photos."""
    rng = np.random.default_rng(seed)
    fold, site = info["fold"].to_numpy(), info["site"].to_numpy()
    before, after = photo_loss(p, y), np.empty(len(y))
    temperatures = {}
    for f in np.unique(fold):
        held_out = fold == f
        temperatures[f] = fit_temperature(p[~held_out], y[~held_out])
        after[held_out] = photo_loss(apply_temperature(p[held_out], temperatures[f]), y[held_out])
    temperatures["all"] = fit_temperature(p, y)

    rows = []
    for name, t in temperatures.items():
        m = np.ones(len(y), bool) if name == "all" else fold == name
        low, high = site_interval((before - after)[m], site[m], rng)
        rows.append({"fold": name, "photos": int(m.sum()), "temperature": t,
                     "loss_before": before[m].mean(), "loss_after": after[m].mean(),
                     "gain": (before - after)[m].mean(), "gain_low": low, "gain_high": high})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    info, probs, y, _ = load_oof(args.oof)
    table = calibrate(info, probs, y)
    print(table.round(4).to_string(index=False))
    print(f"\nTemperature to use: {float(table['temperature'].iloc[-1])}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
