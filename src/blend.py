"""Blending strategies.

`normalise`, `arithmetic` and `geometric` are lifted unchanged from the ensembling
notebook that produced the 0.7644 leaderboard score - only the module-level
`P` dictionary has become an explicit argument.

How geometric differs from arithmetic: both treat an even split the same. If one
model gives a class 0.9 and another gives it 0.1 (two classes, equal weights), the
arithmetic mean is 0.5. The geometric mean is 0.3 for each class, which is also 0.5
once the row is rescaled to sum to 1. No majority is needed.

They part when a model gives a class almost no chance. With 0.9 and 0.001, the
arithmetic mean is 0.45 but the geometric result is about 0.09. A near-zero from
one model can veto a class, whether that model is right or wrong.
"""

import logging

import numpy as np

import config

logger = logging.getLogger(__name__)


def normalise(p, eps=config.ARITHMETIC_EPS):
    """Clip to avoid infinite log-loss, then renormalise rows to sum to 1."""
    p = np.clip(p, eps, 1 - eps)
    return p / p.sum(axis=1, keepdims=True)


def arithmetic(preds, names_subset, weights=None):
    stack = np.stack([preds[k] for k in names_subset])
    if weights is None:
        weights = np.ones(len(names_subset))
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return normalise(np.tensordot(w, stack, axes=(0, 0)))


def geometric(preds, names_subset, weights=None):
    stack = np.stack(
        [np.clip(preds[k], config.GEOMETRIC_EPS, 1.0) for k in names_subset]
    )
    if weights is None:
        weights = np.ones(len(names_subset))
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    log_avg = np.tensordot(w, np.log(stack), axes=(0, 0))
    return normalise(np.exp(log_avg))


def apply_temperature(p, temperature):
    """softmax(log(p) / temperature). Below 1 sharpens, above 1 softens.

    The order of the classes in each row never changes.
    """
    log_p = np.log(p)
    q = np.exp((log_p - log_p.max(axis=1, keepdims=True)) / temperature)
    return q / q.sum(axis=1, keepdims=True)


def inverse_loss_weights(scores, power):
    """Weight members by (1 / val_log_loss) ** power. Better members count more."""
    return (1.0 / np.asarray(scores, dtype=float)) ** power


def prune(names, scores, threshold):
    """Drop members whose validation log-loss exceeds `threshold`."""
    kept = [k for k in names if scores[k] <= threshold]
    dropped = [k for k in names if k not in kept]
    if dropped:
        logger.info("pruning at %.2f - dropped %d: %s", threshold, len(dropped), dropped)
    if not kept:
        raise ValueError(
            f"pruning at {threshold} removed every member; raise PRUNE_AT"
        )
    return kept, dropped


def build(preds, scores, strategy=config.DEFAULT_STRATEGY,
          power=config.POWER, prune_at=config.PRUNE_AT):
    """Dispatch to a named strategy. Returns (blended_array, members_used)."""
    names = list(preds.keys())

    if strategy == "simple_average":
        return arithmetic(preds, names), names

    if scores is None:
        raise ValueError(
            f"{strategy} needs model_scores.csv; only simple_average runs without it"
        )
    inv_w = inverse_loss_weights(scores[names], power)

    if strategy == "weighted":
        return arithmetic(preds, names, inv_w), names

    if strategy == "weighted_pruned":
        kept, _ = prune(names, scores, prune_at)
        return arithmetic(preds, kept, inverse_loss_weights(scores[kept], power)), kept

    if strategy == "geometric":
        return geometric(preds, names, inv_w), names

    if strategy == "geometric_pruned":
        # the 0.7644 configuration
        kept, _ = prune(names, scores, prune_at)
        return geometric(preds, kept, inverse_loss_weights(scores[kept], power)), kept

    raise ValueError(
        f"unknown strategy {strategy!r}. Available: simple_average, weighted, "
        "weighted_pruned, geometric, geometric_pruned"
    )


def diagnostics(blended):
    """Confidence diagnostics. Lower mean top-probability is usually safer for
    log-loss - it means the blend is less willing to bet everything on one class."""
    # A very low temperature can leave exact zeros; 0 * log(0) counts as 0.
    log_p = np.log(np.where(blended > 0, blended, 1.0))
    return {
        "mean_top_prob": float(blended.max(1).mean()),
        "mean_entropy": float((-(blended * log_p).sum(1)).mean()),
    }
