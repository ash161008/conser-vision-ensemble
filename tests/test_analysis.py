"""Calibration, error tables and the crop box, all on made-up data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import calibrate, errors, oof  # noqa: E402
from src.blend import apply_temperature  # noqa: E402
from training.crop import crop_box  # noqa: E402

CLASSES = ["bird", "blank", "hog"]


@pytest.fixture
def fake():
    """4,000 photos at 40 sites. Labels are drawn from known probabilities."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), 4000)
    y = np.array([rng.choice(3, p=row) for row in p])
    site = rng.integers(0, 40, 4000)
    info = pd.DataFrame({"id": [f"P{i}" for i in range(4000)], "site": site,
                         "fold": site % 5, "label": [CLASSES[i] for i in y]})
    return info, p, y


def test_calibration_recovers_a_known_temperature(fake):
    """Softening good probabilities by 1.25 must be undone by T = 0.8."""
    info, p, y = fake
    table = calibrate.calibrate(info, apply_temperature(p, 1.25), y)
    assert table["temperature"].iloc[-1] == pytest.approx(0.8, abs=0.04)
    assert table["fold"].tolist() == [0, 1, 2, 3, 4, "all"]
    assert table["gain_low"].iloc[-1] > 0


def test_each_fold_is_scored_with_a_temperature_from_the_others(fake):
    info, p, y = fake
    table = calibrate.calibrate(info, p, y)
    others = (info["fold"] != 2).to_numpy()
    assert table["temperature"][2] == calibrate.fit_temperature(p[others], y[others])


def test_error_tables(fake):
    info = pd.DataFrame({"id": list("abcd"), "site": list("xxyy"), "fold": [0, 0, 1, 1],
                         "label": ["bird", "bird", "hog", "blank"]})
    p = np.array([[.5, .3, .2], [.25, .5, .25], [.1, .1, .8], [.2, .6, .2]])
    full = pd.Series([False, True, False, True], index=list("abcd"))
    photos = errors.photo_table(info, p, np.array([0, 0, 2, 1]), CLASSES, full)
    birds = errors.summarise(photos, "label").loc["bird"]
    assert birds["photos"] == 2 and birds["accuracy"] == 0.5
    assert birds["log_loss"] == pytest.approx((np.log(2) + np.log(4)) / 2)
    assert errors.summarise(photos, "photo")["share_of_loss"].sum() == pytest.approx(1)
    assert errors.confusion_matrix(photos, CLASSES).to_numpy().tolist() == [
        [1, 1, 0], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="no full_frame flag for 1"):
        errors.photo_table(info, p, np.array([0, 0, 2, 1]), CLASSES, full.drop("c"))


def test_site_in_two_folds_is_rejected(tmp_path):
    pd.DataFrame({"id": ["a", "b"], "site": ["x", "x"], "fold": [0, 1], "label": ["hog", "hog"],
                  "bird": [.5, .5], "hog": [.5, .5]}).to_csv(tmp_path / "oof.csv", index=False)
    with pytest.raises(ValueError, match="more than one fold"):
        oof.load_oof(tmp_path / "oof.csv")


def test_crop_uses_the_most_confident_box_with_padding():
    boxes = np.array([[0, 0, 10, 10, 0.3, 0], [100, 50, 200, 150, 0.9, 0]], dtype=float)
    assert crop_box(boxes, 640, 480) == (95, 45, 205, 155)


def test_crop_stays_inside_the_photo_and_handles_no_detection():
    assert crop_box(np.array([[0, 0, 640, 480, 0.9, 0]], dtype=float), 640, 480) == (0, 0, 640, 480)
    assert crop_box(np.empty((0, 6)), 640, 480) is None
