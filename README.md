# Wildlife classification at unseen camera sites

![CI](https://github.com/ash161008/conser-vision-ensemble/actions/workflows/ci.yml/badge.svg)

This project names the animal in a camera-trap photo, or says the photo is blank. The
hard part is that it is tested at camera sites the model has never seen. It was built
for DrivenData's Conser-vision practice competition, scored by log loss (lower is better).

**Best result: 0.7252 on the public leaderboard, from five DINOv2 models plus calibration.**

| Submission | Public leaderboard |
|---|---|
| Blend of 8 models (5 DINOv2, 3 ConvNeXT) | 0.7644 |
| DINOv2 only, 5 models | 0.7451 |
| **DINOv2 only, calibrated** | **0.7252** |

The simpler model set won: removing ConvNeXT helped, and so did calibration.

Main weakness: only about half of the photos it calls blank are really blank, so it
shouldn't be used to discard photos automatically.

```
photo → MegaDetector crop → 5 DINOv2 models → geometric average → calibration → prediction
```

The data is 16,488 labelled photos from 148 sites, and 4,464 test photos from other
sites. There are eight classes: seven animal groups and blank.

## Model

Each model is a pretrained DINOv2-Base (with registers), fine-tuned end to end on crops
resized to 252px: 1 epoch on the new layers, then 8 on the whole model. Training uses
MixUp (0.4) and standard augmentation, and prediction uses test-time augmentation. The five
site-grouped folds give five models, combined by a geometric average weighted by 1 / validation loss².

## Validation: split by site

An early model used a random split. It scored 0.42 in validation and **1.92** on the
leaderboard. With a random split, photos from one camera land in both training and
validation, so a model can score well by recognising the place.

I switched to five folds grouped by site, so no site is in both training and validation.
The next submission scored 1.36 in validation and 1.79 on the leaderboard, a much
smaller gap. The model changed too, and a gap remained, so shared sites may not explain
all of it.

## DINOv2 vs ConvNeXT

Validation log loss on the same five folds, without test-time augmentation (TTA):

| Fold | ConvNeXT-Base | DINOv2-Base | DINOv2 rerun |
|---|---|---|---|
| 0 | 0.8126 | 0.6880 | 0.6447 |
| 1 | 0.9067 | 0.7930 | 0.8056 |
| 2 | 1.0908 | 0.8321 | 0.8472 |
| 3 | 1.0396 | 0.8397 | 0.8314 |
| 4 | 0.8544 | 0.7157 | 0.7519 |
| **Mean** | **0.9408** | **0.7737** | **0.7762** |

The DINOv2 setup beat the ConvNeXT setup on every fold. I later reran DINOv2 to save its
validation predictions, which the first run didn't keep. Single folds moved by up to
0.043, but the mean barely changed. The leaderboard scores use the first run's
predictions; the calibration and error analysis use the rerun.

## Calibration

The rerun's validation predictions were underconfident. I fitted one number on them, a
temperature, and applied it to the original run's five-model average. It sharpens every
prediction without changing any photo's top species. This assumes that calibration
carries over from one run to another, and from single models to their average.

- **Fitting:** I fitted it on four folds and scored the fifth, for each fold in turn. All
  five folds improved.
- **Validation:** log loss went from 0.7828 to 0.7755 (with TTA). The 95% interval for the
  gain is -0.0038 to 0.0164, from resampling sites. It includes zero, so validation
  alone didn't prove the gain.
- **Pooled scores:** over all photos together, the rerun scores 0.7892 without TTA, 0.7828
  with TTA and 0.7755 after calibration. The fold means above differ because folds have
  different sizes.
- **Not fully independent:** the models behind the other four folds had trained on the
  scored fold's sites.
- **Final value:** 0.8795, fitted on all the validation photos. I submitted the result once.

## Where it goes wrong

These are the rerun's validation predictions with TTA, before calibration. Overall
accuracy is 74.7%.

| Species | Photos | Log loss | Accuracy | Share of all loss |
|---|---|---|---|---|
| Rodent | 2,013 | 1.13 | 56.2% | 17.7% |
| Leopard | 2,254 | 0.99 | 68.4% | 17.4% |
| Antelope / duiker | 2,474 | 0.67 | 77.3% | 12.8% |
| Blank | 2,213 | 0.74 | 82.6% | 12.8% |
| Bird | 1,641 | 0.98 | 71.1% | 12.4% |
| Monkey / prosimian | 2,492 | 0.58 | 80.9% | 11.3% |
| Civet / genet | 2,423 | 0.46 | 84.3% | 8.6% |
| Hog | 978 | 0.93 | 69.7% | 7.0% |

The most common mistake is calling an animal blank. That is 1,857 of the 4,170 errors (45%).
Rows are the true species, columns are the prediction:

| | Antelope | Bird | Blank | Civet | Hog | Leopard | Monkey | Rodent |
|---|---|---|---|---|---|---|---|---|
| **Antelope** | **1,912** | 53 | 240 | 26 | 22 | 16 | 123 | 82 |
| **Bird** | 63 | **1,166** | 222 | 10 | 1 | 42 | 116 | 21 |
| **Blank** | 67 | 27 | **1,829** | 31 | 8 | 50 | 87 | 114 |
| **Civet** | 21 | 6 | 111 | **2,042** | 4 | 14 | 2 | 223 |
| **Hog** | 94 | 2 | 58 | 48 | **682** | 47 | 42 | 5 |
| **Leopard** | 46 | 22 | 474 | 16 | 85 | **1,541** | 57 | 13 |
| **Monkey** | 97 | 66 | 251 | 2 | 6 | 27 | **2,015** | 28 |
| **Rodent** | 76 | 71 | 501 | 88 | 4 | 16 | 126 | **1,131** |

Only 49.6% of the photos it calls blank are really blank, and 13% of animal photos are
called blank. It shouldn't be used to discard photos automatically.

**Cropped or not.** When the detector finds nothing, the model gets the full photo.

| Model input | Photos | Log loss | Accuracy | Share of all loss |
|---|---|---|---|---|
| Cropped | 11,620 | 0.55 | 84.2% | 49.4% |
| Full photo | 4,868 | 1.34 | 52.0% | 50.6% |

Of the full photos, 2,868 contain an animal. The model gets only 25% of those right, and
they carry 42% of all the loss. (In 262 of the 4,868, the detector did find something,
but its box filled the photo.)

That looks like a detection problem, but finding more animals didn't clearly help. A
newer detector (MegaDetector v6) raised detection from 72.1% to 85.1% of training photos.
My notes from a short one-fold test put the gain at only 0.0143 log loss, with almost no
change in accuracy. I don't know the cause of these errors.

## Limits

- All the leaderboard scores come from one public leaderboard.
- I picked the 8-model blend using leaderboard feedback, so its 0.7644 may be flattering.
- ConvNeXT ran at 320px, which may have held it back. This compares two setups, not two
  model families.
- The model may have learned that an uncropped photo means blank. I haven't tested this.
- Some labels look doubtful. Among the worst errors are photos with no obvious animal.
- I also tried EVA-02 and SpeciesNet, but those tests changed several things at once, so
  they don't show which model is better.

## Run it

The example uses made-up data and needs no downloads:

```bash
pip install -r requirements.txt
python run.py --data-dir examples/synthetic --strategy all
pytest -q
```

For real data, put the prediction files in `data/` as described in
[data/README.md](data/README.md). They aren't in this repo. Each command below rebuilds
one submission from the original files:

```bash
# 0.7644
python run.py --out output/blend.csv
# 0.7451
python run.py --models "dinov2_*" --out output/dinov2.csv
# 0.7252
python run.py --models "dinov2_*" --temperature 0.8795031686496911 --out output/dinov2_calibrated.csv
```

To repeat the analysis on saved validation predictions:

```bash
python -m analysis.calibrate --oof oof_tta.csv
python -m analysis.errors --oof oof_tta.csv --flags photo_flags.csv --out-dir output/errors
```

The calibration interval moves by about 0.0002 with the random draw; this command prints
-0.0036 to 0.0164.

## What ran where

| Code | Where it runs | Rerun since cleaning? |
|---|---|---|
| `training/crop.py` | Kaggle | **No.** Only the crop rules are tested, with a fake detector |
| `training/train_dinov2.py` | Kaggle, T4 GPU | **No full run.** With a tiny stand-in model, it matched the original notebook's output |
| `analysis/calibrate.py`, `analysis/errors.py` | Here, on a CPU | Yes, on the saved validation predictions |
| `run.py`, `src/` | Here, on a CPU | Yes. It rebuilds all three submissions |

The results above came from the original Kaggle notebooks. The ConvNeXT training code
isn't included. Retraining gives slightly different predictions, so it won't reproduce
the scores exactly.

`run.py` matches files by photo id and class name, never by position. It stops on missing
or duplicate ids, bad probabilities and missing scores.
