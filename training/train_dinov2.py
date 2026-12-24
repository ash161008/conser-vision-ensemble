"""Train DINOv2-Base on site-grouped folds, saving weights and predictions.

Runs on a Kaggle T4 (about 45 minutes per fold). Cleaned from the notebook behind
the saved rerun; this version has not been rerun in full since. The settings are
unchanged.

    pip install -r training/requirements.txt
    python training/train_dinov2.py --data-dir COMPETITION_DIR --crops-dir crops --out-dir dinov2
    python training/train_dinov2.py ... --quick       # small, fast check of every step
    python training/train_dinov2.py ... --folds 3 4   # finish a run that stopped

The combined validation files are written once all five folds exist.
"""

import argparse
import gc
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastai.vision.all import (
    CategoryBlock, ColReader, CrossEntropyLossFlat, DataBlock, ImageBlock, IndexSplitter,
    MixUp, Normalize, Resize, accuracy, aug_transforms, imagenet_stats, set_seed, vision_learner)
from sklearn.model_selection import StratifiedGroupKFold

MODEL = "vit_base_patch14_reg4_dinov2"
IMG_SIZE = 252      # must be a multiple of 14
BATCH_SIZE = 32
NUM_WORKERS = 4
N_FOLDS = 5
EPOCHS = 8          # fine_tune(8): 1 epoch on the new layers, then 8 on everything
MIXUP_ALPHA = 0.4
TTA_N = 4
SEED = 42           # fold f trains with SEED + f, so any fold can be rerun alone
FLOOR = 1e-4        # lowest probability in the test files

# scikit-learn 1.8 and later give different folds from the same seed.
SPLIT_SHA256 = "3644b1db111a7396a2fd93cbd843e6b4588528771fab13504da20f14680111f0"


def load_photos(data_dir, crops_dir):
    """Training and test tables with a crop path per photo, plus the class order."""
    classes = list(pd.read_csv(data_dir / "submission_format.csv", index_col="id").columns)
    labels = pd.read_csv(data_dir / "train_labels.csv", index_col="id")[classes].idxmax(axis=1)
    train = pd.read_csv(data_dir / "train_features.csv")
    test = pd.read_csv(data_dir / "test_features.csv")
    train["label"] = train["id"].map(labels)
    for table in (train, test):
        table["path"] = [str(crops_dir / p) for p in table["filepath"]]
        missing = [p for p in table["path"] if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} crops missing, such as {missing[0]}")
    return train, test, classes


def assign_folds(train):
    """Give each photo a fold so that no camera site is in two folds."""
    folds = np.full(len(train), -1)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for f, (_, valid) in enumerate(
            splitter.split(np.zeros(len(train)), train["label"], groups=train["site"])):
        folds[valid] = f
    assert (folds >= 0).all()
    assert pd.Series(folds).groupby(train["site"].values).nunique().max() == 1
    return folds


def check_original_folds(train):
    text = "\n".join(f"{i},{f}" for i, f in zip(train["id"], train["fold"]))
    if hashlib.sha256(text.encode()).hexdigest() != SPLIT_SHA256:
        raise RuntimeError("these are not the original folds; use scikit-learn 1.6.1")


def build_dls(train, fold):
    block = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_x=ColReader("path"),
        get_y=ColReader("label"),
        splitter=IndexSplitter(np.flatnonzero(train["fold"] == fold).tolist()),
        item_tfms=Resize(IMG_SIZE),
        batch_tfms=[*aug_transforms(do_flip=True, flip_vert=False, max_rotate=20.0,
                                    max_zoom=1.2, max_lighting=0.5, max_warp=0.15,
                                    p_affine=0.75, p_lighting=0.75),
                    Normalize.from_stats(*imagenet_stats)],
    )
    return block.dataloaders(train, bs=BATCH_SIZE, num_workers=NUM_WORKERS)


def in_class_order(probs, vocab, classes):
    p = probs.float().cpu().numpy().astype(np.float64)[:, [vocab.index(c) for c in classes]]
    p = p / p.sum(axis=1, keepdims=True)
    assert np.isfinite(p).all()
    return p


def run_fold(fold, train, test, classes, out_dir, epochs):
    set_seed(SEED + fold, reproducible=True)
    dls = build_dls(train, fold)
    learn = vision_learner(dls, MODEL, metrics=accuracy, loss_func=CrossEntropyLossFlat(),
                           cbs=MixUp(alpha=MIXUP_ALPHA), img_size=IMG_SIZE)
    if torch.cuda.is_available():
        learn = learn.to_fp16()
    learn.fine_tune(epochs)

    vocab = list(dls.vocab)
    state = {k: v.detach().cpu() for k, v in learn.model.state_dict().items()}
    torch.save({"state_dict": state, "vocab": vocab, "fold": fold, "seed": SEED + fold,
                "model": MODEL, "img_size": IMG_SIZE}, out_dir / f"dinov2_fold{fold}_weights.pth")

    test_dl = dls.test_dl(test["path"].tolist(), num_workers=NUM_WORKERS)
    p = np.clip(in_class_order(learn.tta(dl=test_dl, n=TTA_N)[0], vocab, classes), FLOOR, 1 - FLOOR)
    pd.DataFrame(p / p.sum(axis=1, keepdims=True), index=pd.Index(test["id"], name="id"),
                 columns=classes).to_csv(out_dir / f"dinov2_fold{fold}_preds.csv")

    valid = train.loc[train["fold"] == fold, ["id", "site", "fold", "label"]].reset_index(drop=True)
    for kind, (probs, targets) in {"plain": learn.get_preds(ds_idx=1),
                                   "tta": learn.tta(ds_idx=1, n=TTA_N)}.items():
        assert [vocab[int(t)] for t in targets] == valid["label"].tolist()
        p = in_class_order(probs, vocab, classes)
        loss = -np.log(p[np.arange(len(p)), [classes.index(c) for c in valid["label"]]]).mean()
        print(f"fold {fold} {kind}: log loss {loss:.4f}")
        pd.concat([valid, pd.DataFrame(p, columns=classes)], axis=1).to_csv(
            out_dir / f"dinov2_fold{fold}_oof_{kind}.csv", index=False)

    del learn, dls, test_dl
    gc.collect()
    torch.cuda.empty_cache()


def combine(train, out_dir):
    """Join the five folds' validation predictions, or list the folds still to run."""
    for kind in ("plain", "tta"):
        files = [out_dir / f"dinov2_fold{f}_oof_{kind}.csv" for f in range(N_FOLDS)]
        unfinished = [f for f, path in enumerate(files) if not path.exists()]
        if unfinished:
            print(f"folds {unfinished} still to run; no combined files written")
            return
        oof = pd.concat([pd.read_csv(f) for f in files])
        assert oof["id"].is_unique and set(oof["id"]) == set(train["id"])
        oof = oof.set_index("id").loc[train["id"]].reset_index()
        assert (oof["fold"].values == train["fold"].values).all()
        oof.to_csv(out_dir / f"oof_{kind}.csv", index=False)
    print("all five folds finished")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--crops-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)),
                   choices=range(N_FOLDS))
    p.add_argument("--quick", action="store_true",
                   help="1 epoch on up to 4 photos per site; the scores mean nothing")
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    train, test, classes = load_photos(args.data_dir, args.crops_dir)
    if args.quick:
        train = (train.groupby("site").sample(frac=1, random_state=SEED).groupby("site").head(4)
                 .sort_index().reset_index(drop=True))
        test = test.head(64)
    train["fold"] = assign_folds(train)
    if not args.quick:
        check_original_folds(train)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        run_fold(fold, train, test, classes, args.out_dir, 1 if args.quick else EPOCHS)
    combine(train, args.out_dir)


if __name__ == "__main__":
    main()
