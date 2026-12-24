"""Where the model goes wrong: by species, by site, and cropped vs full photo.

    python -m analysis.errors --oof oof_tta.csv --flags photo_flags.csv --out-dir output/errors

`photo_flags.csv` needs `id` and `full_frame`, which is True where the "crop" is as
big as the photo. That means nothing was detected, or the box covered everything.
"""

import argparse
from pathlib import Path

import pandas as pd

from analysis.oof import load_oof, photo_loss


def photo_table(info, p, y, classes, full_frame):
    """One row per photo. `full_frame` is a True/False Series indexed by photo id."""
    table = info.copy()
    table["predicted"] = [classes[i] for i in p.argmax(axis=1)]
    table["loss"] = photo_loss(p, y)
    table["correct"] = p.argmax(axis=1) == y
    flags = full_frame.reindex(table["id"])
    if flags.isna().any():
        raise ValueError(f"no full_frame flag for {int(flags.isna().sum())} photo(s)")
    table["photo"] = ["full" if f else "cropped" for f in flags]
    return table


def summarise(photos, by):
    """Counts, log loss, accuracy and share of the total loss for each group."""
    g = photos.groupby(by).agg(photos=("loss", "size"), log_loss=("loss", "mean"),
                               accuracy=("correct", "mean"), total=("loss", "sum"))
    g["share_of_photos"] = g["photos"] / len(photos)
    g["share_of_loss"] = g.pop("total") / photos["loss"].sum()
    return g.sort_values("share_of_loss", ascending=False)


def confusion_matrix(photos, classes):
    """Counts: true species in rows, predicted species in columns."""
    return pd.crosstab(photos["label"], photos["predicted"]).reindex(
        index=classes, columns=classes, fill_value=0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oof", type=Path, required=True)
    p.add_argument("--flags", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    info, probs, y, classes = load_oof(args.oof)
    full_frame = pd.read_csv(args.flags).set_index("id")["full_frame"]
    photos = photo_table(info, probs, y, classes, full_frame)
    animals = photos[photos["label"] != "blank"]

    tables = {
        "by_species": summarise(photos, "label"),
        "by_site": summarise(photos, "site"),
        "by_photo_type": summarise(photos, "photo"),
        "by_species_and_photo_type": summarise(photos, ["label", "photo"]),
        "confusion_matrix": confusion_matrix(photos, classes),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv")
        if name != "by_site":
            print(f"\n{name}\n{table.round(4).to_string()}")

    full = animals[animals["photo"] == "full"]
    print(f"\nall photos: {len(photos):,}, log loss {photos['loss'].mean():.4f}, "
          f"accuracy {photos['correct'].mean():.4f}")
    print(f"animals in full photos: {len(full):,}, accuracy {full['correct'].mean():.4f}, "
          f"{full['loss'].sum() / photos['loss'].sum():.1%} of the total loss")


if __name__ == "__main__":
    main()
