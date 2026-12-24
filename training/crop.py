"""Crop each photo to its most confident MegaDetector v5a box.

Runs on Kaggle. Cleaned from the notebook that made the crops; this version has
not been rerun with the real detector. The box, padding and fallback rules are
unchanged. Two things are new: it records which photos had no detection, and an
unreadable photo stops the run instead of counting as "no detection".

    pip install megadetector ultralytics
    wget https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt
    python training/crop.py --data-dir COMPETITION_DIR --weights md_v5a.0.0.pt --out-dir crops
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONFIDENCE = 0.05   # low, to miss fewer animals
DETECTOR_SIZE = 640
PADDING = 0.05      # extra border, as a fraction of the box


def crop_box(detections, width, height, padding=PADDING):
    """The padded box (x1, y1, x2, y2) to crop to, or None to keep the full photo.

    `detections` has one row per box: x1, y1, x2, y2, confidence, class. The most
    confident box wins whatever its class, so it can be a person or a vehicle.
    """
    if len(detections) == 0:
        return None
    x1, y1, x2, y2 = detections[detections[:, 4].argmax()][:4]
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    return (max(0, x1 - pad_x), max(0, y1 - pad_y),
            min(width, x2 + pad_x), min(height, y2 + pad_y))


def crop_photo(detector, source, target):
    """Save the crop, or the full photo if nothing was found. Returns flags."""
    from PIL import Image

    photo = Image.open(source).convert("RGB")
    detections = detector(str(source), size=DETECTOR_SIZE).xyxy[0].cpu().numpy()
    box = crop_box(np.asarray(detections), *photo.size)
    crop = photo if box is None else photo.crop(box)
    target.parent.mkdir(parents=True, exist_ok=True)
    crop.save(target)
    return {"detected": box is not None, "full_frame": crop.size == photo.size}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    import torch
    detector = torch.hub.load("ultralytics/yolov5", "custom", path=str(args.weights))
    detector.conf = CONFIDENCE
    detector.eval()

    flags = []
    for split in ("train", "test"):
        photos = pd.read_csv(args.data_dir / f"{split}_features.csv")
        for photo_id, path in zip(photos["id"], photos["filepath"]):
            result = crop_photo(detector, args.data_dir / path, args.out_dir / path)
            flags.append({"id": photo_id, "split": split, **result})
        found = sum(f["detected"] for f in flags if f["split"] == split)
        print(f"{split}: detected in {found:,} of {len(photos):,} ({found / len(photos):.1%})")
    pd.DataFrame(flags).to_csv(args.out_dir / "photo_flags.csv", index=False)


if __name__ == "__main__":
    main()
