"""
Builds a small binary floor-segmentation dataset from ADE20K (scene_parse_150).

Why ADE20K: it's a public, pixel-labeled indoor/outdoor scene dataset with a
dedicated "floor" class (and a "rug" class for floor coverings), downloadable
in one line via the HuggingFace `datasets` library -- no manual annotation
needed, which matters on a multi-day timeline. The tradeoff (documented in the
writeup): labels are a proxy from a general scene-parsing task, not a
floor-specific dataset, so boundaries are sometimes coarse and some floor-like
surfaces (e.g. low-contrast wood floors) are occasionally under-labeled.

Output layout:
  data/processed/train/images/*.jpg, data/processed/train/masks/*.png
  data/processed/val/images/*.jpg,   data/processed/val/masks/*.png
Masks are single-channel PNGs: 255 = floor, 0 = not-floor.
"""
import argparse
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

# ADE20K SceneParsing150 class ids (1-indexed, 0 = unlabeled) that we treat
# as "floor" for a cleaning robot: bare floor and rugs/carpets (both are
# surfaces the robot can drive/clean on).
FLOOR_CLASS_IDS = {4, 29}

MIN_FLOOR_FRACTION = 0.02  # skip images with almost no floor visible


def build_split(dataset, split_name, out_dir, max_images, min_floor_fraction):
    img_dir = os.path.join(out_dir, split_name, "images")
    mask_dir = os.path.join(out_dir, split_name, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    kept = 0
    for idx in tqdm(range(len(dataset)), desc=f"scanning {split_name}"):
        if kept >= max_images:
            break
        example = dataset[idx]
        annotation = np.array(example["annotation"])
        floor_mask = np.isin(annotation, list(FLOOR_CLASS_IDS))
        floor_fraction = floor_mask.mean()
        if floor_fraction < min_floor_fraction:
            continue

        image = example["image"].convert("RGB")
        mask_img = Image.fromarray((floor_mask * 255).astype(np.uint8))

        image.save(os.path.join(img_dir, f"{split_name}_{idx:06d}.jpg"), quality=90)
        mask_img.save(os.path.join(mask_dir, f"{split_name}_{idx:06d}.png"))
        kept += 1

    print(f"{split_name}: kept {kept} images (out of {len(dataset)} scanned)")
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--max-train", type=int, default=1500)
    parser.add_argument("--max-val", type=int, default=300)
    parser.add_argument("--min-floor-fraction", type=float, default=MIN_FLOOR_FRACTION)
    args = parser.parse_args()

    from datasets import load_dataset

    print("Downloading/loading scene_parse_150 (ADE20K) from HuggingFace Hub...")
    ds = load_dataset("scene_parse_150", "scene_parsing", trust_remote_code=True)

    build_split(ds["train"], "train", args.out_dir, args.max_train, args.min_floor_fraction)
    build_split(ds["validation"], "val", args.out_dir, args.max_val, args.min_floor_fraction)


if __name__ == "__main__":
    main()
