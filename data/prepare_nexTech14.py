"""Prepare NexTech14 dataset splits and verify configured class labels."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/nextech14"))
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open("configs/waste_config.yaml", "r", encoding="utf-8") as handle:
        configured = yaml.safe_load(handle)["classes"]
    if not args.dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    found = sorted([path.name for path in args.dataset_dir.iterdir() if path.is_dir()])
    missing = sorted(set(configured) - set(found))
    extra = sorted(set(found) - set(configured))
    if missing:
        raise ValueError(f"Configured classes missing from dataset: {missing}")
    print(f"Verified {len(found)} dataset classes. Extra non-configured folders: {extra}")

    random.seed(args.seed)
    for class_name in configured:
        images = [p for p in (args.dataset_dir / class_name).iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        random.shuffle(images)
        train_end = int(len(images) * args.train)
        val_end = train_end + int(len(images) * args.val)
        for split, split_images in (("train", images[:train_end]),
                                    ("val", images[train_end:val_end]),
                                    ("test", images[val_end:])):
            destination = args.output_dir / split / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for source in split_images:
                shutil.copy2(source, destination / source.name)
        print(f"{class_name}: train={train_end}, val={val_end-train_end}, test={len(images)-val_end}")


if __name__ == "__main__":
    main()
