"""Prepare the verified A–D dataset and train the compact vehicle detector."""

import argparse
import math
import os
import shutil
from pathlib import Path

from review_labels import CLIPS, atomic_write, indexed_images, parse_labels


def prepare_dataset(data, labels, output, *, overfit=False):
    pairs = []
    clips = ("A", "B", "C") if overfit else ("A", "B", "C", "D")
    for clip in clips:
        split, _ = CLIPS[clip]
        relative = Path(split) / clip
        frames = data / relative
        label_directory = labels / relative
        names = indexed_images(frames)
        expected = {Path(name).with_suffix(".txt").name for name in names}
        if expected != {path.name for path in label_directory.glob("*.txt")}:
            raise ValueError(f"{label_directory}: label files do not match the frame index")
        if overfit:
            if len(names) < 4:
                raise ValueError(f"{frames}: need four frames for the overfit diagnostic")
            names = [names[round(index * (len(names) - 1) / 3)] for index in range(4)]
        box_count = 0
        for name in names:
            label = label_directory / Path(name).with_suffix(".txt")
            content = label.read_text()
            box_count += len(parse_labels(content, label))
            pairs.append((relative, frames / name, label.name, content))
        print(f"{clip} ({split}): {len(names)} frames, {box_count} boxes", flush=True)

    expected_images = {output / "images" / relative / image.name for relative, image, _, _ in pairs}
    expected_labels = {output / "labels" / relative / name for relative, _, name, _ in pairs}
    for folder, expected in (("images", expected_images), ("labels", expected_labels)):
        if {path for path in (output / folder).rglob("*") if path.is_file() and path.suffix != ".cache"} - expected:
            raise ValueError(f"{output / folder}: files outside the A–D dataset")

    for relative, image, name, content in pairs:
        target = output / "images" / relative / image.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, target)
        atomic_write(output / "labels" / relative / name, content)

    config = output / "dataset.yaml"
    validation_path = "images/train" if overfit else "images/val"
    atomic_write(config, f"train: images/train\nval: {validation_path}\nnames: [vehicle]\n")
    return config.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=100, help="Early-stopping patience in epochs")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--depth", type=float, help="Override the YOLO11 depth multiplier")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--nbs", type=int, help="Nominal batch size used by Ultralytics for gradient accumulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="vehicle_baseline")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overfit", action="store_true", help="Train and validate on the same 12 A–C frames")
    args = parser.parse_args()

    data = args.data.resolve()
    if args.depth is not None and (not math.isfinite(args.depth) or args.depth <= 0):
        parser.error("depth must be a positive finite number")
    if args.nbs is not None and args.nbs < 1:
        parser.error("nbs must be positive")
    if not args.prepare_only:
        import torch

        if not torch.backends.mps.is_available():
            parser.error("MPS is unavailable. Run in an environment with Metal GPU access.")

    dataset_name = "vehicle_overfit_dataset" if args.overfit else "vehicle_dataset"
    config = prepare_dataset(
        data, data / "labels/verified_first150/labels", data / dataset_name, overfit=args.overfit,
    )
    os.environ.setdefault("YOLO_CONFIG_DIR", str(data / "ultralytics"))
    from ultralytics import YOLO

    model_path = Path(__file__).resolve().parents[1] / "configs/vehicle-yolo11.yaml"
    if args.depth is not None:
        import yaml

        architecture = yaml.safe_load(model_path.read_text())
        architecture["depth_multiple"] = args.depth
        architecture["scales"]["vehicle"][0] = args.depth
        model_path = data / "model_configs" / f"vehicle-depth-{args.depth:g}.yaml"
        atomic_write(model_path, yaml.safe_dump(architecture, sort_keys=False))

    model = YOLO(str(model_path))
    count = sum(parameter.numel() for parameter in model.model.parameters())
    print(f"Parameters: {count:,}", flush=True)
    if count >= 500_000:
        parser.error("model must have fewer than 500,000 parameters")
    if not args.prepare_only:
        overrides = {}
        if args.overfit:
            overrides = dict(
                mosaic=0.0, mixup=0.0, cutmix=0.0, fliplr=0.0, flipud=0.0,
                translate=0.0, scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                close_mosaic=0, warmup_epochs=0.0, nbs=args.batch,
            )
        if args.nbs is not None:
            overrides["nbs"] = args.nbs
        model.train(
            data=str(config), epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch,
            seed=args.seed, deterministic=True, device="mps", workers=0,
            project=str(data / "runs"), name=args.name, pretrained=False, **overrides,
        )


if __name__ == "__main__":
    main()
