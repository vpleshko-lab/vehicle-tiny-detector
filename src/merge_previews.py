#!/usr/bin/env python3
"""Preserve RT-DETR-X labels and add missing boxes supported by other models."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from ensamble import cluster, iou, read_labels
from extract_frames import SPLIT

BASE_MODEL = "rtdetr-x"
SUPPORT_MODELS = ("rtdetr-l", "yolo11l", "yolo11x")


def add_supported_boxes(base, other, threshold):
    candidates = {}
    for model, boxes in other.items():
        candidates[model] = [
            box for box in boxes if not any(iou(box, reference) >= threshold for reference in base)
        ]
    groups = cluster(candidates, threshold)
    ranked = sorted(groups, key=lambda group: (-len(group["models"]), -group["mean"][4]))
    added = []
    rejected = Counter()
    for group in ranked:
        box = group["mean"]
        if len(group["models"]) < 2:
            rejected["single_model_groups"] += 1
        elif any(iou(box, reference) >= threshold for reference in base):
            rejected["fused_groups_overlapping_base"] += 1
        elif any(iou(box, existing["mean"]) >= threshold for existing in added):
            rejected["duplicate_supported_groups"] += 1
        else:
            added.append(group)
    return added, candidates, rejected


def merge_frames(frames, preview_names, model_dirs, threshold, output):
    (output / "labels").mkdir()
    if preview_names:
        (output / "frames").mkdir()
    totals = Counter()
    support_counts = Counter()
    vote_counts = Counter()

    with (output / "frame_counts.csv").open("w", newline="") as frame_stream, (
        output / "added_boxes.csv"
    ).open("w", newline="") as box_stream:
        frame_writer = csv.writer(frame_stream)
        frame_writer.writerow([
            "frame", "base_boxes", "added_boxes", "final_boxes", "preview",
            *[f"unmatched_{model}" for model in SUPPORT_MODELS],
        ])
        box_writer = csv.writer(box_stream)
        box_writer.writerow(["frame", "label_row", "votes", "models", "cx", "cy", "w", "h", "mean_conf"])

        for frame in frames:
            name = f"{frame.stem}.txt"
            paths = {model: directory / "labels" / name for model, directory in model_dirs.items()}
            for path in paths.values():
                if not path.is_file():
                    raise FileNotFoundError(path)
            base_lines = paths[BASE_MODEL].read_text().splitlines()
            base = read_labels(paths[BASE_MODEL])
            other = {model: read_labels(paths[model]) for model in SUPPORT_MODELS}
            added, candidates, rejected = add_supported_boxes(base, other, threshold)

            lines = base_lines.copy()
            for group in added:
                x1, y1, x2, y2, confidence = group["mean"]
                cx, cy, width, height = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                lines.append(f"0 {cx:.6f} {cy:.6f} {width:.6f} {height:.6f} {confidence:.4f}")
                models = sorted(group["models"])
                votes = len(models)
                support_counts["+".join(models)] += 1
                vote_counts[votes] += 1
                box_writer.writerow([
                    frame.name, len(lines), votes, "+".join(models),
                    f"{cx:.6f}", f"{cy:.6f}", f"{width:.6f}", f"{height:.6f}", f"{confidence:.4f}",
                ])
            (output / "labels" / name).write_text("".join(f"{line}\n" for line in lines))

            preview = frame.name in preview_names
            frame_writer.writerow([
                frame.name, len(base), len(added), len(lines), int(preview),
                *[len(candidates[model]) for model in SUPPORT_MODELS],
            ])
            totals.update(rejected)
            totals.update({
                "base_boxes": len(base),
                "added_boxes": len(added),
                "final_boxes": len(lines),
                "frames_with_additions": int(bool(added)),
                "preview_additions": len(added) if preview else 0,
            })
            for model, boxes in other.items():
                totals[f"input_{model}"] += len(boxes)
                totals[f"unmatched_{model}"] += len(candidates[model])

            if preview:
                image = cv2.imread(str(frame))
                if image is None:
                    raise ValueError(f"Cannot read frame: {frame}")
                height, width = image.shape[:2]
                for boxes, color in ((base, (0, 255, 0)), ([group["mean"] for group in added], (0, 140, 255))):
                    for x1, y1, x2, y2, _ in boxes:
                        cv2.rectangle(
                            image, (round(x1 * width), round(y1 * height)),
                            (round(x2 * width), round(y2 * height)), color, 2,
                        )
                if not cv2.imwrite(str(output / "frames" / frame.name), image):
                    raise OSError(f"Cannot save preview: {frame.name}")

    return {
        "frames": len(frames),
        "totals": dict(totals),
        "added_by_vote_count": dict(sorted(vote_counts.items())),
        "added_by_support_models": dict(sorted(support_counts.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", nargs="?", type=Path, help="Directory with model subdirectories")
    parser.add_argument("--video", choices=SPLIT, default="D")
    parser.add_argument(
        "--runs", nargs=4, type=Path, metavar=("RTDETR_X", "RTDETR_L", "YOLO11L", "YOLO11X"),
        help="Explicit run directories in base and support model order",
    )
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--labels-root", type=Path, help="Store merged pseudo-labels by split without JPEG previews")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be in (0, 1]")

    if (args.comparison is None) == (args.runs is None):
        parser.error("Provide either a comparison directory or --runs")
    source = args.root / SPLIT[args.video] / args.video
    frames = sorted(source.glob("*.jpg"))
    if not frames:
        parser.error(f"No JPEG frames found in {source}")
    models = (BASE_MODEL, *SUPPORT_MODELS)
    model_dirs = (
        dict(zip(models, args.runs)) if args.runs else
        {model: args.comparison / model / "conf-0.25" for model in models}
    )
    preview_names = None
    for model, directory in model_dirs.items():
        summary = json.loads((directory / "summary.json").read_text())
        if float(summary["confidence_threshold"]) != 0.25:
            parser.error(f"Expected confidence threshold 0.25 for {model}")
        names = set(summary["preview_frames"])
        if summary["frame_count"] != len(frames) or len(names) not in (0, 7):
            parser.error(f"Unexpected frame coverage for {model}")
        if preview_names is not None and names != preview_names:
            parser.error(f"Preview frame selection differs for {model}")
        preview_names = names
    if not preview_names.issubset({frame.name for frame in frames}):
        parser.error(f"Some preview frames are missing from {source}")

    if args.labels_root is None:
        parent = args.root / "preview" / args.video
    else:
        parent = args.labels_root / SPLIT[args.video] / args.video
        preview_names = set()
    parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = parent / f"merged-rtdetr-x-{run_id}"
    with TemporaryDirectory(prefix=".merge-", dir=parent) as temporary:
        staging = Path(temporary)
        summary = merge_frames(frames, preview_names, model_dirs, args.iou, staging)
        summary.update({
            "base_model": BASE_MODEL,
            "inputs": {model: str(directory) for model, directory in model_dirs.items()},
            "confidence_threshold": 0.25,
            "iou_threshold": args.iou,
            "minimum_support_models": 2,
            "preview_frames": sorted(preview_names),
            "preview_colors": {"base": "green", "added": "orange"},
        })
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
