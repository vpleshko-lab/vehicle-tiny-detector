"""Evaluate the frozen vehicle detector on the verified eval sample."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

WEIGHTS_SHA256 = "911a3cf2a7eb947040db5f30f7fd4b6cbae8a7941bba9480f4fd9604614d7601"
BANDS = ("0-200 m", "200-400 m", ">400 m")


def read_boxes(path):
    rows = torch.tensor(
        [list(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()],
        dtype=torch.float32,
    ).reshape(-1, 5)
    if not torch.isfinite(rows).all() or not (rows[:, 0] == 0).all() or not (rows[:, 3:] > 0).all():
        raise ValueError(f"Invalid vehicle labels: {path}")
    centers, half_sizes = rows[:, 1:3], rows[:, 3:] / 2
    return torch.cat((centers - half_sizes, centers + half_sizes), dim=1)


def distance_bands(boxes, width, height):
    sides = (boxes[:, 2:] - boxes[:, :2]) * boxes.new_tensor([width, height])
    focal_length = (width / 2) / math.tan(math.radians(25))
    distances = focal_length * 4.5 / sides.amax(dim=1)
    return [BANDS[0] if value < 200 else BANDS[1] if value <= 400 else BANDS[2]
            for value in distances.tolist()]


def match_predictions(predictions, ground_truth):
    overlaps = box_iou(predictions, ground_truth)
    available = torch.ones(len(ground_truth), dtype=torch.bool)
    matches = {}
    for index, row in enumerate(overlaps):
        if row.numel():
            candidates = row.masked_fill(~available, -1)
            best = int(candidates.argmax())
            if candidates[best] >= 0.5:
                matches[index] = best
                available[best] = False
    return matches, available.tolist()


def draw_boxes(image, boxes, labels, color):
    height, width = image.shape[:2]
    for box, label in zip(boxes, labels, strict=True):
        x1, y1, x2, y2 = (box * box.new_tensor([width, height, width, height])).round().int().tolist()
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        cv2.putText(image, label, (max(0, x1), max(12, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Weights do not match the frozen checkpoint")
    metadata = json.loads(args.metadata.read_text())["eval"]
    width, height = metadata["width"], metadata["height"]
    duration = metadata["duration_s"]
    fps = metadata["target_fps"]
    with (args.frames / "index.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    if len(index) != 306:
        raise ValueError("Expected the full 306-frame eval index")
    selected = [index[round(i * 305 / 149)] for i in range(150)]
    files = [args.frames / row["filename"] for row in selected]
    labels = [args.labels / path.with_suffix(".txt").name for path in files]
    if set(labels) != set(args.labels.glob("*.txt")):
        raise ValueError("Label files do not match the frozen 150-frame sample")
    ground_truth = [read_boxes(path) for path in labels]
    gt_bands = [distance_bands(boxes, width, height) for boxes in ground_truth]
    if sum(len(boxes) for boxes in ground_truth) != 426 or any(
        band != BANDS[0] for bands in gt_bands for band in bands
    ):
        raise ValueError("Ground truth does not match the frozen 426 near-band boxes")

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = YOLO(str(args.weights))
    results = model.predict(
        [str(path) for path in files], stream=True, device="cpu", imgsz=960,
        batch=4, conf=0.25, iou=0.45, max_det=300, verbose=False,
    )
    counts = {band: {"tp": 0, "fp": 0, "fn": 0, "first_detection_s": None} for band in BANDS}
    video = cv2.VideoWriter(str(args.output / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps, (width, height))
    if not video.isOpened():
        raise RuntimeError("Could not open demo video for writing")
    try:
        for i, result in enumerate(results):
            if Path(result.path).resolve() != files[i].resolve() or result.orig_shape != (height, width):
                raise ValueError(f"Unexpected frame or dimensions: {result.path}")
            timestamp = float(selected[i]["time_s"])
            scores = result.boxes.conf.cpu()
            order = scores.argsort(descending=True, stable=True)
            boxes = result.boxes.xyxyn.cpu()[order]
            pred_bands = distance_bands(boxes, width, height)
            matches, missed = match_predictions(boxes, ground_truth[i])
            for j, predicted_band in enumerate(pred_bands):
                if j in matches:
                    band = gt_bands[i][matches[j]]
                    counts[band]["tp"] += 1
                    if counts[band]["first_detection_s"] is None:
                        counts[band]["first_detection_s"] = timestamp
                else:
                    counts[predicted_band]["fp"] += 1
            for band, is_missed in zip(gt_bands[i], missed, strict=True):
                counts[band]["fn"] += int(is_missed)

            image = result.orig_img.copy()
            captions = [f"{band} {score:.2f}" for band, score in zip(pred_bands, scores[order].tolist())]
            draw_boxes(image, boxes, captions, (0, 175, 255))
            cv2.putText(image, f"vehicle | {timestamp:.1f} s", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            end = float(selected[i + 1]["time_s"]) if i + 1 < len(selected) else duration
            for _ in range(round(end * fps) - round(timestamp * fps)):
                video.write(image)
            if i in (0, 37, 74, 111, 149):
                draw_boxes(image, ground_truth[i], [f"GT {band}" for band in gt_bands[i]], (65, 255, 65))
                if not cv2.imwrite(str(args.output / f"overlay_{files[i].name}"), image):
                    raise RuntimeError(f"Could not save overlay for {files[i]}")
        if i + 1 != len(files):
            raise RuntimeError("Inference did not cover the entire sample")
    finally:
        video.release()

    near = counts[BANDS[0]]
    near.update(
        detection_rate=near["tp"] / (near["tp"] + near["fn"]),
        precision=near["tp"] / (near["tp"] + near["fp"]) if near["tp"] + near["fp"] else None,
        false_alarms_per_min=near["fp"] / (duration / 60),
    )
    manifest = hashlib.sha256()
    for label in labels:
        manifest.update(label.name.encode() + b"\0" + label.read_bytes() + b"\0")
    summary = {
        "frames": len(files), "duration_s": duration, "weights_sha256": WEIGHTS_SHA256,
        "labels_sha256": manifest.hexdigest(), "0-200 m": near, "200-400 m": None,
        "fp_diagnostics": {band: counts[band]["fp"] for band in BANDS},
    }
    serialized = json.dumps(summary, indent=2)
    (args.output / "metrics.json").write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
