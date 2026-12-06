#!/usr/bin/env python3
"""Generate vehicle pseudo-labels and inspection artifacts for selected videos."""

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from extract_frames import SPLIT

VEHICLE_COCO_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
PREVIEW_COUNT = 7


def label_frames(model, frames, output, args):
    labels = output / "labels"
    previews = output / "frames"
    labels.mkdir()
    selected = set()
    if args.labels_root is None:
        previews.mkdir()
        selected = set(random.Random(args.seed).sample(frames, min(PREVIEW_COUNT, len(frames))))
    total_boxes = 0
    empty_frames = 0

    with (output / "frame_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "bbox_count", "preview"])
        for index, frame in enumerate(frames, start=1):
            image = cv2.imread(str(frame))
            if image is None:
                raise ValueError(f"Cannot read frame: {frame}")
            height, width = image.shape[:2]
            result = get_sliced_prediction(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                model,
                slice_height=args.slice,
                slice_width=args.slice,
                overlap_height_ratio=args.overlap,
                overlap_width_ratio=args.overlap,
                postprocess_type="NMS",
                postprocess_match_metric=args.metric,
                postprocess_match_threshold=args.match_thr,
                verbose=0,
            )

            lines = []
            for prediction in result.object_prediction_list:
                if prediction.category.id not in VEHICLE_COCO_IDS:
                    continue
                box = prediction.bbox
                x1, y1 = max(0, box.minx), max(0, box.miny)
                x2, y2 = min(width, box.maxx), min(height, box.maxy)
                if x2 <= x1 or y2 <= y1:
                    continue

                cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
                bw, bh = (x2 - x1) / width, (y2 - y1) / height
                confidence = f"{prediction.score.value:.4f}"
                if args.keep_conf is not None and float(confidence) < args.keep_conf:
                    continue
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {confidence}")
                if frame in selected:
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

            (labels / f"{frame.stem}.txt").write_text(
                "".join(f"{line}\n" for line in lines), encoding="utf-8"
            )
            if frame in selected and not cv2.imwrite(str(previews / frame.name), image):
                raise OSError(f"Cannot save preview: {frame.name}")
            writer.writerow([frame.name, len(lines), int(frame in selected)])
            total_boxes += len(lines)
            empty_frames += not lines
            if index % 10 == 0 or index == len(frames):
                print(f"{index}/{len(frames)} frames, {total_boxes} boxes", flush=True)

    return {
        "frame_count": len(frames),
        "bbox_count": total_boxes,
        "empty_frames": empty_frames,
        "preview_frames": [frame.name for frame in sorted(selected)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--labels-root", type=Path, help="Store pseudo-labels by split without JPEG previews")
    parser.add_argument("--only", nargs="+", choices=SPLIT, default=["D"])
    parser.add_argument("--keep-conf", type=float, help="Filter stored scores after SAHI NMS")
    parser.add_argument("--weights", type=Path, default=Path("yolo11l.pt"))
    parser.add_argument("--model-type", choices=["ultralytics", "rtdetr"], default="ultralytics")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--slice", type=int, default=640)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--metric", choices=["IOS", "IOU"], default="IOS")
    parser.add_argument("--match-thr", type=float, default=0.5)
    args = parser.parse_args()

    inputs = {}
    for name in dict.fromkeys(args.only):
        source = args.root / SPLIT[name] / name
        frames = sorted(source.glob("*.jpg"))
        if not frames:
            parser.error(f"No JPEG frames found in {source}")
        inputs[name] = (source, frames)
    if args.keep_conf is not None and not args.conf <= args.keep_conf <= 1:
        parser.error("--keep-conf must be between --conf and 1")
    if not args.weights.is_file():
        parser.error(f"Weights file does not exist: {args.weights}")
    if args.slice <= 0 or (args.imgsz is not None and args.imgsz <= 0):
        parser.error("--slice and --imgsz must be positive")
    if not (0 <= args.conf <= 1 and 0 <= args.match_thr <= 1 and 0 <= args.overlap < 1):
        parser.error("--conf and --match-thr must be in [0, 1], --overlap in [0, 1)")

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"{args.weights.name} on {device}", flush=True)
    model = AutoDetectionModel.from_pretrained(
        model_type=args.model_type,
        model_path=str(args.weights),
        confidence_threshold=args.conf,
        device=device,
        image_size=args.imgsz,
    )
    for name, (source, frames) in inputs.items():
        print(f"{name}: {len(frames)} frames from {source}", flush=True)
        if args.labels_root is None:
            model_output = args.root / "preview" / name / args.weights.stem
        else:
            model_output = args.labels_root / SPLIT[name] / name / "models" / args.weights.stem
        model_output.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = model_output / run_id
        with TemporaryDirectory(prefix=".run-", dir=model_output) as temporary:
            staging = Path(temporary)
            summary = label_frames(model, frames, staging, args)
            summary.update({
                "source": str(source),
                "weights": str(args.weights),
                "model_type": args.model_type,
                "device": device,
                "seed": args.seed,
                "confidence_threshold": args.conf if args.keep_conf is None else args.keep_conf,
                "inference_confidence_threshold": args.conf,
                "slice_size": args.slice,
                "slice_overlap": args.overlap,
                "image_size": args.imgsz,
                "postprocess": "NMS",
                "match_metric": args.metric,
                "match_threshold": args.match_thr,
            })
            (staging / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(output)
        print(f"Artifacts saved to {output}", flush=True)


if __name__ == "__main__":
    main()
