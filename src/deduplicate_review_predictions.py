"""Suppress duplicate predictions in still-unreviewed Label Studio tasks."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sqlite3

from label_studio_review import frame_data, region
from review_labels import CLIPS, atomic_write, load_clip


def box_iou(a, b):
    x, y, w, h = a
    other_x, other_y, other_w, other_h = b
    overlap_width = max(0, min(x + w / 2, other_x + other_w / 2)
                        - max(x - w / 2, other_x - other_w / 2))
    overlap_height = max(0, min(y + h / 2, other_y + other_h / 2)
                         - max(y - h / 2, other_y - other_h / 2))
    intersection = overlap_width * overlap_height
    return intersection / (w * h + other_w * other_h - intersection)


def cleanup(connection, work, info, clip, baseline, excluded, apply, threshold=None):
    ledger_path = work / "automatic_removals" / f"{clip}.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    rows = connection.execute(
        """SELECT t.data, p.id, p.result FROM task t JOIN prediction p ON p.task_id = t.id
        WHERE json_extract(t.data, '$.clip') = ? AND NOT t.is_labeled
          AND p.model_version = 'frozen-vehicle-labels'
          AND (SELECT count(*) FROM prediction WHERE task_id = t.id) = 1
          AND NOT EXISTS (SELECT 1 FROM task_completion WHERE task_id = t.id)
          AND NOT EXISTS (SELECT 1 FROM tasks_annotationdraft WHERE task_id = t.id)
        ORDER BY t.id""",
        (clip,),
    )
    changes = {}
    removed_count = 0
    for raw_data, prediction_id, raw_result in rows:
        data = json.loads(raw_data)
        name = data["frame"]
        if name in excluded:
            continue
        if data != frame_data(clip, name, info):
            raise ValueError(f"{name}: prediction references a different baseline")
        boxes = baseline[name]
        results = json.loads(raw_result)
        previously_removed = set(ledger.get(name, []))
        expected = {f"box-{i}": region(str(i), box) for i, box in enumerate(boxes)
                    if str(i) not in previously_removed}
        if {item["id"]: item for item in results} != expected or len(results) != len(expected):
            raise ValueError(f"{name}: prediction differs from the frozen baseline")
        kept_boxes = []
        kept = []
        removed = []
        for item in results:
            key = item["id"].removeprefix("box-")
            box = boxes[int(key)]
            coordinates = tuple(Fraction(str(value)) for value in box)
            if any(coordinates == earlier or (threshold is not None and box_iou(coordinates, earlier) > threshold)
                   for earlier in kept_boxes):
                removed.append(key)
            else:
                kept.append(item)
                kept_boxes.append(coordinates)
        if removed:
            ledger[name] = [*ledger.get(name, []), *removed]
            changes[prediction_id] = kept
            removed_count += len(removed)
            print(f"{name}: {len(removed)}")
    if apply and changes:
        for prediction_id, kept in changes.items():
            connection.execute("UPDATE prediction SET result = ? WHERE id = ?",
                               (json.dumps(kept), prediction_id))
        atomic_write(ledger_path, json.dumps(ledger, indent=2) + "\n")
    rule = "exact duplicates" if threshold is None else f"IoU > {float(threshold):g}"
    print(f"{clip}: {removed_count} boxes in {len(changes)} frames ({rule})"
          f" {'cleaned' if apply else 'eligible'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=CLIPS)
    parser.add_argument("--exclude", action="append", default=[], help="Leave an open frame untouched")
    parser.add_argument("--iou-threshold", type=Fraction, help="Also suppress boxes with IoU strictly above this threshold")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.iou_threshold is not None and not 0 < args.iou_threshold < 1:
        parser.error("--iou-threshold must be between 0 and 1")
    data = Path("data")
    work = data / "labels/review"
    manifest = json.loads((work / "manifest.json").read_text())
    _, baseline = load_clip(data, work, manifest, args.clip)
    if set(args.exclude) - baseline.keys():
        parser.error("Unknown frame in --exclude")
    database = data / "labels/label_studio_state/label_studio.sqlite3"
    mode = "rw" if args.apply else "ro"
    with sqlite3.connect(database.resolve().as_uri() + f"?mode={mode}", uri=True) as connection:
        if args.apply:
            connection.execute("BEGIN IMMEDIATE")
        cleanup(connection, work, manifest[args.clip], args.clip, baseline, args.exclude, args.apply, args.iou_threshold)


if __name__ == "__main__":
    main()
