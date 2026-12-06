"""Freeze merged vehicle labels, review frames locally, and export verified YOLO labels."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

CLIPS = {
    "A": ("train", "20261204T154604343390Z"),
    "B": ("train", "20261204T154604475629Z"),
    "C": ("train", "20261204T154604682111Z"),
    "D": ("val", "20261204T152728867402Z"),
    "eval": ("eval", "20261204T154604882980Z"),
}
FIELDS = ("clip", "boxes_before", "added", "removed", "corrected", "boxes_after")


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, path)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def yolo_row(box):
    return "0 " + " ".join(map(str, box)) + "\n"


def parse_labels(content, path, *, pseudo=False):
    boxes = []
    for number, line in enumerate(content.splitlines(), start=1):
        fields = line.split()
        if len(fields) != (6 if pseudo else 5) or fields[0] != "0":
            raise ValueError(f"{path}:{number}: invalid vehicle label")
        values = tuple(map(float, fields[1:]))
        x, y, w, h = values[:4]
        # Source labels were rounded to six decimal places.
        tolerance = 0.000001 if pseudo else 1e-12
        left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        if (not all(map(math.isfinite, values)) or min(w, h) <= 0
                or min(left, top) < -tolerance or max(right, bottom) > 1 + tolerance):
            raise ValueError(f"{path}:{number}: invalid box geometry")
        if pseudo and (min(left, top) < 0 or max(right, bottom) > 1):
            left, top = max(0, left), max(0, top)
            right, bottom = min(1, right), min(1, bottom)
            x, y, w, h = (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
        boxes.append((x, y, w, h))
    return boxes


def indexed_images(folder):
    with (folder / "index.csv").open(newline="") as stream:
        names = [row["filename"] for row in csv.DictReader(stream)]
    actual = {path.name for path in folder.glob("*.jpg") if path.is_file()}
    if not names or len(names) != len(set(names)) or set(names) != actual:
        raise ValueError(f"{folder}: image files do not match index.csv")
    if len({Path(name).stem for name in names}) != len(names):
        raise ValueError(f"{folder}: image stems must be unique")
    return names


def prepare(data, work):
    manifest = {}
    contents = {}
    for clip, (role, stamp) in CLIPS.items():
        relative = Path(role) / clip
        folder = data / relative
        run = Path("labels/pseudo") / relative / f"merged-rtdetr-x-{stamp}"
        source = data / run
        names = indexed_images(folder)
        paths = {Path(name).with_suffix(".txt").name for name in names}
        if paths != {path.name for path in (source / "labels").glob("*.txt")}:
            raise ValueError(f"{source}: label files do not match index.csv")
        box_count = 0
        frames = {}
        for name in names:
            label = Path(name).with_suffix(".txt").name
            path = source / "labels" / label
            raw = path.read_bytes()
            boxes = parse_labels(raw.decode(), path, pseudo=True)
            baseline = "".join(map(yolo_row, boxes))
            contents[relative / label] = baseline
            box_count += len(boxes)
            frames[name] = {"source_sha256": digest(raw), "baseline_sha256": digest(baseline.encode())}
        summary = json.loads((source / "summary.json").read_text())
        if (len(names), box_count) != (summary["frames"], summary["totals"]["final_boxes"]):
            raise ValueError(f"{source}: actual frame and box counts differ from summary.json")
        manifest[clip] = {
            "role": role, "source": run.as_posix(), "frames": frames, "boxes_before": box_count,
            "index_sha256": digest((folder / "index.csv").read_bytes()),
        }
    path = work / "manifest.json"
    content = json.dumps(manifest, indent=2) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path}: source changed since the baseline was frozen")
        for relative, baseline in contents.items():
            if (work / "baseline" / relative).read_text() != baseline:
                raise ValueError(f"{relative}: frozen baseline changed")
    else:
        for relative, baseline in contents.items():
            atomic_write(work / "baseline" / relative, baseline)
        atomic_write(path, content)


def load_clip(data, work, manifest, clip):
    info = manifest[clip]
    relative = Path(info["role"]) / clip
    folder = data / relative
    names = indexed_images(folder)
    if (names != list(info["frames"])
            or digest((folder / "index.csv").read_bytes()) != info["index_sha256"]):
        raise ValueError(f"{folder}: index changed since preparation")
    baseline = {}
    for name in names:
        path = work / "baseline" / relative / Path(name).with_suffix(".txt")
        content = path.read_bytes()
        if digest(content) != info["frames"][name]["baseline_sha256"]:
            raise ValueError(f"{path}: frozen baseline changed")
        baseline[name] = parse_labels(content.decode(), path)
    if sum(map(len, baseline.values())) != info["boxes_before"]:
        raise ValueError(f"{relative}: baseline box count differs from manifest")
    return folder, baseline


def reviewed_boxes(path, before):
    record = json.loads(path.read_text())
    if (type(record["rechecked"]) is not bool
            or type(record["needs_recheck"]) is not bool
            or (record["rechecked"] and not record["needs_recheck"])):
        raise ValueError(f"{path}: invalid second-pass status")
    boxes = {}
    for box_id, box in record["boxes"].items():
        if not (box_id in before or (box_id.startswith("new-") and box_id[4:].isascii()
                                    and box_id[4:].isdecimal())):
            raise ValueError(f"{path}: invalid box ID {box_id}")
        if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
            raise ValueError(f"{path}: invalid box values")
        boxes[box_id] = parse_labels(yolo_row(box), path)[0]
    return boxes, record["needs_recheck"], record["rechecked"]


def export(work, output, clips, *, eval_sample=False):
    rows = []
    results = {}
    pending = []
    for clip, (_, baseline) in clips.items():
        row = dict.fromkeys(FIELDS, 0)
        row["clip"] = clip
        relative = Path(CLIPS[clip][0]) / clip
        directory = work / "reviews" / relative
        ledger_path = work / "automatic_removals" / f"{clip}.json"
        automatic = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
        if automatic.keys() - baseline.keys():
            raise ValueError(f"{ledger_path}: frame outside the index")
        if {path.stem for path in directory.glob("*.json")} - {Path(name).stem for name in baseline}:
            raise ValueError(f"{directory}: review files outside the index")
        if clip == "eval" and eval_sample:
            if len(baseline) != 306:
                raise ValueError("The frozen eval sample requires the original 306-frame index")
            names = list(baseline)
            baseline = {name: baseline[name] for name in (names[round(i * 305 / 149)] for i in range(150))}
        for name, baseline_boxes in baseline.items():
            stem = Path(name).stem
            review = directory / f"{stem}.json"
            if not review.is_file():
                pending.append(f"{clip}/{name}")
                continue
            before = {str(i): box for i, box in enumerate(baseline_boxes)}
            after, flagged, rechecked = reviewed_boxes(review, before)
            removed = set(automatic.get(name, []))
            if removed - before.keys() or removed & after.keys():
                raise ValueError(f"{review}: review conflicts with automatically removed box IDs")
            for box_id in removed:
                del before[box_id]
            if flagged and not rechecked:
                pending.append(f"{clip}/{name} (second pass)")
            row["boxes_before"] += len(before)
            row["added"] += len(after.keys() - before.keys())
            row["removed"] += len(before.keys() - after.keys())
            row["corrected"] += sum(before[key] != after[key] for key in before.keys() & after.keys())
            row["boxes_after"] += len(after)
            results[relative / f"{stem}.txt"] = "".join(map(yolo_row, after.values()))
        rows.append(row)
    if pending:
        raise ValueError(f"{len(pending)} frames awaiting review, starting with {', '.join(pending[:5])}")
    expected = {output / "labels" / path for path in results}
    if set((output / "labels").rglob("*.txt")) - expected:
        raise ValueError(f"{output}: labels exist outside the canonical split")
    for path, content in results.items():
        atomic_write(output / "labels" / path, content)
    for row in rows:
        clip = row["clip"]
        folder = output / "labels" / CLIPS[clip][0] / clip
        count = sum(len(parse_labels(path.read_text(), path)) for path in folder.glob("*.txt"))
        if count != row["boxes_after"] or count != row["boxes_before"] + row["added"] - row["removed"]:
            raise ValueError(f"{folder}: exported counts do not reconcile")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(output / "label_edits.csv", stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare", help="Freeze and verify the baseline")
    actions.add_parser("status", help="Show review coverage")
    review = actions.add_parser("review", help="Open the local annotation editor")
    review.add_argument("clip", choices=CLIPS)
    review.add_argument("--recheck", action="store_true", help="Resume from the first frame awaiting a second pass")
    review.add_argument("--exported", type=Path, help="Inspect exported labels in read-only mode")
    export_parser = actions.add_parser("export", help="Validate reviews and export YOLO labels and edit counts")
    export_parser.add_argument("--output", type=Path)
    export_parser.add_argument("--eval-sample", action="store_true",
                               help="Export the frozen 150-frame eval sample and all A–D frames")
    args = parser.parse_args()
    work = args.work or args.data / "labels/review"
    try:
        if args.action == "prepare":
            prepare(args.data, work)
        manifest = json.loads((work / "manifest.json").read_text())
        if args.action == "review":
            if __package__:
                from .review_editor import edit_clip
            else:
                from review_editor import edit_clip

            folder, baseline = load_clip(args.data, work, manifest, args.clip)
            relative = Path(CLIPS[args.clip][0]) / args.clip
            edit_clip(folder, baseline, work / "reviews" / relative, args.recheck,
                      args.exported / "labels" / relative if args.exported else None)
            return
        clips = {clip: load_clip(args.data, work, manifest, clip) for clip in CLIPS}
        if args.action == "export":
            default_output = "labels/verified_first150" if args.eval_sample else "labels/verified"
            export(work, args.output or args.data / default_output, clips, eval_sample=args.eval_sample)
        else:
            for clip, (_, baseline) in clips.items():
                directory = work / "reviews" / CLIPS[clip][0] / clip
                reviewed = rechecked = flagged = 0
                for name, boxes in baseline.items():
                    path = directory / Path(name).with_suffix(".json")
                    if path.is_file():
                        _, needs_recheck, second_pass = reviewed_boxes(path, {str(i): box for i, box in enumerate(boxes)})
                        reviewed += 1
                        rechecked += second_pass
                        flagged += needs_recheck and not second_pass
                print(f"{clip}: {len(baseline)} frames, {manifest[clip]['boxes_before']} boxes, "
                      f"{reviewed} reviewed, {rechecked} rechecked, {flagged} awaiting a second pass ({manifest[clip]['source']})")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
