"""Exchange Label Studio tasks and reviewed JSON with the vehicle-label workflow."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .review_labels import CLIPS, atomic_write, digest, load_clip, parse_labels, reviewed_boxes, yolo_row
else:
    from review_labels import CLIPS, atomic_write, digest, load_clip, parse_labels, reviewed_boxes, yolo_row

CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <RectangleLabels name="vehicle" toName="image">
    <Label value="vehicle" background="#17a34a"/>
  </RectangleLabels>
  <Choices name="review_status" toName="image" choice="single">
    <Choice value="Needs second pass"/>
    <Choice value="Second pass complete"/>
  </Choices>
</View>
"""


def region(box_id, box):
    cx, cy, width, height = box
    return {
        "id": f"box-{box_id}", "type": "rectanglelabels",
        "from_name": "vehicle", "to_name": "image",
        "value": {
            "x": 100 * (cx - width / 2), "y": 100 * (cy - height / 2),
            "width": 100 * width, "height": 100 * height,
            "rotation": 0, "rectanglelabels": ["vehicle"],
        },
    }


def frame_data(clip, name, info):
    relative = (Path(info["role"]) / clip / name).as_posix()
    return {
        "image": "/data/local-files/?d=" + quote(relative),
        "clip": clip, "frame": name,
        "baseline": info["frames"][name]["baseline_sha256"],
    }


def make_tasks(work, manifest, clips, output):
    for clip, (_, frames) in clips.items():
        tasks = []
        info = manifest[clip]
        for name, baseline in frames.items():
            boxes = {str(i): box for i, box in enumerate(baseline)}
            path = review_path(work, info, clip, name)
            result = []
            if path.is_file():
                boxes, flagged, checked = reviewed_boxes(path, boxes)
                if flagged:
                    choice = "Second pass complete" if checked else "Needs second pass"
                    result.append({
                        "id": "frame-status", "from_name": "review_status", "to_name": "image",
                        "type": "choices", "value": {"choices": [choice]},
                    })
            result.extend(region(key, box) for key, box in boxes.items())
            tasks.append({
                "data": frame_data(clip, name, info),
                "predictions": [{"model_version": "frozen-vehicle-labels", "result": result}],
            })
        atomic_write(output / f"{clip}.json", json.dumps(tasks, separators=(",", ":")) + "\n")
    atomic_write(output / "labeling_config.xml", CONFIG)


def review_path(work, info, clip, name):
    return work / "reviews" / info["role"] / clip / Path(name).with_suffix(".json")


def same_box(left, right):
    return all(math.isclose(a, b, rel_tol=0, abs_tol=1e-9) for a, b in zip(left, right))


def read_annotation(results, baseline, previous, path):
    boxes = {}
    seen = set()
    choice = None
    for result in results:
        box_id = result["id"]
        if not isinstance(box_id, str) or not box_id or box_id in seen:
            raise ValueError(f"{path}: missing or duplicate region ID")
        seen.add(box_id)
        tag = (result["from_name"], result["to_name"], result["type"])
        value = result["value"]
        if tag == ("review_status", "image", "choices"):
            if choice is not None or value["choices"] not in (["Needs second pass"], ["Second pass complete"]):
                raise ValueError(f"{path}: invalid review status")
            choice = value["choices"][0]
            continue
        if (tag != ("vehicle", "image", "rectanglelabels")
                or value["rectanglelabels"] != ["vehicle"] or value.get("rotation", 0) != 0
                or result.get("image_rotation", 0) != 0):
            raise ValueError(f"{path}: expected an unrotated vehicle rectangle")
        x, y, w, h = (value[key] / 100 for key in ("x", "y", "width", "height"))
        box = parse_labels(yolo_row((x + w / 2, y + h / 2, w, h)), path)[0]
        key = box_id.removeprefix("box-")
        if box_id.startswith("box-") and (key in baseline or key in previous):
            if key in baseline and same_box(box, baseline[key]):
                box = baseline[key]
        else:
            key = f"new-{int(digest(box_id.encode()), 16)}"
        if key in boxes:
            raise ValueError(f"{path}: duplicate mapped box ID")
        boxes[key] = box
    return {
        "boxes": boxes, "needs_recheck": choice is not None,
        "rechecked": choice == "Second pass complete",
    }


def import_reviews(work, manifest, clips, exports):
    records = {}
    seen = set()
    for source in exports:
        for task in json.loads(source.read_text()):
            data = task["data"]
            clip, name = data["clip"], data["frame"]
            info = manifest[clip]
            baseline = clips[clip][1][name]
            expected = frame_data(clip, name, info)
            if any(data.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{source}: task does not match the frozen input: {clip}/{name}")
            path = review_path(work, info, clip, name)
            if path in seen:
                raise ValueError(f"{source}: duplicate task {clip}/{name}")
            seen.add(path)
            annotations = [
                item for item in task["annotations"]
                if not item.get("was_cancelled") and not item.get("skipped")
            ]
            if not annotations:
                continue
            if len(annotations) != 1:
                raise ValueError(f"{source}: choose one submitted annotation for {clip}/{name}")
            before = {str(i): box for i, box in enumerate(baseline)}
            previous = reviewed_boxes(path, before)[0] if path.is_file() else {}
            records[path] = read_annotation(annotations[0]["result"], before, previous, path)
    for path, record in records.items():
        atomic_write(path, json.dumps(record, indent=2) + "\n")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    tasks = actions.add_parser("tasks", help="Generate the labeling config and task JSON per clip")
    tasks.add_argument("--output", type=Path)
    responses = actions.add_parser("import-reviews", help="Apply submitted annotations from full JSON exports")
    responses.add_argument("exports", nargs="+", type=Path)
    args = parser.parse_args()
    work = args.work or args.data / "labels/review"
    try:
        manifest = json.loads((work / "manifest.json").read_text())
        clips = {clip: load_clip(args.data, work, manifest, clip) for clip in CLIPS}
        if args.action == "tasks":
            output = args.output or work / "label_studio"
            make_tasks(work, manifest, clips, output)
            print(f"{sum(len(frames) for _, frames in clips.values())} tasks written to {output}")
        else:
            count = import_reviews(work, manifest, clips, args.exports)
            print(f"{count} submitted annotations applied")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
