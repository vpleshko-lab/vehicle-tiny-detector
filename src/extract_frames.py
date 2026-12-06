"""
Вихід:
  data/train/A, B, C      3 fps
  data/val/D              5 fps
  data/eval/eval          10 fps (щільно, для time to first detection)

У кожній папці відео: 000000.jpg, ... та index.csv (filename, src_frame, time_s).
Загальні метадані: data/video_meta.json.

Використання:
  python extract_frames.py --root data
  python extract_frames.py --root data --fps A=2 B=2 C=2 D=5 eval=10
  python extract_frames.py --root data --only eval

"""
import argparse
import csv
import json
from pathlib import Path

import cv2

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi")
SPLIT = {"A": "train", "B": "train", "C": "train", "D": "val", "eval": "eval"}
DEFAULT_FPS = {"A": 3.0, "B": 3.0, "C": 3.0, "D": 5.0, "eval": 10.0}


def find_video(vdir: Path, name: str) -> Path:
    for ext in VIDEO_EXT:
        p = vdir / f"{name}{ext}"
        if p.exists():
            return p
    raise SystemExit(f"Didn't find the video '{name}' in {vdir} (searching {VIDEO_EXT})")


def extract(video_path: Path, out_dir: Path, target_fps: float, quality: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Didn't open {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if target_fps > src_fps:
        print(f"  ! target fps {target_fps} > fps video {src_fps:.2f}, take all frames")
        target_fps = src_fps

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    step = src_fps / target_fps
    next_pick = 0.0
    rows, idx, saved = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= next_pick - 1e-9:
            name = f"{saved:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            rows.append((name, idx, round(idx / src_fps, 4)))
            saved += 1
            next_pick += step
        idx += 1
    cap.release()

    with open(out_dir / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "src_frame", "time_s"])
        w.writerows(rows)

    return {
        "width": width,
        "height": height,
        "src_fps": round(src_fps, 3),
        "duration_s": round(idx / src_fps, 2),
        "target_fps": round(target_fps, 3),
        "frames_saved": saved,
    }


def parse_fps(items):
    fps = dict(DEFAULT_FPS)
    for it in items or []:
        k, v = it.split("=")
        if k not in SPLIT:
            raise SystemExit(f"Unknow video '{k}', acceptable: {list(SPLIT)}")
        fps[k] = float(v)
    return fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--fps", nargs="*", help="напр. A=2 D=5 eval=10")
    ap.add_argument("--only", nargs="*", choices=list(SPLIT))
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    root = Path(args.root)
    fps = parse_fps(args.fps)

    meta_path = root / "video_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    for name in args.only or list(SPLIT):
        video_dir = root / "raw" if (root / "raw").is_dir() else root
        vp = find_video(video_dir, name)
        split = SPLIT[name]
        print(f"[{name}] -> {split}/{name}  fps={fps[name]}")
        info = extract(vp, root / split / name, fps[name], args.quality)
        info["split"] = split
        meta[name] = info
        print(f"  {info['width']}x{info['height']}  {info['duration_s']}s  "
              f"src_fps={info['src_fps']}  frames: {info['frames_saved']}")

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nMetadata: {meta_path}")


if __name__ == "__main__":
    main()
