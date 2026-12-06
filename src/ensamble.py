"""Read and cluster pseudo-label boxes from multiple detectors."""

from pathlib import Path


def read_labels(path: Path):
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 6:
            continue
        cx, cy, w, h, conf = map(float, p[1:6])
        boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf))
    return boxes


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cluster(per_model, thr):
    """per_model: {model: [boxes]}. Greedy confidence-based clustering with at most one box per model."""
    allb = [(b[4], m, b) for m, bs in per_model.items() for b in bs]
    allb.sort(key=lambda t: -t[0])
    clusters = []  # {"models": set, "boxes": [..], "mean": box}
    for _, m, b in allb:
        best, best_iou = None, thr
        for c in clusters:
            if m in c["models"]:
                continue
            v = iou(c["mean"], b)
            if v >= best_iou:
                best, best_iou = c, v
        if best is None:
            clusters.append({"models": {m}, "boxes": [b], "mean": b})
        else:
            best["models"].add(m)
            best["boxes"].append(b)
            ws = [x[4] for x in best["boxes"]]
            sw = sum(ws)
            best["mean"] = tuple(sum(x[i] * x[4] for x in best["boxes"]) / sw for i in range(4)) + (sw / len(ws),)
    return clusters
