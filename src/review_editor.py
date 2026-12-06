"""OpenCV editor for one indexed clip."""

import json
from pathlib import Path

import cv2

if __package__:
    from .review_labels import atomic_write, parse_labels, reviewed_boxes
else:
    from review_labels import atomic_write, parse_labels, reviewed_boxes


class Editor:
    window = "Vehicle label review"

    def __init__(self, folder, baseline, directory, recheck, exported):
        self.folder = folder
        self.baseline = baseline
        self.directory = directory
        self.recheck = recheck
        self.exported = exported
        self.names = list(baseline)
        self.position = 0
        self.marked = {name for name in self.names if self.path(name).is_file()}
        if not exported:
            if recheck:
                pending = (name for name in self.names if name in self.marked and self.needs_recheck(name))
            else:
                pending = (name for name in self.names if name not in self.marked)
            self.position = self.names.index(next(pending, self.names[0]))
        self.load()

    def path(self, name):
        return self.directory / Path(name).with_suffix(".json")

    def needs_recheck(self, name):
        record = json.loads(self.path(name).read_text())
        return record.get("needs_recheck", False) and not record["rechecked"]

    def load(self):
        self.name = self.names[self.position]
        self.image = cv2.imread(str(self.folder / self.name))
        if self.image is None:
            raise ValueError(f"Cannot decode {self.folder / self.name}")
        self.height, self.width = self.image.shape[:2]
        self.before = {str(i): box for i, box in enumerate(self.baseline[self.name])}
        self.boxes = self.before.copy()
        self.flagged = self.rechecked = False
        if self.exported:
            path = self.exported / Path(self.name).with_suffix(".txt")
            boxes = parse_labels(path.read_text(), path)
            self.boxes = {str(i): box for i, box in enumerate(boxes)}
        elif self.name in self.marked:
            self.boxes, self.flagged, self.rechecked = reviewed_boxes(self.path(self.name), self.before)
        self.viewport = (0, 0, self.width, self.height)
        self.cursor = (0, 0)
        self.selected = None
        self.drag = None
        self.dirty = False
        self.show = "edited"

    def source_point(self, x, y):
        left, top, width, height = self.viewport
        return (
            min(left + width, max(left, left + round(x / self.scale))),
            min(top + height, max(top, top + round(y / self.scale))),
        )

    def zoom(self, step):
        left, top, width, height = self.viewport
        new_width = min(self.width, max(self.width // 16, round(width * step)))
        new_height = min(self.height, max(self.height // 16, round(height * step)))
        x, y = self.cursor
        left = min(self.width - new_width, max(0, round(x - (x - left) * new_width / width)))
        top = min(self.height - new_height, max(0, round(y - (y - top) * new_height / height)))
        self.viewport = (left, top, new_width, new_height)

    def mouse(self, event, x, y, flags, _):
        self.cursor = self.source_point(x, y)
        if self.show != "edited" or self.exported:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            px, py = self.cursor[0] / self.width, self.cursor[1] / self.height
            candidates = [
                (w * h, box_id) for box_id, (cx, cy, w, h) in self.boxes.items()
                if abs(px - cx) <= w / 2 and abs(py - cy) <= h / 2
            ]
            self.selected = min(candidates)[1] if candidates else None
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.drag = self.cursor
        elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
            x1, x2 = sorted((self.drag[0], self.cursor[0]))
            y1, y2 = sorted((self.drag[1], self.cursor[1]))
            self.drag = None
            if x1 == x2 or y1 == y2:
                return
            if self.selected is None:
                index = 0
                while f"new-{index}" in self.boxes:
                    index += 1
                self.selected = f"new-{index}"
            self.boxes[self.selected] = (
                (x1 + x2) / (2 * self.width), (y1 + y2) / (2 * self.height),
                (x2 - x1) / self.width, (y2 - y1) / self.height,
            )
            self.dirty = True

    def display_point(self, point):
        left, top, _, _ = self.viewport
        return round((point[0] - left) * self.scale), round((point[1] - top) * self.scale)

    def render(self):
        left, top, width, height = self.viewport
        self.scale = min(1280 / width, 760 / height)
        frame = cv2.resize(self.image[top:top + height, left:left + width], None,
                           fx=self.scale, fy=self.scale)
        boxes = self.before if self.show == "baseline" else self.boxes
        if self.show != "hidden":
            for box_id, (x, y, w, h) in boxes.items():
                color = (0, 220, 0)
                if self.show == "edited" and not self.exported:
                    if box_id == self.selected:
                        color = (0, 255, 255)
                    elif box_id not in self.before:
                        color = (255, 200, 0)
                    elif self.before[box_id] != self.boxes[box_id]:
                        color = (0, 150, 255)
                start = self.display_point(((x - w / 2) * self.width, (y - h / 2) * self.height))
                end = self.display_point(((x + w / 2) * self.width, (y + h / 2) * self.height))
                cv2.rectangle(frame, start, end, color, 1)
        if self.drag is not None:
            cv2.rectangle(frame, self.display_point(self.drag), self.display_point(self.cursor),
                          (0, 255, 255), 1)
        status = "unsaved" if self.dirty else "reviewed" if self.name in self.marked else "pending"
        if self.flagged:
            status += " / rechecked" if self.rechecked and not self.dirty else " / check again"
        if self.exported:
            status = "exported / read only"
        frame = cv2.copyMakeBorder(frame, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        title = f"{self.name}  {self.position + 1}/{len(self.names)}  {self.show}  {status}"
        cv2.putText(frame, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return frame

    def save(self):
        checked = self.recheck or (self.rechecked and not self.dirty)
        record = {"boxes": self.boxes, "needs_recheck": self.flagged,
                  "rechecked": self.flagged and checked}
        atomic_write(self.path(self.name), json.dumps(record, indent=2) + "\n")
        self.marked.add(self.name)
        self.rechecked = record["rechecked"]
        self.dirty = False

    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        print("a/d previous/next | +/- zoom at pointer | 0 reset | b overlay mode | q quit")
        if not self.exported:
            print("Right-click select, left-drag add/replace | c clear selection | x delete")
            print("f flag for second pass | s save as reviewed | u reload frame")
        # Account for the status bar when mapping pointer coordinates to the image.
        cv2.setMouseCallback(self.window, lambda e, x, y, f, p: self.mouse(e, x, y - 30, f, p))
        try:
            while True:
                cv2.imshow(self.window, self.render())
                key = cv2.waitKey(30) & 0xff
                if key == ord("q") or cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    if self.dirty:
                        print(f"Unsaved changes for {self.name} were not recorded.")
                    break
                if key in (ord("a"), ord("d")):
                    if self.dirty:
                        print("Save (s) or reload (u) before changing frames.")
                    else:
                        delta = -1 if key == ord("a") else 1
                        viewport = self.viewport
                        size = (self.width, self.height)
                        self.position = min(len(self.names) - 1, max(0, self.position + delta))
                        self.load()
                        if size == (self.width, self.height):
                            self.viewport = viewport
                elif key == ord("b"):
                    modes = ("edited", "baseline", "hidden")
                    self.show = modes[(modes.index(self.show) + 1) % len(modes)]
                elif key in (ord("+"), ord("="), ord("-")):
                    self.zoom(1.5 if key == ord("-") else 1 / 1.5)
                elif key == ord("0"):
                    self.viewport = (0, 0, self.width, self.height)
                elif not self.exported:
                    if key == ord("x") and self.selected is not None:
                        del self.boxes[self.selected]
                        self.selected = None
                        self.dirty = True
                    elif key == ord("c"):
                        self.selected = None
                    elif key == ord("u"):
                        self.load()
                    elif key == ord("f"):
                        self.flagged = not self.flagged
                        self.dirty = True
                    elif key == ord("s"):
                        self.save()
        finally:
            cv2.destroyAllWindows()


def edit_clip(folder, baseline, directory, recheck, exported):
    Editor(folder, baseline, directory, recheck, exported).run()
