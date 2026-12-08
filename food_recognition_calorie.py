#!/usr/bin/env python3
"""
Food Recognition + Calorie Estimation -- what is on the plate, and what it costs
================================================================================

YOLOv8n (OpenCV DNN) recognises the foods and drinks on a table live --
COCO food/drink classes only -- and each recognised item is given a
demo calorie value per typical serving, scaled by a measured portion
factor from its box size (SMALL 0.75x / MEDIUM 1.0x / LARGE 1.25x
against per-class reference areas measured on the demo clip, see
README). A centroid tracker holds each item; an item joins the plate
only after 2.0 s of continuous presence (the dwell gate reused from
self-checkout-item-recognition, so a flicker never bills you), and
leaving the frame takes it off the live plate. The live plate board
shows every item with its portion and kcal, the running meal total,
and per-category counts (fruit / mains / sweet / drinks / salad).

The calorie table is a DEMO table, not a nutrition database: the
values are typical servings (a salad bowl 180 kcal, a glass of red
wine 125 kcal, a pizza slice 285 kcal...), recognition is by COCO
class, and a salad bowl and a soup bowl read the same. The README
states this plainly -- this is an estimate for a health app's
front end, never a dietitian's measurement.

Weights: ``yolov8n.onnx`` next to this script (12.8 MB, ships in this
folder). If it is missing, the script tries to export it from
``yolov8n.pt`` with Ultralytics (downloading the .pt if needed) and
otherwise exits with instructions.

Simulation mode (``--simulate``) renders a table and places food
items on it over time (pizza, sandwich, apple, banana, donut, cake,
orange, broccoli, carrot, hot dog, a salad bowl, a wine glass and a
cup -- one item is picked up again at ~20 s). The items are flat
solid colours, and the simulation's food source finds them by exact
colour match -- the tracking, dwell, portion and calorie logic are
the exact same code as real mode, and the detector never sees the
simulation's ground truth. Simulation is an internal logic check;
the delivered demo is real footage (see README).

Examples
--------
    python food_recognition_calorie.py                 (opens a file picker)
    python food_recognition_calorie.py --source pick   (same picker, explicit)
    python food_recognition_calorie.py --source table.mp4
    python food_recognition_calorie.py --source 0      (webcam)
    python food_recognition_calorie.py --simulate --max-seconds 30 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final counters
to ``output_summary.txt`` next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import urllib.request

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout (the output video is always 1280x720)
# ---------------------------------------------------------------------------
W, H = 1280, 720
TITLE_H = 46
PANEL_H = 150                     # stats panel at the bottom
VIDEO_W, VIDEO_H = W, H - TITLE_H - PANEL_H
BG = (24, 26, 32)
PANEL_BG = (32, 35, 46)
WHITE = (255, 255, 255)
GREY = (160, 166, 178)
GREEN = (90, 200, 90)
YELLOW = (60, 200, 240)
ORANGE = (60, 140, 255)
RED = (60, 60, 235)
CYAN = (230, 200, 60)

# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
DET_W, DET_H = 1280, 720          # detection runs on this frame size
DETECT_EVERY = 3                  # run YOLO every 3rd frame (10 fps)
CONF = 0.40
NMS_THRESH = 0.45
COUNT_DWELL = 2.0                 # seconds of continuous presence to count
TRACK_GAP = 1.5                   # seconds a track survives without a hit
PT_URL = ("https://github.com/ultralytics/assets/releases/"
          "download/v8.2.0/yolov8n.pt")

# Demo calorie table: COCO class -> (display name, kcal per typical
# serving, category). Values are typical servings, NOT a nutrition
# database -- see the README. Only these classes are counted.
CALORIES = {
    "banana":    ("Banana", 105, "fruit"),
    "apple":     ("Apple", 95, "fruit"),
    "orange":    ("Orange", 62, "fruit"),
    "sandwich":  ("Sandwich", 250, "mains"),
    "hot dog":   ("Hot dog", 290, "mains"),
    "pizza":     ("Pizza slice", 285, "mains"),
    "donut":     ("Donut", 195, "sweet"),
    "cake":      ("Cake slice", 350, "sweet"),
    "broccoli":  ("Broccoli", 55, "salad"),
    "carrot":    ("Carrot", 25, "salad"),
    "bowl":      ("Salad bowl", 180, "salad"),
    "wine glass": ("Red wine", 125, "drinks"),
    "cup":       ("Coffee", 45, "drinks"),
    "bottle":    ("Water bottle", 0, "drinks"),
}
FOOD_CLASSES = set(CALORIES)

# Reference box areas (px^2 in the fitted 1280x524 working frame) for
# the portion factor, measured on the demo clip (see README): bowl
# 31,630 / wine glass 27,063 / bottle 7,004 / cup 17,036 (means over
# 1 fps samples of the food-table clip, 8 Dec 2026); the other classes
# use the same scale (1280x720 areas x 0.53). A box < 0.7x its
# reference reads SMALL (0.75x kcal), > 1.4x reads LARGE (1.25x kcal),
# else MEDIUM (1.0x).
REF_AREA = {
    "banana": 4800, "apple": 4800, "orange": 4800,
    "sandwich": 16000, "hot dog": 13000, "pizza": 18500,
    "donut": 6400, "cake": 13000,
    "broccoli": 8000, "carrot": 4200, "bowl": 32000,
    "wine glass": 27000, "cup": 17000, "bottle": 7000,
}
COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"]


def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(PT_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(pt) or ".", "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloFoodDetector:
    """YOLOv8n food/drink detection through OpenCV DNN (single 640 pass)."""

    def __init__(self, weights_path):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))

    def detect(self, frame):
        """frame is a DET_W x DET_H image; returns [x, y, w, h, conf, class]."""
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (640, 640)), 1 / 255.0, (640, 640),
            swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()[0].T  # [8400, 84]: cx cy w h + 80 scores
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        keep = scores > CONF
        fh, fw = frame.shape[:2]
        boxes = []
        for (cx, cy, bw, bh), s, c in zip(out[keep, :4], scores[keep],
                                          classes[keep]):
            name = COCO[int(c)]
            if name not in FOOD_CLASSES:
                continue
            x = (cx - bw / 2) * fw / 640
            y = (cy - bh / 2) * fh / 640
            boxes.append([float(x), float(y), float(bw * fw / 640),
                          float(bh * fh / 640), float(s), name])
        if not boxes:
            return []
        idx = cv2.dnn.NMSBoxes([b[:4] for b in boxes],
                               [b[4] for b in boxes], CONF, NMS_THRESH)
        return [boxes[int(i)] for i in idx.flatten()] if len(idx) else []


# ---------------------------------------------------------------------------
# Simulation -- a table; foods are placed over time, one is picked up.
# Each food is one flat solid colour; the source matches it exactly.
# ---------------------------------------------------------------------------
SIM_COLOURS = {  # BGR -> COCO class
    (40, 40, 220): "apple",       # red circle
    (0, 200, 255): "banana",      # yellow ellipse
    (0, 140, 255): "orange",      # orange circle
    (30, 180, 30): "broccoli",    # green cloud
    (0, 110, 255): "carrot",      # deep-orange triangle
    (60, 120, 200): "pizza",      # red-orange slice
    (120, 190, 230): "sandwich",  # pale-tan rectangle
    (60, 60, 160): "donut",       # brown ring
    (200, 120, 220): "cake",      # pink rectangle
    (50, 90, 170): "hot dog",     # brown rounded bar
    (230, 220, 210): "bowl",      # pale bowl (salad inside is green)
    (200, 40, 180): "wine glass",  # purple glass
    (220, 200, 60): "cup",        # light-blue cup
}
SIM_ITEMS = [  # (class, centre x, centre y, size, appears at s, leaves at s)
    ("pizza", 300, 200, 95, 2.0, 99.0),
    ("sandwich", 640, 180, 110, 2.0, 20.0),
    ("apple", 950, 200, 55, 2.0, 99.0),
    ("banana", 300, 380, 100, 6.0, 99.0),
    ("donut", 640, 380, 70, 6.0, 99.0),
    ("orange", 950, 380, 60, 6.0, 99.0),
    ("cake", 300, 130, 90, 10.0, 99.0),
    ("broccoli", 640, 300, 80, 10.0, 99.0),
    ("carrot", 950, 130, 70, 10.0, 99.0),
    ("hot dog", 420, 300, 110, 14.0, 99.0),
    ("bowl", 820, 300, 120, 14.0, 99.0),
    ("wine glass", 1080, 300, 60, 14.0, 99.0),
    ("cup", 1080, 130, 55, 14.0, 99.0),
]


def _sim_colour(cls):
    for col, name in SIM_COLOURS.items():
        if name == cls:
            return col
    return (255, 255, 255)


def sim_food_boxes(frame):
    """Exact-colour food source for the rendered table."""
    boxes = []
    for col, name in SIM_COLOURS.items():
        lo = np.array([max(0, c - 4) for c in col], dtype=np.uint8)
        hi = np.array([min(255, c + 4) for c in col], dtype=np.uint8)
        mask = cv2.inRange(frame, lo, hi)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 500:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append([float(x), float(y), float(w), float(h), 1.0, name])
    return boxes


class TableSim:
    """Renders a wooden table; foods are placed over time, one leaves."""

    def __init__(self, w, h, fps=30):
        self.w, self.h = w, h
        self.fps = fps
        self.frame_idx = 0

    def frame(self):
        idx = self.frame_idx
        self.frame_idx += 1
        t = idx / self.fps
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (52, 96, 146)  # wooden table top
        for x in range(0, self.w, 160):  # plank seams
            cv2.line(img, (x, 0), (x, self.h), (40, 78, 122), 2)
        for cls, cx, cy, size, t0, t1 in SIM_ITEMS:
            if not (t0 <= t < t1):
                continue
            col = _sim_colour(cls)
            s = size
            if cls == "apple" or cls == "orange":
                cv2.circle(img, (cx, cy), s // 2, col, -1)
            elif cls == "banana":
                cv2.ellipse(img, (cx, cy), (s // 2, s // 4), -20, 0, 360,
                            col, -1)
            elif cls == "broccoli":
                # Circles overlap solidly: touching at a single point
                # splits the contour in two on some frames (a phantom
                # second broccoli). Centres 14 px apart, radii 20-22.
                for dx, dy, r in ((-14, 6, 20), (0, -8, 22), (14, 6, 20)):
                    cv2.circle(img, (cx + dx, cy + dy), r, col, -1)
            elif cls == "carrot" or cls == "pizza":
                pts = np.array([[cx - s // 2, cy - s // 3],
                                [cx + s // 2, cy - s // 3],
                                [cx, cy + s // 2]], dtype=np.int32)
                cv2.fillPoly(img, [pts], col)
            elif cls == "donut":
                cv2.circle(img, (cx, cy), s // 2, col, -1)
                cv2.circle(img, (cx, cy), s // 5, (52, 96, 146), -1)
            elif cls == "sandwich":
                # One solid rectangle: a drawn line across it would
                # split the colour into two contours (two sandwiches).
                cv2.rectangle(img, (cx - s // 2, cy - s // 3),
                              (cx + s // 2, cy + s // 3), col, -1)
            elif cls == "cake":
                cv2.rectangle(img, (cx - s // 2, cy - s // 3),
                              (cx + s // 2, cy + s // 3), col, -1)
                cv2.rectangle(img, (cx - s // 2, cy - s // 3),
                              (cx + s // 2, cy - s // 6), (240, 240, 240), -1)
            elif cls == "hot dog":
                cv2.ellipse(img, (cx, cy), (s // 2, s // 5), 0, 0, 360,
                            col, -1)
            elif cls == "bowl":
                cv2.ellipse(img, (cx, cy), (s // 2, s // 3), 0, 0, 360,
                            col, -1)
                # Salad green must NOT equal the broccoli colour
                # (30,180,30) or the bowl's salad reads as a broccoli.
                cv2.ellipse(img, (cx, cy - 4), (s // 3, s // 5), 0, 0, 360,
                            (90, 200, 60), -1)
            elif cls == "wine glass":
                cv2.ellipse(img, (cx, cy - 8), (s // 4, s // 3), 0, 0, 360,
                            col, -1)
                # Stem starts INSIDE the bowl: a 1 px seam would split
                # the glass into two contours on some frames.
                cv2.rectangle(img, (cx - 2, cy + 5),
                              (cx + 2, cy + s // 2), col, -1)
            elif cls == "cup":
                cv2.rectangle(img, (cx - s // 4, cy - s // 4),
                              (cx + s // 4, cy + s // 4), col, -1)
        return img


# ---------------------------------------------------------------------------
# Tracker + calorie logic -- shared by both modes
# ---------------------------------------------------------------------------
class FoodTrack:
    def __init__(self, tid, cls, box, t):
        self.id = tid
        self.cls = cls
        self.box = box
        self.first_seen = t
        self.last_seen = t
        self.areas = [box[2] * box[3]]
        self.counted = False
        self.portion = None
        self.kcal = 0

    def update(self, box, t):
        self.box = box
        self.last_seen = t
        self.areas.append(box[2] * box[3])
        if len(self.areas) > 30:
            self.areas.pop(0)


def portion_for(cls, area):
    """(portion label, factor) from box area vs the class reference."""
    ref = REF_AREA.get(cls, 20000)
    ratio = area / ref if ref > 0 else 1.0
    if ratio < 0.7:
        return "SMALL", 0.75
    if ratio > 1.4:
        return "LARGE", 1.25
    return "MEDIUM", 1.0


class CalorieAnalyser:
    """Centroid tracking + dwell gate + plate board + meal total."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.frames = 0
        self.det_rounds = 0
        self.total_detections = 0
        self.items_counted = 0
        self.items_removed = 0
        self.meal_total = 0
        self.peak_total = 0
        self.class_areas = {}      # cls -> [areas] (for the summary)
        self.class_counts = {}     # cls -> detections summed
        self.events = []
        self.last = None

    def _log(self, t, text):
        self.events.append((t, text))

    def _recompute_total(self):
        self.meal_total = sum(tr.kcal for tr in self.tracks.values()
                              if tr.counted)
        self.peak_total = max(self.peak_total, self.meal_total)

    def analyse(self, boxes, t, fresh=True):
        """boxes: [x, y, w, h, conf, class] in fitted-frame coords.

        fresh=True when boxes come from a new detection round; in real
        mode the detector runs every 3rd frame and the boxes are held
        between rounds, so only fresh calls count as detection rounds.
        """
        self.frames += 1
        if fresh:
            self.det_rounds += 1
        self.total_detections += len(boxes)
        for b in boxes:
            self.class_areas.setdefault(b[5], []).append(b[2] * b[3])
            self.class_counts[b[5]] = self.class_counts.get(b[5], 0) + 1

        # --- match detections to tracks (same class, nearest centroid) ---
        used = set()
        for box in boxes:
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            best, best_d = None, 60.0
            for tid, tr in self.tracks.items():
                if tid in used or tr.cls != box[5]:
                    continue
                tx, ty = (tr.box[0] + tr.box[2] / 2,
                          tr.box[1] + tr.box[3] / 2)
                d = math.hypot(cx - tx, cy - ty)
                if d < best_d:
                    best, best_d = tid, d
            if best is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = FoodTrack(tid, box[5], box[:4], t)
            else:
                used.add(best)
                self.tracks[best].update(box[:4], t)

        # --- drop stale tracks; count tracks that served their dwell ---
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if t - tr.last_seen > TRACK_GAP:
                if tr.counted:
                    self.items_removed += 1
                    name = CALORIES[tr.cls][0]
                    self._log(t, f"ITEM REMOVED: {name} "
                                 f"({tr.portion}, {tr.kcal} kcal)")
                del self.tracks[tid]
            elif (not tr.counted
                    and t - tr.first_seen >= COUNT_DWELL):
                tr.counted = True
                mean_area = float(np.mean(tr.areas))
                portion, factor = portion_for(tr.cls, mean_area)
                name, base, _cat = CALORIES[tr.cls]
                tr.portion = portion
                tr.kcal = int(round(base * factor / 5.0) * 5)
                self.items_counted += 1
                self._log(t, f"ITEM ADDED: {name} ({portion}, "
                             f"{tr.kcal} kcal)")
        self._recompute_total()

        live = [tr for tr in self.tracks.values() if tr.counted]
        cats = {}
        for tr in live:
            cat = CALORIES[tr.cls][2]
            cats[cat] = cats.get(cat, 0) + 1
        self.last = {"boxes": boxes, "live": live,
                     "tracks": list(self.tracks.values()),
                     "total": self.meal_total, "cats": cats, "t": t}
        return self.last

    def summary(self):
        lines = [
            "FOOD RECOGNITION + CALORIE ESTIMATION -- RUN SUMMARY",
            f"frames processed: {self.frames}",
            f"detection rounds: {self.det_rounds}",
            f"food detections (summed over rounds): {self.total_detections}",
            f"items counted onto the plate: {self.items_counted}",
            f"items removed from the plate: {self.items_removed}",
            f"peak meal total: {self.peak_total} kcal",
            f"final meal total: {self.meal_total} kcal",
            "mean box area per class (fitted 1280x524 frame):",
        ]
        for cls in sorted(self.class_areas):
            areas = self.class_areas[cls]
            lines.append(f"  {cls}: mean {float(np.mean(areas)):.0f} px^2 "
                         f"(n={len(areas)})")
        lines.append(f"events logged: {len(self.events)}")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Rendering + sources + main
# ---------------------------------------------------------------------------
def draw_canvas(video_frame, res, analyser, elapsed, mode_label):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), PANEL_BG, -1)
    cv2.putText(canvas, "FOOD RECOGNITION + CALORIE ESTIMATION",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, mode_label, (W - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

    # Video area: fit the frame, centred.
    vh, vw = video_frame.shape[:2]
    scale = min(VIDEO_W / vw, VIDEO_H / vh)
    nw, nh = int(vw * scale), int(vh * scale)
    resized = cv2.resize(video_frame, (nw, nh))
    ox = (VIDEO_W - nw) // 2
    oy = TITLE_H + (VIDEO_H - nh) // 2
    view = resized.copy()
    canvas[oy:oy + nh, ox:ox + nw] = view

    # Food boxes: green once counted (with kcal), grey while serving dwell.
    # Labels are placed greedily: above the box when there is room,
    # otherwise inside its top edge; a label that would collide with an
    # already-placed one is nudged down 24 px, and every label is
    # clamped inside the canvas.
    sx, sy = nw / vw, nh / vh
    track_by_pos = {}
    for tr in res["tracks"]:
        track_by_pos[(round(tr.box[0]), round(tr.box[1]))] = tr
    placed = []  # (x0, y0, x1, y1) of label backings already drawn
    for (x, y, w, h, s, cls) in sorted(res["boxes"],
                                       key=lambda b: b[2] * b[3],
                                       reverse=True)[:8]:
        tr = track_by_pos.get((round(x), round(y)))
        counted = tr is not None and tr.counted
        col = GREEN if counted else GREY
        x0, y0 = ox + int(x * sx), oy + int(y * sy)
        x1, y1 = ox + int((x + w) * sx), oy + int((y + h) * sy)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 2)
        name = CALORIES[cls][0]
        if counted and tr is not None:
            label = f"{name} - {tr.kcal} kcal"
        else:
            label = f"{name} ..."
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.55, 2)
        lx = min(max(x0, 4), W - tw - 12)
        ly = y0 - 6 if y0 - 26 >= TITLE_H else y0 + 20
        for (px0, py0, px1, py1) in placed:
            if lx < px1 and lx + tw + 8 > px0 and abs(ly - py0) < 24:
                ly = py1 + 20
        cv2.rectangle(canvas, (lx, ly - th - 4), (lx + tw + 8, ly + 4),
                      (0, 0, 0), -1)
        cv2.putText(canvas, label, (lx + 4, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        placed.append((lx, ly - th - 4, lx + tw + 8, ly + 4))
    for (x, y, w, h, s, cls) in sorted(res["boxes"],
                                       key=lambda b: b[2] * b[3],
                                       reverse=True)[8:]:
        tr = track_by_pos.get((round(x), round(y)))
        col = GREEN if (tr is not None and tr.counted) else GREY
        cv2.rectangle(canvas, (ox + int(x * sx), oy + int(y * sy)),
                      (ox + int((x + w) * sx), oy + int((y + h) * sy)),
                      col, 2)

    # Plate board + meal total panel.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    cv2.rectangle(canvas, (0, py), (W, py + 6), GREEN, -1)
    live = sorted(res["live"], key=lambda tr: -tr.kcal)
    cv2.putText(canvas, "ON THE PLATE:", (16, py + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    # Plate list as one wrapped line (up to 6 items, two rows); any
    # further items are noted at the end of the second row.
    rows = ["  ".join(f"{CALORIES[tr.cls][0]} {tr.kcal}"
                      for tr in live[:3]),
            "  ".join(f"{CALORIES[tr.cls][0]} {tr.kcal}"
                      for tr in live[3:6])]
    if len(live) > 6:
        rows[1] += f"  +{len(live) - 6} more"
    for i, row in enumerate(rows):
        if row:
            cv2.putText(canvas, row, (16, py + 72 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2)
    cv2.putText(canvas, f"MEAL TOTAL: {res['total']} kcal",
                (700, py + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, YELLOW, 2)
    cv2.putText(canvas, f"items: {len(live)}   counted: {analyser.items_counted}"
                f"   removed: {analyser.items_removed}",
                (700, py + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cats = res["cats"]
    cat_line = "  ".join(f"{k}: {v}" for k, v in sorted(cats.items()))
    cv2.putText(canvas, f"t = {elapsed:.1f} s    {cat_line}",
                (16, py + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)
    return canvas


def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def open_source(source):
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen.")
            sys.exit(0)
        source = path
    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    if not cap.isOpened():
        print(f"Could not open source: {source}")
        sys.exit(1)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered table instead of a camera/video")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true",
                    help="loop a short source until --max-seconds is reached")
    ap.add_argument("--weights", default=None,
                    help="path to yolov8n.onnx (default: next to the script)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    fps = 30
    sim = TableSim(VIDEO_W, VIDEO_H, fps) if args.simulate else None
    cap = None if args.simulate else open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else fps
    if not src_fps or src_fps <= 0:
        src_fps = fps
    step = max(1, round(src_fps / fps))  # sample the source at ~30 fps
    detector = None
    if not args.simulate:
        here = os.path.dirname(os.path.abspath(__file__))
        detector = YoloFoodDetector(
            args.weights or os.path.join(here, "yolov8n.onnx"))
    analyser = CalorieAnalyser()

    out_path = os.path.abspath(args.out)
    base, _ = os.path.splitext(out_path)
    events_path = base + "_events.log"
    summary_path = base + "_summary.txt"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    mode_label = "SIMULATION (logic check)" if args.simulate else "REAL MODE"

    n_out = 0
    max_frames = int(args.max_seconds * fps)
    src_idx = 0
    last_boxes = []
    det_frame = None
    while n_out < max_frames:
        if args.simulate:
            raw = sim.frame()
            t = n_out / fps
            boxes = sim_food_boxes(raw)
            res = analyser.analyse(boxes, t)
        else:
            ok, frame = cap.read()
            src_idx += 1
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    src_idx = 1
                    analyser._log(n_out / fps,
                                  "source looped -- trackers keep their "
                                  "history, waits restart at the loop point")
                if not ok:
                    break
            if (src_idx - 1) % step != 0:
                continue
            t = n_out / fps
            # Detect on a 1280x720 frame, every 3rd output frame.
            det_frame = cv2.resize(frame, (DET_W, DET_H))
            fresh = n_out % DETECT_EVERY == 0
            if fresh:
                last_boxes = detector.detect(det_frame)
            boxes = last_boxes
            raw = frame
        # Fit the frame into the video area (keeps aspect, no distortion).
        vh, vw = raw.shape[:2]
        scale = min(VIDEO_W / vw, VIDEO_H / vh)
        work = cv2.resize(raw, (int(vw * scale), int(vh * scale)))
        if not args.simulate:
            # Map detection boxes (1280x720) into fitted-frame coords.
            wh, ww = work.shape[:2]
            sx, sy = ww / DET_W, wh / DET_H
            boxes = [(x * sx, y * sy, w * sx, h * sy, s, c)
                     for (x, y, w, h, s, c) in boxes]
            res = analyser.analyse(boxes, t, fresh=fresh)
        canvas = draw_canvas(work, res, analyser, t, mode_label)
        writer.write(canvas)
        n_out += 1
        if not args.no_display:
            try:
                cv2.imshow("Food Recognition + Calorie Estimation", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
            except cv2.error:
                pass

    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    with open(events_path, "w") as f:
        for t, text in analyser.events:
            f.write(f"{t:6.1f}s  {text}\n")
    with open(summary_path, "w") as f:
        f.write(analyser.summary())
    print(analyser.summary())
    print(f"video:   {out_path}")
    print(f"events:  {events_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
