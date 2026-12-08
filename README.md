# Food Recognition + Calorie Estimation

Point a camera at a table and the system recognises the foods and
drinks on it live, works out a portion size for each one from its box
size, and adds up the meal's calories on a live plate board.

## How it works

YOLOv8n (OpenCV DNN, single 640 pass) detects COCO food/drink
classes — banana, apple, sandwich, orange, broccoli, carrot, hot dog,
pizza, donut, cake, bowl, wine glass, cup, bottle. A centroid tracker
holds each item (same class, nearest centroid within 60 px); an item
joins the plate only after 2.0 s of continuous presence, so a flicker
never counts, and leaving the frame takes it off the live plate.

Each counted item gets a demo calorie value per typical serving from
a documented table (a salad bowl 180 kcal, a glass of red wine
125 kcal, a pizza slice 285 kcal...), scaled by a measured portion
factor from its box area against a per-class reference area:

- SMALL (box < 0.7x reference): 0.75x kcal
- MEDIUM (0.7x–1.4x): 1.0x kcal
- LARGE (box > 1.4x reference): 1.25x kcal

Reference areas are measured on the demo clip (bowl 31,630 /
wine glass 27,063 / bottle 7,004 / cup 17,036 px² means in the fitted
1280x524 frame) and the other classes use the same scale. The live
plate board shows every item with its kcal, the running meal total,
and per-category counts (fruit / mains / sweet / drinks / salad).

## The calorie table is a demo table, not a nutrition database

The values are typical servings, recognition is by COCO class, and a
salad bowl and a soup bowl read the same. A "Water bottle" is 0 kcal.
This is an estimate for a health app's front end, never a dietitian's
measurement.

## Demo results

### Real footage — restaurant table full of food (Pexels 5101164)

A restaurant table with two salad bowls, two glasses of red wine, a
glass carafe, a small cup and flatbread; slow push-in, 10.7 s looped
3x to 30 s. `food-recognition-calorie-estimation-demo.mp4` (30 s,
900 frames, 300 detection rounds):

- 5,859 food detections summed; 17 items counted onto the plate,
  11 removed, **peak meal total 615 kcal, final 580 kcal**
- At 2.0 s the plate reads: 2x Salad bowl MEDIUM 180, Red wine
  MEDIUM 125, Red wine SMALL 95, Coffee SMALL 35, 3x Water bottle
  0 kcal = 615 kcal
- The carafe and the vase behind it both read as "bottle", and the
  tall thin bottle boxes breathe in area (3,826–12,463 px²), so the
  same carafe is tracked as three bottle tracks across the run and
  flips SMALL / MEDIUM / LARGE — the 0 kcal value means the total
  is unaffected, but the bottle count is by COCO class, not by
  distinct physical object
- The small cup is detected in only 45% of rounds (it sits half
  behind a wine glass), so it is removed and re-added three times
  across the 30 s
- At both loop points (10.7 s, 21.5 s) the bowl and wine tracks are
  lost — the camera has moved, so the boxes jump more than the
  60 px match gate — and are re-counted ~1.5 s later; the peak
  total is unaffected (same items, same kcal), but the 17 counted
  overstates the distinct items
- One 3-frame false read (salad leaves as "broccoli") never counted
  — the 2.0 s dwell gate did its job

### Simulation (logic check only — not the demo)

Rendered table: 13 foods are placed over time, one sandwich is
picked up again at 20 s. Same pipeline, same thresholds:

- **13 items counted, each exactly once; 1 removed** (the sandwich
  at 21.5 s = 20.0 s leave + 1.5 s gap); peak meal total 1,645 kcal,
  final 1,455 kcal — the arithmetic checks out exactly
- Every ADDED event lands exactly 2.0 s after its item appears
  (the dwell gate, verified)
- Portion bands verified directly on `portion_for`: bowl 32,000 px²
  -> MEDIUM, 10,000 -> SMALL, 50,000 -> LARGE

## Honest limits

- Recognition is by COCO class with a demo calorie table. It cannot
  tell salad from soup, red wine from grape juice, or a water carafe
  from a bottle.
- Portions come from box area, which depends on viewpoint and
  distance — a tall thin item (a carafe) has an unstable portion.
- Track fragmentation (occlusion, the loop point, a flickering
  detection) re-counts an item, so "items counted" overstates
  distinct items on a long or looped clip; the meal total is
  unaffected when the same item re-counts at the same kcal.
- Only the 14 COCO food/drink classes are recognised. Flatbread,
  rice, and anything without a COCO class reads as nothing.

## Bugs found and fixed during verification

1. **Duplicate sandwich in simulation.** The rendered sandwich had
   a diagonal line drawn across it in a different colour, which
   split its colour region into two contours — two sandwiches.
   The line was removed.
2. **Duplicate broccoli in simulation.** The salad drawn inside the
   rendered bowl used exactly the broccoli colour (30,180,30), so
   the bowl's salad read as a second broccoli. The salad green was
   changed.
3. **The cup never counted in simulation.** Its contour area
   (729 px²) sat below the sim source's 800 px² floor. The floor
   is now 500.
4. **The broccoli's three circles touched at single points** and
   split into two contours on some frames. The circles now overlap
   solidly.
5. **Rendering collisions.** Box labels ran off the top and right
   edges and the "+ N more" line overwrote the timestamp line
   ("t 2 5.0 s"). Labels are now placed greedily with collision
   nudging and canvas clamping, and the overflow note is appended
   to the plate list instead.

## Run it

```
pip install -r requirements.txt
python food_recognition_calorie.py                  # file picker
python food_recognition_calorie.py --source pick
python food_recognition_calorie.py --source table.mp4
python food_recognition_calorie.py --source 0       # webcam
python food_recognition_calorie.py --simulate --max-seconds 30 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the timestamped
event log to `output_events.log` and the final counters to
`output_summary.txt` next to it. `yolov8n.onnx` (12.8 MB) ships in this
folder; if it is missing, the script exports it from `yolov8n.pt`
(Ultralytics, downloaded once) automatically.
