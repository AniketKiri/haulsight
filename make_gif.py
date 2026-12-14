"""Turn the review clip into a small GIF for the README.

The pipeline's own blur can miss people. Before publishing, --csv also blurs every person that Fishnet's
human annotators marked, so the GIF is safer than the raw pipeline output. Still check each frame by eye.

Example:
    python make_gif.py --csv data/fishnet_labels/foid_labels_v100.csv --seq 4691 --first 10
"""
import argparse, csv, os
import cv2
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="results/event/review_clip.mp4")
ap.add_argument("--out", default="results/event/review_clip.gif")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--step", type=int, default=2, help="keep every n-th frame")
ap.add_argument("--csv", help="Fishnet labels CSV, for the extra blur")
ap.add_argument("--seq", default="4691")
ap.add_argument("--first", type=int, default=10, help="index of the clip frame where the review clip starts")
a = ap.parse_args()

people = {}
if a.csv:
    rows = [r for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8")) if r["seq_id"] == a.seq]
    for r in rows:
        if r["label_l1"] == "Human": people.setdefault(int(r["frame_id"]), []).append([int(float(r[k])) for k in ("x_min", "y_min", "x_max", "y_max")])
    order = sorted({int(r["frame_id"]) for r in rows})

cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 5
frames, n = [], 0
while True:
    ok, f = cap.read()
    if not ok: break
    if a.csv:
        soft = cv2.GaussianBlur(f, (61, 61), 0)
        for x1, y1, x2, y2 in people.get(order[a.first + n], []):
            x1, y1 = max(x1 - 15, 0), max(y1 - 15, 0); f[y1:y2 + 15, x1:x2 + 15] = soft[y1:y2 + 15, x1:x2 + 15]
    if n % a.step == 0:
        h = round(f.shape[0] * a.width / f.shape[1])
        frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(f, (a.width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
    n += 1
frames = [f.quantize(96, dither=Image.Dither.NONE) for f in frames]
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=round(1000 * a.step / fps), loop=0, optimize=True)
print(f"{a.out}: {len(frames)} frames, {os.path.getsize(a.out)/1e6:.1f} MB")
