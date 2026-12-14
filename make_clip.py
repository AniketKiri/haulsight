"""Join the ordered frames of one Fishnet v1.0.0 sequence into a video clip for event_pipeline.py.

Fishnet frames are stills, but v1.0.0 numbers the frames within each sequence. The real time
between frames is not published, so --fps is a nominal playback rate, not a measured one.

Default sequence: 4691, from the official test split, with a camera that is not in the training split.
Example:
    python make_clip.py --csv data/fishnet_labels/foid_labels_v100.csv
"""
import argparse, csv, os
import cv2
from fetch_fishnet import fetch, load_index

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--seq", default="4691")
ap.add_argument("--fps", type=float, default=5)
ap.add_argument("--images", default="data/clip_frames")
ap.add_argument("--out", default="data/clip_seq4691.mp4")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
frames = {r["img_id"]: int(r["frame_id"]) for r in rows if r["seq_id"] == a.seq}
if not frames: raise SystemExit(f"No sequence {a.seq}")
cams = {r["cam_id"] for r in rows if r["seq_id"] == a.seq}
in_train = any(r["cam_id"] in cams and r["train"] == "True" for r in rows)
splits = {s for r in rows if r["seq_id"] == a.seq for s in ("train", "val", "test") if r[s] == "True"}
os.makedirs(a.images, exist_ok=True)
idx = load_index()
for i in frames: fetch(idx[i], a.images)
out = None
for i in sorted(frames, key=frames.get):
    im = cv2.imread(f"{a.images}/{i}.jpg")
    if out is None:
        size = im.shape[1], im.shape[0]
        out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, size)
    out.write(im if (im.shape[1], im.shape[0]) == size else cv2.resize(im, size))
out.release()
print(f"{a.out}: {len(frames)} frames ({min(frames.values())}-{max(frames.values())}), {a.fps} fps nominal, "
      f"split {splits}, camera {cams}, camera in training split: {in_train}")
