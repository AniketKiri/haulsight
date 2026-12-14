"""Does the detector fail to find fish on new cameras, or does it find them and name the wrong species?

Test split, INT8 model, confidence 0.25, a prediction counts as finding a label at 50% overlap (any species).
Needs data/adapt/plan.json from adapt_cameras.py. Output: results/error_breakdown.csv and .md
"""
import glob, os
from collections import Counter
import cv2, pandas as pd
from make_gallery import CONF, boxes, match, model, seen

n = Counter()
for f in sorted(glob.glob("data/fishnet/images/test/*.jpg")):
    i = os.path.splitext(os.path.basename(f))[0]; g = "seen in training" if i in seen else "never seen"
    r = model.predict(cv2.imread(f), conf=CONF, device="cpu", verbose=False)[0]
    pred = [(r.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes if r.names[int(b.cls)] != "Human"]
    pairs, left = match([t for t in boxes[i] if t[0] != "Human"], pred)
    for p, m in pairs: n[g, "none" if not m else "right" if m[0] == p[0] else "wrong"] += 1
    n[g, "missed"] += len(left); n[g, "images"] += 1
rows = []
for g in ("seen in training", "never seen"):
    R, W, N, M = (n[g, k] for k in ("right", "wrong", "none", "missed"))
    rows.append({"Cameras": g, "Images": n[g, "images"], "Labelled fish": R + W + M, "Found": f"{(R + W) / (R + W + M):.1%}",
                 "Right species, of those found": f"{R / (R + W):.1%}", "Found with the right species": f"{R / (R + W + M):.1%}",
                 "Predictions with no matching label": f"{N / (R + W + N):.1%}"})
df = pd.DataFrame(rows); df.to_csv("results/error_breakdown.csv", index=False)
open("results/error_breakdown.md", "w").write(df.to_markdown(index=False) + "\n"); print(df.to_string(index=False))
