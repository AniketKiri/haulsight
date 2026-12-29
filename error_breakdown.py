"""Does the detector fail to find fish on new cameras, or does it find them and name the wrong species?

Test split, INT8 model, confidence 0.25, a prediction counts as finding a label at 50% overlap (any species).
Self-contained: does NOT import make_gallery (which loads yolo26n.pt and parses the CSV at import time).
Output: results/error_breakdown.csv and .md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import cv2
import pandas as pd

KNOWN = {"Human", "Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi"}
NOTE = ("**Correction, 29 December 2026:** the 42.2% below (cameras seen in training, found with the right species) was replaced by "
        "**48.0%**, mainly because the script behind this table counted 136 repeated labels as missed fish and left out 89 fish labelled \"Unknown\". "
        "The trained model did not change, but the new figures use a different compressed copy of it, which gives slightly different predictions. "
        "Source: [results/trust/fish_outcomes_int8.json]"
        "(https://github.com/AniketKiri/haulsight/blob/main/results/trust/fish_outcomes_int8.json). "
        "The 34.9% (cameras never seen in training) was replaced by **34.3%**, from the same source. The label counts explain little of "
        "that change: this group had no repeated labels and 3 fish labelled \"Unknown\".")


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = w * h if w > 0 and h > 0 else 0.0
    denom = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / denom if denom > 0 else 0.0


def match(truth, pred, iou_thresh: float = 0.5):
    """Pair predictions with labels, most confident first. Returns (pairs, unmatched_truth)."""
    left, pairs = list(truth), []
    for p in sorted(pred, key=lambda x: -x[2]):
        m = max(left, key=lambda t: iou(t[1], p[1]), default=None)
        if m and iou(m[1], p[1]) >= iou_thresh:
            left.remove(m)
        else:
            m = None
        pairs.append((p, m))
    return pairs, left


def main() -> None:
    from ultralytics import YOLO, settings
    settings.update({"sync": False})

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/fish/weights/best_int8_openvino_model")
    ap.add_argument("--csv", default="data/fishnet_labels/foid_labels_v100.csv")
    ap.add_argument("--plan", default="data/adapt/plan.json")
    ap.add_argument("--images", default="data/fishnet/images/test")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    boxes = defaultdict(list)
    with open(a.csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label_l1"] not in ("No fish", "Water", "Unknown"):
                lbl = r["label_l1"] if r["label_l1"] in KNOWN else "OTHER"
                boxes[r["img_id"]].append((lbl, [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]))

    with open(a.plan, encoding="utf-8") as f:
        plan = json.load(f)
    seen = {os.path.splitext(os.path.basename(p))[0] for p in plan["seen"]}
    model = YOLO(a.weights, task="detect")

    n = Counter()
    for path in sorted(glob.glob(f"{a.images}/*.jpg")):
        img_id = os.path.splitext(os.path.basename(path))[0]
        group = "seen in training" if img_id in seen else "never seen"
        res = model.predict(cv2.imread(path), conf=a.conf, device="cpu", verbose=False)[0]
        pred = [(res.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf))
                for b in res.boxes if res.names[int(b.cls)] != "Human"]
        pairs, left = match([t for t in boxes[img_id] if t[0] != "Human"], pred)
        for p, m in pairs:
            n[group, "none" if not m else "right" if m[0] == p[0] else "wrong"] += 1
        n[group, "missed"] += len(left)
        n[group, "images"] += 1

    rows = []
    for g in ("seen in training", "never seen"):
        r_ok, w_sp, n_fp, m_fn = (n[g, k] for k in ("right", "wrong", "none", "missed"))
        rows.append({
            "Cameras": g,
            "Images": n[g, "images"],
            "Labelled fish": r_ok + w_sp + m_fn,
            "Found": f"{(r_ok + w_sp) / max(r_ok + w_sp + m_fn, 1):.1%}",
            "Right species, of those found": f"{r_ok / max(r_ok + w_sp, 1):.1%}",
            "Found with the right species": f"{r_ok / max(r_ok + w_sp + m_fn, 1):.1%}",
            "Predictions with no matching label": f"{n_fp / max(r_ok + w_sp + n_fp, 1):.1%}",
        })
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv("results/error_breakdown.csv", index=False)
    with open("results/error_breakdown.md", "w", encoding="utf-8") as f:
        f.write(NOTE + "\n\n" + df.to_markdown(index=False) + "\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
