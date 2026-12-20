"""Save every detection (conf >= 0.001) and every ground-truth box for val, seen-test and unseen-test.

    python -m haulsight.trust.predict --model fp32      # PyTorch best.pt on GPU
    python -m haulsight.trust.predict --model int8      # OpenVINO INT8 on CPU
Outputs: results/trust/preds_<model>_<split>.parquet, results/trust/gt_<split>.parquet, results/trust/preds_meta.json
Boxes are pixel x1,y1,x2,y2 in the original image.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from PIL import Image

from haulsight.trust.common import FP32_PT, INT8_OV, OUT, WORK, camera_map, provenance, read_labels, splits, stem

MODELS = {"fp32": (FP32_PT, "0"), "int8": (INT8_OV, "cpu")}
SPLITS = ("val", "seen_test", "unseen_test")


def ground_truth(files, cam):
    """Ground-truth boxes with exact duplicate label lines removed, as Ultralytics does when it loads labels
    (the Fishnet CSV lists some boxes twice under different bbox_id values)."""
    rows = []
    for p in files:
        w, h = Image.open(p).size
        for c, x, y, bw, bh in read_labels(p, dedupe=True):
            rows.append({"image_id": stem(p), "camera": cam[stem(p)], "cls": int(c), "x1": (x - bw / 2) * w,
                         "y1": (y - bh / 2) * h, "x2": (x + bw / 2) * w, "y2": (y + bh / 2) * h, "img_w": w, "img_h": h})
    return pd.DataFrame(rows, columns=["image_id", "camera", "cls", "x1", "y1", "x2", "y2", "img_w", "img_h"])


def predict(weights, device, files, cam):
    from ultralytics import YOLO
    model, rows = YOLO(weights, task="detect"), []
    os.makedirs(WORK, exist_ok=True)
    lst = os.path.join(WORK, "predict_list.txt")
    open(lst, "w").write("\n".join(files) + "\n")
    for r in model.predict(lst, stream=True, conf=0.001, imgsz=640, device=device, max_det=300, verbose=False):
        b = r.boxes
        for (x1, y1, x2, y2), c, s in zip(b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()):
            rows.append({"image_id": stem(r.path), "camera": cam[stem(r.path)], "cls": int(c), "conf": float(s),
                         "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)})
    return pd.DataFrame(rows, columns=["image_id", "camera", "cls", "conf", "x1", "y1", "x2", "y2"])


if __name__ == "__main__":
    from haulsight.trust.common import git_commit
    git_commit()  # record the code version before this run writes anything
    from ultralytics import settings
    settings.update({"sync": False})
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="fp32")
    a = ap.parse_args()
    sp, cam = splits(), camera_map()
    os.makedirs(OUT, exist_ok=True)
    weights, device = MODELS[a.model]
    meta_path = os.path.join(OUT, "preds_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for s in SPLITS:
        files = sp[s]
        gt_path = os.path.join(OUT, f"gt_{s}.parquet")
        if not os.path.exists(gt_path):
            ground_truth(files, cam).to_parquet(gt_path, index=False)
        df = predict(weights, device, files, cam)
        df.to_parquet(os.path.join(OUT, f"preds_{a.model}_{s}.parquet"), index=False)
        print(a.model, s, len(files), "images", len(df), "detections", flush=True)
    meta[a.model] = {"provenance": provenance({a.model: weights}, {s: sp[s] for s in SPLITS}),
                     "settings": {"conf": 0.001, "imgsz": 640, "max_det": 300, "device": device},
                     "images": {s: [stem(p) for p in sp[s]] for s in SPLITS}}
    json.dump(meta, open(meta_path, "w"), indent=1)
