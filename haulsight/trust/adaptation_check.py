"""Re-measure the new-camera adaptation result: base model and the three 200-frame fine-tuned models (last.pt, as
adapt_cameras.py uses), scored on the seen-camera test images and on the separate set of 1,714 new-camera frames.

Same evaluation call as adapt_cameras.score (GPU, batch 8, imgsz 640) on the same saved image lists.

    python -m haulsight.trust.adaptation_check
Output: results/trust/adaptation_check.json
"""
from __future__ import annotations

import os
from statistics import mean

from haulsight.trust.common import FP32_PT, ROOT, git_commit, provenance, write_json

ADAPT = os.path.join(ROOT, "data", "adapt")
RUNS = os.path.join(ROOT, "runs", "detect", "runs", "adapt")
SETS = {"seen_test_872": "eval_seen", "new_cameras_1714": "eval_test"}


def score(weights, name):
    from ultralytics import YOLO
    r = YOLO(weights).val(data=os.path.join(ADAPT, f"{name}.yaml"), imgsz=640, device="0", batch=8, workers=0,
                          plots=False, verbose=False)
    return {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)}


if __name__ == "__main__":
    git_commit()
    from ultralytics import settings
    settings.update({"sync": False})
    models = {"base": FP32_PT, **{f"ft200_seed{s}": os.path.join(RUNS, f"test_200_seed{s}", "weights", "last.pt") for s in range(3)}}
    lists = {k: [l.strip() for l in open(os.path.join(ADAPT, f"{v}.txt")) if l.strip()] for k, v in SETS.items()}
    res = {"provenance": provenance(models, lists), "settings": "GPU, batch 8, imgsz 640, as adapt_cameras.score",
           "image_counts": {k: len(v) for k, v in lists.items()}, "scores": {}}
    for m, w in models.items():
        res["scores"][m] = {k: score(w, v) for k, v in SETS.items()}
        print(m, {k: round(v["mAP50"], 4) for k, v in res["scores"][m].items()}, flush=True)
    for k in SETS:
        ft = [res["scores"][f"ft200_seed{s}"][k]["mAP50"] for s in range(3)]
        res[f"{k}_ft200_mean_mAP50"] = mean(ft); res[f"{k}_ft200_range"] = [min(ft), max(ft)]
    print("wrote", write_json("adaptation_check.json", res))
