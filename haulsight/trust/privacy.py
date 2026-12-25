"""How many labelled people would the event pipeline's crew blur leave visible?

Blur rule, as in event_pipeline.py (public main and local versions): every detection of class Human with
confidence >= 0.25 (--privacy-conf), grown by 15% of its width/height on every side (--blur-pad), clipped to
the frame. For each labelled Human box we measure the share of its pixels inside the union of blurred boxes.

Single still frames only. On video the pipeline also keeps blurring an area for 8 frames after its last
detection (--blur-hold), which this does not model, so on video the share left visible may be lower.
Intervals: 1,000 camera resamples (and image resamples), seed 0.

    python -m haulsight.trust.privacy
Output: results/trust/privacy.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from haulsight.trust.common import OUT, SEED, camera_map, derived_provenance, git_commit, write_json
from haulsight.trust.metrics import group_bootstrap

PRIVACY_CONF, PAD, TEST, N_BOOT = 0.25, 0.15, ("seen_test", "unseen_test"), 1000
THRESHOLDS = {"not_blurred_at_all": (0.0, 0.05), "less_than_half_blurred": (0.0, 0.5), "less_than_90pct_blurred": (0.0, 0.9)}


def coverage(model, split):
    pred = pd.read_parquet(os.path.join(OUT, f"preds_{model}_{split}.parquet"))
    gt = pd.read_parquet(os.path.join(OUT, f"gt_{split}.parquet"))
    people = gt[gt.cls == 0].reset_index(drop=True)
    det = pred[(pred.cls == 0) & (pred.conf >= PRIVACY_CONF)]
    dby = dict(list(det.groupby("image_id")))
    cov = np.zeros(len(people))
    for img, g in people.groupby("image_id"):
        W, H = int(g.img_w.iloc[0]), int(g.img_h.iloc[0])
        mask = np.zeros((H, W), bool)
        if img in dby:
            for x1, y1, x2, y2 in dby[img][["x1", "y1", "x2", "y2"]].to_numpy():
                px, py = PAD * (x2 - x1), PAD * (y2 - y1)
                mask[int(max(y1 - py, 0)):int(min(y2 + py, H)), int(max(x1 - px, 0)):int(min(x2 + px, W))] = True
        for k, (x1, y1, x2, y2) in zip(g.index, g[["x1", "y1", "x2", "y2"]].to_numpy()):
            xa, ya, xb, yb = int(max(np.floor(x1), 0)), int(max(np.floor(y1), 0)), int(min(np.ceil(x2), W)), int(min(np.ceil(y2), H))
            area = max(xb - xa, 0) * max(yb - ya, 0)
            cov[k] = mask[ya:yb, xa:xb].sum() / area if area else 1.0
    people["coverage"] = cov
    return people


def stats(cov):
    out = {k: float(np.mean(cov < hi)) if len(cov) else np.nan for k, (_, hi) in THRESHOLDS.items()}
    out["mean_coverage"] = float(cov.mean()) if len(cov) else np.nan
    return out


if __name__ == "__main__":
    git_commit()
    meta = json.load(open(os.path.join(OUT, "preds_meta.json"))); cam = camera_map()
    res = {"method": __doc__, "privacy_conf": PRIVACY_CONF, "blur_pad": PAD, "models": {}}
    for model in ("int8", "fp32"):
        res["models"][model] = {"provenance": derived_provenance(meta[model]["provenance"])}
        for s in TEST:
            p = coverage(model, s); cov = p.coverage.to_numpy()
            point = stats(cov)
            ci_cam = group_bootstrap(p.image_id.map(cam).to_numpy(), lambda i: stats(cov[i]), N_BOOT, SEED)
            ci_img = group_bootstrap(p.image_id.to_numpy(), lambda i: stats(cov[i]), N_BOOT, SEED)
            res["models"][model][s] = {"labelled_people": int(len(p)), "images_with_people": int(p.image_id.nunique()),
                                       "cameras_with_people": int(p.image_id.map(cam).nunique()),
                                       **{k: {"value": v, "ci_camera": ci_cam[k], "ci_image": ci_img[k]} for k, v in point.items()},
                                       "images_with_any_person_less_than_half_blurred": int(p[p.coverage < 0.5].image_id.nunique())}
            r = res["models"][model][s]
            print(model, s, r["labelled_people"], {k: (round(r[k]["value"], 3), [round(x, 3) for x in r[k]["ci_camera"]]) for k in point},
                  "images with a person <50% blurred:", r["images_with_any_person_less_than_half_blurred"], "/", r["images_with_people"])
    print("wrote", write_json("privacy.json", res))
