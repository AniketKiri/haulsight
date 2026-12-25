"""Test the claim: "the drop on unseen cameras comes mainly from species confusion, not missed fish".

At the operating threshold (conf >= 0.25, IoU 0.5, matching rules in metrics.py), every labelled box is found,
misclassified (wrong species) or missed, and every kept detection is correct, a wrong species, or a false box
(duplicate, localisation, class-and-localisation or background). The fall in boxes found from seen to unseen
cameras splits exactly into the rise in wrong-species boxes plus the rise in missed boxes. Shown for all classes
and for fish classes only (labelled class, or detected class for detections). Intervals: 1,000 camera resamples
per set, seed 0, differenced.

    python -m haulsight.trust.drop_decomposition
Output: results/trust/drop_decomposition.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from haulsight.trust.calibration import match_split
from haulsight.trust.common import OUT, SEED, camera_map, derived_provenance, git_commit, write_json
from haulsight.trust.metrics import group_bootstrap

TEST, N_BOOT = ("seen_test", "unseen_test"), 1000
FALSE = ("duplicate", "localisation", "class_and_loc", "background")


def shares(gt, det, n_images):
    def f(gi, di, ni):
        g, d = gt.iloc[gi], det.iloc[di]; out = {}
        for o in ("found", "misclassified", "missed"):
            out[f"gt/{o}"] = (g.status == o).mean() if len(g) else np.nan
        out["det/correct"] = (d.outcome == "tp").mean() if len(d) else np.nan
        out["det/wrong_species"] = (d.outcome == "wrong_species").mean() if len(d) else np.nan
        out["det/false_box"] = d.outcome.isin(FALSE).mean() if len(d) else np.nan
        out["false_boxes_per_image"] = d.outcome.isin(FALSE).sum() / ni
        out["missed_per_image"] = (g.status == "missed").sum() / ni
        out["wrong_species_per_image"] = (d.outcome == "wrong_species").sum() / ni
        return out
    return f


def analyse(model, meta):
    cam = camera_map(); res = {}
    for subset in ("all_classes", "fish_only"):
        point, samples = {}, {}
        for s in TEST:
            pred, gt, fr = match_split(model, s, meta["images"][s])
            det = pred[pred.kept].reset_index(drop=True); gt = gt.reset_index(drop=True)
            if subset == "fish_only":
                gt, det = gt[gt.cls != 0].reset_index(drop=True), det[det.cls != 0].reset_index(drop=True)
            imgs = list(meta["images"][s]); pos = {k: i for i, k in enumerate(imgs)}
            gimg, dimg = gt.image_id.map(pos).to_numpy(), det.image_id.map(pos).to_numpy()
            f = shares(gt, det, len(imgs))
            point[s] = f(np.arange(len(gt)), np.arange(len(det)), len(imgs))
            gby = [np.where(gimg == i)[0] for i in range(len(imgs))]; dby = [np.where(dimg == i)[0] for i in range(len(imgs))]
            def stat(idx, gby=gby, dby=dby, f=f):
                return f(np.concatenate([gby[i] for i in idx]).astype(int), np.concatenate([dby[i] for i in idx]).astype(int), len(idx))
            _, samples[s] = group_bootstrap(np.array([cam[i] for i in imgs]), stat, N_BOOT, SEED, return_samples=True)
        out = {}
        for k in point["seen_test"]:
            d = samples["unseen_test"][k] - samples["seen_test"][k]; d = d[~np.isnan(d)]
            out[k] = {"seen": point["seen_test"][k], "unseen": point["unseen_test"][k],
                      "change": point["unseen_test"][k] - point["seen_test"][k],
                      "change_ci_camera": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
        fall = -out["gt/found"]["change"]; from_miss = out["gt/missed"]["change"]; from_ws = out["gt/misclassified"]["change"]
        out["verdict"] = {"fall_in_boxes_found_pp": 100 * fall, "of_which_more_missed_pp": 100 * from_miss,
                          "of_which_more_wrong_species_pp": 100 * from_ws,
                          "share_of_fall_from_misses": from_miss / fall if fall else np.nan,
                          "claim_species_confusion_is_main_cause": bool(from_ws > from_miss)}
        res[subset] = out
    return res


if __name__ == "__main__":
    git_commit()
    meta = json.load(open(os.path.join(OUT, "preds_meta.json")))
    result = {"method": __doc__, "claim": "the drop on unseen cameras comes mainly from species confusion, not missed fish", "models": {}}
    for model in ("int8", "fp32"):
        result["models"][model] = {"provenance": derived_provenance(meta[model]["provenance"]), **analyse(model, meta[model])}
        for subset in ("all_classes", "fish_only"):
            r = result["models"][model][subset]
            print(model, subset, {k: round(v, 3) if isinstance(v, float) else v for k, v in r["verdict"].items()})
            for k, v in r.items():
                if k != "verdict":
                    print("   ", k, round(v["seen"], 3), "->", round(v["unseen"], 3), "change", round(v["change"], 3), [round(x, 3) for x in v["change_ci_camera"]])
    print("wrote", write_json("drop_decomposition.json", result))
