"""Step 2: per-species precision, recall and AP50 on seen- and unseen-camera test, with 95% bootstrap intervals.

AP50: every detection (conf >= 0.001), matched per class at IoU 0.5, most confident first, 101-point interpolation
(same as Ultralytics' compute_ap). Precision and recall: at the pipeline's operating threshold, conf >= 0.25.
Intervals: 1,000 resamples, seed 0, resampling whole CAMERAS (primary: frames from one camera are not
independent) and, beside it, images. The seen-to-unseen drop interval combines independent resamples of the two sets.

    python -m haulsight.trust.species
Outputs: results/trust/species.csv, results/trust/species.json
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from haulsight.trust.common import NAMES, OUT, SEED, camera_map, git_commit, write_json
from haulsight.trust.metrics import ap50_from_matches, group_bootstrap, iou_matrix

OP_CONF, N_BOOT, MODELS, TEST = 0.25, 1000, ("int8", "fp32"), ("seen_test", "unseen_test")
LOW, UNUSABLE = 30, 10


def per_class_tp(pred, gt):
    """tp flag per detection: per class, per image, most confident first, best free same-class box at IoU >= 0.5."""
    pred = pred.reset_index(drop=True); tp = np.zeros(len(pred), bool)
    gg = {k: v for k, v in gt.groupby(["image_id", "cls"])}
    for (img, c), d in pred.groupby(["image_id", "cls"]):
        g = gg.get((img, c))
        if g is None:
            continue
        iou = iou_matrix(d[["x1", "y1", "x2", "y2"]].to_numpy(), g[["x1", "y1", "x2", "y2"]].to_numpy())
        used = np.zeros(len(g), bool)
        for k in np.argsort(-d.conf.to_numpy(), kind="stable"):
            cand = np.where(used, -1, iou[k]); j = int(cand.argmax())
            if cand[j] >= 0.5:
                used[j] = True; tp[d.index[k]] = True
    return pred, tp


class SplitData:
    def __init__(self, model, split, images):
        pred, self.tp = per_class_tp(pd.read_parquet(os.path.join(OUT, f"preds_{model}_{split}.parquet")),
                                     pd.read_parquet(os.path.join(OUT, f"gt_{split}.parquet")))
        gt = pd.read_parquet(os.path.join(OUT, f"gt_{split}.parquet"))
        self.images = list(images); pos = {k: i for i, k in enumerate(self.images)}
        self.img = pred.image_id.map(pos).to_numpy(); self.cls = pred.cls.to_numpy(); self.conf = pred.conf.to_numpy()
        self.ngt = np.zeros((len(self.images), len(NAMES)))
        np.add.at(self.ngt, (gt.image_id.map(pos).to_numpy(), gt.cls.to_numpy()), 1)
        cm = camera_map(); self.camera = np.array([cm[i] for i in self.images])
        self.present = [c for c in range(len(NAMES)) if self.ngt[:, c].sum() > 0]

    def stats(self, w_img):
        """All statistics for image multiplicities w_img (ones = the observed data)."""
        w = w_img[self.img]; ngt = (self.ngt * w_img[:, None]).sum(0); out = {}
        for c in range(len(NAMES)):
            m = self.cls == c; kept = m & (self.conf >= OP_CONF)
            out[f"{c}/ap50"] = ap50_from_matches(self.conf[m], self.tp[m], ngt[c], weights=w[m]) if ngt[c] else np.nan
            tpk = (w * (kept & self.tp)).sum(); nk = (w * kept).sum()
            out[f"{c}/precision"] = tpk / nk if nk else np.nan
            out[f"{c}/recall"] = tpk / ngt[c] if ngt[c] else np.nan
            out[f"{c}/support"] = ngt[c]
        aps = [out[f"{c}/ap50"] for c in self.present]
        out["mAP50"] = np.nanmean(aps)
        out["fish_mAP50"] = np.nanmean([out[f"{c}/ap50"] for c in self.present if c != 0])
        return out

    def boot(self, level):
        groups = self.camera if level == "camera" else np.arange(len(self.images))
        return group_bootstrap(groups, lambda idx: self.stats(np.bincount(idx, minlength=len(self.images)).astype(float)),
                               N_BOOT, SEED, return_samples=True)


def flag(n):
    if n < UNUSABLE:
        return f"unusable ({int(n)} boxes)"
    return "low support, interpret with care" if n < LOW else ""


def main():
    import json
    meta = json.load(open(os.path.join(OUT, "preds_meta.json")))
    rows, summary = [], {}
    for model in MODELS:
        prov = {**meta[model]["provenance"], "git_commit": git_commit(), "predictions_git_commit": meta[model]["provenance"]["git_commit"]}
        sd = {s: SplitData(model, s, meta[model]["images"][s]) for s in TEST}
        point = {s: sd[s].stats(np.ones(len(sd[s].images))) for s in TEST}
        ci, samples = {}, {}
        for s in TEST:
            for level in ("camera", "image"):
                ci[s, level], samples[s, level] = sd[s].boot(level)
        drop_ci = {}
        for level in ("camera", "image"):
            for key in samples["seen_test", level]:
                d = samples["seen_test", level][key] - samples["unseen_test", level][key]; d = d[~np.isnan(d)]
                drop_ci[level, key] = (float(np.quantile(d, .025)), float(np.quantile(d, .975))) if len(d) else (np.nan, np.nan)
        summary[model] = {"provenance": prov, "n_cameras": {s: int(len(set(sd[s].camera))) for s in TEST}, "overall": {}}
        for key in ("mAP50", "fish_mAP50"):
            summary[model]["overall"][key] = {s: {"value": point[s][key], "ci_camera": ci[s, "camera"][key], "ci_image": ci[s, "image"][key]} for s in TEST}
            summary[model]["overall"][key]["drop"] = {"value": point["seen_test"][key] - point["unseen_test"][key],
                                                      "ci_camera": drop_ci["camera", key], "ci_image": drop_ci["image", key]}
        for c, name in enumerate(NAMES):
            r = {"model": model, "class": name}
            for s in TEST:
                tag = s.replace("_test", "")
                n = point[s][f"{c}/support"]; r[f"{tag}_support"] = int(n); r[f"{tag}_flag"] = flag(n)
                for m in ("ap50", "precision", "recall"):
                    r[f"{tag}_{m}"] = point[s][f"{c}/{m}"]
                    for level in ("camera", "image"):
                        lo, hi = ci[s, level][f"{c}/{m}"]; r[f"{tag}_{m}_ci_{level}_lo"], r[f"{tag}_{m}_ci_{level}_hi"] = lo, hi
            r["ap50_drop"] = r["seen_ap50"] - r["unseen_ap50"]
            for level in ("camera", "image"):
                r[f"ap50_drop_ci_{level}_lo"], r[f"ap50_drop_ci_{level}_hi"] = drop_ci[level, f"{c}/ap50"]
            r.update({"git_commit": prov["git_commit"], "model_sha256": list(prov["model_sha256"].values())[0],
                      "split_sha256_seen": prov["split_sha256"]["seen_test"], "split_sha256_unseen": prov["split_sha256"]["unseen_test"],
                      "seed": SEED, "n_boot": N_BOOT})
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "species.csv"), index=False)
    write_json("species.json", {"method": __doc__, "low_support_below": LOW, "unusable_below": UNUSABLE, "operating_conf": OP_CONF,
                                "models": summary})
    return df, summary


if __name__ == "__main__":
    git_commit()
    df, summary = main()
    for model, s in summary.items():
        o = s["overall"]
        for key in ("mAP50", "fish_mAP50"):
            print(model, key, {k: (round(v["value"], 3), [round(x, 3) for x in v["ci_camera"]], [round(x, 3) for x in v["ci_image"]]) for k, v in o[key].items()})
    cols = ["model", "class", "seen_support", "unseen_support", "seen_ap50", "unseen_ap50", "ap50_drop", "ap50_drop_ci_camera_lo",
            "ap50_drop_ci_camera_hi", "seen_precision", "unseen_precision", "seen_recall", "unseen_recall", "unseen_flag", "seen_flag"]
    print(df.sort_values(["model", "ap50_drop"], ascending=[True, False])[cols].round(3).to_string(index=False))
