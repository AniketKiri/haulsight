"""Step 1: calibration and review routing, seen and unseen cameras separately.

Detections are kept at the pipeline's operating threshold (conf >= 0.25, event_pipeline.py default) and matched
at IoU 0.5 (rules in metrics.py). A detection is 'correct' only if it is a tp.
Temperature is fitted on the VALIDATION split only, then applied unchanged to test.

    python -m haulsight.trust.calibration [--model fp32]
Outputs: results/trust/calibration_routing_<model>.json, results/trust/matches_<model>_<split>.parquet,
         results/trust/frames_<model>_<split>.parquet, results/trust/{reliability,routing_detection,routing_frame}_<model>.png
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from haulsight.trust.common import OUT, SEED, camera_map, git_commit, write_json
from haulsight.trust.metrics import (apply_temperature, caught_at, ece, fit_temperature, group_bootstrap, match_image, nll,
                                     reliability, routing_curve)

OP_CONF = 0.25
FRACS = (0.05, 0.10, 0.20)
TEST = ("seen_test", "unseen_test")
LABEL = {"seen_test": "Seen cameras (test)", "unseen_test": "Unseen cameras (test)"}


def at_fracs(score, err):
    """Per review fraction: share of errors caught, the random-review expectation, the best possible (oracle) value,
    and the share of reviewed items that contain an error (vs the base rate for random review)."""
    err = np.asarray(err, bool); N, E = len(err), int(err.sum()); out = {}
    for f in FRACS:
        n = int(np.ceil(f * N - 1e-9)); c = caught_at(score, err, f, SEED)
        out[f"{int(round(f * 100))}%"] = {"reviewed_items": n, "caught": c, "random": n / N, "oracle": min(n, E) / max(E, 1),
                                         "share_of_reviewed_that_are_errors": c * E / max(n, 1), "base_error_rate": E / N}
    return out


def plot_curves(ax, curves, err, title, xlabel, ylabel):
    err = np.asarray(err, bool); N, E = len(err), int(err.sum())
    for label, sc in curves:
        x, yy = routing_curve(sc, err, SEED); ax.plot(x * 100, yy * 100, label=label)
    xs = np.linspace(0, 1, 201); ax.plot(xs * 100, np.minimum(xs * N / max(E, 1), 1) * 100, ":", color="grey", label="Best possible")
    ax.plot([0, 100], [0, 100], "k--", label="Random review")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 100), ylim=(0, 100)); ax.grid(alpha=.3)


N_BOOT = 1000


def routing_stats(score, err, idx, prefix):
    sc, e = np.asarray(score)[idx], np.asarray(err, bool)[idx]; out = {}
    for f in FRACS:
        n = int(np.ceil(f * len(e) - 1e-9)); c = caught_at(sc, e, f, SEED) if e.any() else np.nan
        out[f"{prefix}{int(round(f * 100))}%/caught"] = c
        out[f"{prefix}{int(round(f * 100))}%/share_of_reviewed_that_are_errors"] = c * e.sum() / max(n, 1)
    out[f"{prefix}base_error_rate"] = e.mean() if len(e) else np.nan
    return out


def bootstrap_cis(k, c, ct, y, fr):
    """95% percentile intervals, 1000 resamples, seed 0, resampling cameras and (separately) images."""
    err = ~y; fe = fr.has_error.to_numpy(); fscores = {n: fn(fr) for n, (_, fn) in FRAME_SCORES.items()}
    det_stat = lambda idx: {"ece_before": ece(c[idx], y[idx]), "ece_after": ece(ct[idx], y[idx]),
                            **routing_stats(1 - c, err, idx, "detection/")}
    def frame_stat(idx):
        out = {}
        for n, sc in fscores.items():
            out.update(routing_stats(sc, fe, idx, f"frame/{n}/"))
        return out
    res = {}
    for level, dcol, fcol in (("camera", k.camera.to_numpy(), fr.camera.to_numpy()), ("image", k.image_id.to_numpy(), fr.image_id.to_numpy())):
        res[level] = {**group_bootstrap(dcol, det_stat, N_BOOT, SEED), **group_bootstrap(fcol, frame_stat, N_BOOT, SEED)}
    return {"method": f"percentile 95% interval, {N_BOOT} resamples, seed {SEED}; 'camera' resamples whole cameras, "
                      "'image' resamples images", "n_cameras": int(fr.camera.nunique()), "n_images": int(len(fr)), **res}


def match_split(model, split, images):
    """Returns detections (all, with 'kept' flag and outcome for kept ones), ground truth with status, per-frame table."""
    pred = pd.read_parquet(os.path.join(OUT, f"preds_{model}_{split}.parquet"))
    gt = pd.read_parquet(os.path.join(OUT, f"gt_{split}.parquet"))
    pred["kept"] = pred.conf >= OP_CONF
    pred["outcome"], pred["max_iou"], pred["gt_index"] = "", 0.0, -1
    gt = gt.reset_index(drop=True); gt["status"] = "missed"
    pg, gg = dict(list(pred[pred.kept].groupby("image_id"))), dict(list(gt.groupby("image_id")))
    frames = []
    for img in images:
        d, g = pg.get(img), gg.get(img)
        db = d[["x1", "y1", "x2", "y2"]].to_numpy() if d is not None else np.zeros((0, 4))
        gb = g[["x1", "y1", "x2", "y2"]].to_numpy() if g is not None else np.zeros((0, 4))
        out, m, best, st = match_image(db, d.cls.to_numpy() if d is not None else [], d.conf.to_numpy() if d is not None else [],
                                       gb, g.cls.to_numpy() if g is not None else [])
        if d is not None:
            pred.loc[d.index, "outcome"] = out; pred.loc[d.index, "max_iou"] = best
            pred.loc[d.index, "gt_index"] = [int(g.index[k]) if k >= 0 else -1 for k in m]
        if g is not None:
            gt.loc[g.index, "status"] = st
        frames.append({"image_id": img, "n_kept": len(db), "n_gt": len(gb),
                       "n_det_errors": int(sum(o != "tp" for o in out)), "n_missed": int(sum(s == "missed" for s in st)),
                       "min_kept_conf": float(d.conf.min()) if d is not None else np.nan})
    fr = pd.DataFrame(frames)
    rej = pred[~pred.kept]
    fr = fr.merge(rej.groupby("image_id").conf.max().rename("max_rejected_conf"), on="image_id", how="left")
    border = pred[(pred.conf >= 0.10) & (pred.conf < 0.50)].groupby("image_id").size().rename("n_borderline")
    fr = fr.merge(border, on="image_id", how="left")
    fr["max_rejected_conf"] = fr.max_rejected_conf.fillna(0.0); fr["n_borderline"] = fr.n_borderline.fillna(0).astype(int)
    fr["has_error"] = (fr.n_det_errors + fr.n_missed) > 0
    cam = camera_map(); fr["camera"] = fr.image_id.map(cam)
    return pred, gt, fr


FRAME_SCORES = {
    # higher = reviewed first
    "least_confident_detection": ("Least-confident kept detection (frames with none go last)",
                                  lambda f: np.where(f.n_kept > 0, 1 - f.min_kept_conf.fillna(1.0), -1.0)),
    "strongest_rejected_detection": ("Most confident detection just below the 0.25 threshold (likely miss)",
                                     lambda f: f.max_rejected_conf.to_numpy()),
    "borderline_count": ("Number of detections with confidence 0.10 to 0.50",
                         lambda f: f.n_borderline.to_numpy().astype(float)),
}


def main(model):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = json.load(open(os.path.join(OUT, "preds_meta.json")))[model]
    res = {"provenance": {**meta["provenance"], "git_commit": git_commit(), "predictions_git_commit": meta["provenance"]["git_commit"]},
           "model": model, "operating_conf": OP_CONF, "iou_threshold": 0.5,
           "ece_bins": 15, "ece_binning": "15 equal-width bins on [0, 1] over kept detections; correct = tp",
           "temperature_fit_split": "val", "splits": {}}
    data = {s: match_split(model, s, meta["images"][s]) for s in ("val",) + TEST}

    v = data["val"][0]; v = v[v.kept]
    T = fit_temperature(v.conf.to_numpy(), (v.outcome == "tp").to_numpy())
    res["temperature"] = T
    res["val"] = {"kept_detections": int(len(v)), "nll_before": nll(v.conf, v.outcome == "tp"),
                  "nll_after": nll(apply_temperature(v.conf, T), v.outcome == "tp")}

    fig_r, ax_r = plt.subplots(2, 2, figsize=(9, 8.5))
    fig_d, ax_d = plt.subplots(1, 2, figsize=(10, 4.3))
    fig_f, ax_f = plt.subplots(1, 2, figsize=(10, 4.3))
    for j, s in enumerate(TEST):
        pred, gt, fr = data[s]
        pred.to_parquet(os.path.join(OUT, f"matches_{model}_{s}.parquet"), index=False)
        gt.to_parquet(os.path.join(OUT, f"gt_status_{model}_{s}.parquet"), index=False)
        fr.to_parquet(os.path.join(OUT, f"frames_{model}_{s}.parquet"), index=False)
        k = pred[pred.kept]; y = (k.outcome == "tp").to_numpy(); c = k.conf.to_numpy(); ct = apply_temperature(c, T)
        rb, eb = reliability(c, y); ra, ea = reliability(ct, y)
        counts = {"images": int(len(fr)), "gt_boxes": int(len(gt)), "kept_detections": int(len(k)),
                  "outcomes": {o: int((k.outcome == o).sum()) for o in sorted(k.outcome.unique())},
                  "gt_status": {o: int((gt.status == o).sum()) for o in ("found", "misclassified", "missed")},
                  "frames_with_error": int(fr.has_error.sum()), "frames_with_miss": int((fr.n_missed > 0).sum()),
                  "frames_with_detection_error": int((fr.n_det_errors > 0).sum()),
                  "frames_without_kept_detection": int((fr.n_kept == 0).sum())}
        out = {"counts": counts, "ece_before": eb, "ece_after": ea,
               "nll_before": nll(c, y), "nll_after": nll(ct, y), "accuracy_of_kept_detections": float(y.mean()),
               "mean_conf_before": float(c.mean()), "mean_conf_after": float(ct.mean()),
               "reliability_before": rb, "reliability_after": ra}
        # detection-level routing: least confident first; temperature is monotonic, so the order is unchanged
        err = ~y
        out["detection_routing"] = {"errors": int(err.sum()), "items": int(len(k)), "at": at_fracs(1 - c, err)}
        plot_curves(ax_d[j], [("Least confident first", 1 - c)], err, LABEL[s], "% of detections sent to review",
                    "% of detection errors caught")
        ax_d[j].legend(loc="lower right")
        # frame-level routing (misses count)
        fe = fr.has_error.to_numpy(); out["frame_routing"] = {"error_frames": int(fe.sum()), "frames": int(len(fr)), "scores": {}}
        for name, (desc, fn) in FRAME_SCORES.items():
            out["frame_routing"]["scores"][name] = {"description": desc, "at": at_fracs(fn(fr), fe)}
        plot_curves(ax_f[j], [(d.split(" (")[0], fn(fr)) for d, fn in FRAME_SCORES.values()], fe,
                    f"{LABEL[s]}: {fe.mean():.0%} of frames have an error", "% of frames reviewed", "% of frames with any error caught")
        ax_f[j].legend(loc="lower right", fontsize=7)
        for i, (rows, e, tag) in enumerate(((rb, eb, "raw confidence"), (ra, ea, f"temperature T={T:.2f}"))):
            a = ax_r[i, j]; mids = [(lo + hi) / 2 for lo, hi, n, *_ in rows]
            acc = [r[4] if r[2] else np.nan for r in rows]
            a.bar(mids, acc, width=1 / 15, edgecolor="k", alpha=.7, label="Share correct (tp)")
            a.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
            a.set(title=f"{LABEL[s]}, {tag}\nECE = {e:.3f}", xlabel="Confidence", ylabel="Share of detections correct", xlim=(0, 1), ylim=(0, 1))
            a.legend(loc="upper left", fontsize=7)
        out["ci"] = bootstrap_cis(k, c, ct, y, fr)
        res["splits"][s] = out
    for f, name in ((fig_r, "reliability"), (fig_d, "routing_detection"), (fig_f, "routing_frame")):
        f.tight_layout(); f.savefig(os.path.join(OUT, f"{name}_{model}.png"), dpi=130); plt.close(f)
    print("wrote", write_json(f"calibration_routing_{model}.json", res))
    return res


if __name__ == "__main__":
    from haulsight.trust.common import git_commit
    git_commit()  # record the code version before this run writes anything
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="fp32"); a = ap.parse_args()
    r = main(a.model)
    print("T =", round(r["temperature"], 3))
    for s in TEST:
        o = r["splits"][s]
        print(s, o["counts"], "ECE", round(o["ece_before"], 4), "->", round(o["ece_after"], 4))
        fmt = lambda at: {k: (round(v["caught"], 3), "oracle", round(v["oracle"], 3), "err-share", round(v["share_of_reviewed_that_are_errors"], 3)) for k, v in at.items()}
        print("  det", fmt(o["detection_routing"]["at"]), "base", round(o["detection_routing"]["at"]["5%"]["base_error_rate"], 3))
        for n, v in o["frame_routing"]["scores"].items():
            print("  frame", n, fmt(v["at"]), "base", round(v["at"]["5%"]["base_error_rate"], 3))
