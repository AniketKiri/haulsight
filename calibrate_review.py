"""Calibrated uncertainty and selective review triage for HaulSight.

Addresses a core limitation of fixed review thresholds (e.g. conf < 0.5):
  1. Measures reliability (ECE - Expected Calibration Error, Brier score) of raw YOLO confidence
     on fish predictions matched to ground-truth labels (IoU >= 0.50).
  2. Fits a single scalar temperature T (Platt / temperature scaling in logit space) on the
     VALIDATION split only, then evaluates ECE & Brier reduction on the held-out TEST split
     (overall, cameras seen in training, cameras never seen).
  3. Computes a Selective Risk-Coverage (auto-accept vs human review) curve:
     "If a vessel gateway auto-accepts the top X% most confident detections and sends the rest
     for human review, what species accuracy do the auto-accepted records achieve?"

Pure math helpers are importable without loading Ultralytics or datasets.

Usage:
    python calibrate_review.py
Outputs: results/calibration.csv, results/calibration.md, results/risk_coverage.png
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from typing import List, Sequence, Tuple

import numpy as np


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def temperature_scale(probs: np.ndarray, temperature: float, bias: float = 0.0) -> np.ndarray:
    """Apply temperature + bias calibration in logit space."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return _sigmoid(_logit(probs) / float(temperature) + float(bias))


def fit_temperature_nll(probs: np.ndarray, correct: np.ndarray) -> Tuple[float, float]:
    """Fit (temperature, bias) minimizing binary NLL via coarse-to-fine grid search (stdlib + numpy)."""
    z = _logit(probs)
    y = correct.astype(np.float64)

    def nll(t: float, b: float) -> float:
        p = np.clip(_sigmoid(z / t + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    best = (nll(1.0, 0.0), 1.0, 0.0)
    for t in np.geomspace(0.3, 5.0, 25):
        for b in np.linspace(-2.5, 2.5, 21):
            loss = nll(float(t), float(b))
            if loss < best[0]:
                best = (loss, float(t), float(b))
    _, t0, b0 = best
    for t in np.linspace(max(0.1, t0 * 0.7), t0 * 1.3, 21):
        for b in np.linspace(b0 - 0.5, b0 + 0.5, 21):
            loss = nll(float(t), float(b))
            if loss < best[0]:
                best = (loss, float(t), float(b))
    return best[1], best[2]


def expected_calibration_error(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width bin Expected Calibration Error (ECE)."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def brier_score(probs: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((probs - correct.astype(np.float64)) ** 2)) if len(probs) else 0.0


def risk_coverage_curve(probs: np.ndarray, correct: np.ndarray, coverages: Sequence[float] = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> List[dict]:
    """Sort by descending confidence and measure precision on the top `coverage` fraction."""
    if len(probs) == 0:
        return []
    order = np.argsort(-probs)
    sorted_c = correct[order].astype(np.float64)
    sorted_p = probs[order]
    n = len(probs)
    rows = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        rows.append({
            "coverage": float(cov),
            "review_pct": round((1.0 - k / n) * 100.0, 1),
            "threshold": round(float(sorted_p[k - 1]), 3),
            "auto_accept_precision": round(float(np.mean(sorted_c[:k])), 4),
            "error_rate": round(1.0 - float(np.mean(sorted_c[:k])), 4),
            "n_accepted": k,
        })
    return rows


def collect_predictions(weights: str, images_dir: str, csv_path: str, conf: float = 0.05) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Run detector on images and return (confs, is_correct_species_match, img_ids) for fish predictions."""
    import cv2
    from ultralytics import YOLO, settings
    from error_breakdown import KNOWN, match
    settings.update({"sync": False})

    boxes = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label_l1"] not in ("No fish", "Water", "Unknown", "Human"):
                lbl = r["label_l1"] if r["label_l1"] in KNOWN else "OTHER"
                boxes[r["img_id"]].append((lbl, [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]))

    model = YOLO(weights, task="detect")
    confs, hits, img_ids = [], [], []
    for path in sorted(glob.glob(f"{images_dir}/*.jpg")):
        img_id = os.path.splitext(os.path.basename(path))[0]
        res = model.predict(cv2.imread(path), conf=conf, device="cpu", verbose=False)[0]
        pred = [(res.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf))
                for b in res.boxes if res.names[int(b.cls)] != "Human"]
        pairs, _ = match(boxes[img_id], pred, iou_thresh=0.5)
        for p, m in pairs:
            confs.append(p[2])
            hits.append(1.0 if (m is not None and m[0] == p[0]) else 0.0)
            img_ids.append(img_id)
    return np.asarray(confs, dtype=np.float64), np.asarray(hits, dtype=np.float64), img_ids


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/fish/weights/best_int8_openvino_model")
    ap.add_argument("--csv", default="data/fishnet_labels/foid_labels_v100.csv")
    ap.add_argument("--plan", default="data/adapt/plan.json")
    ap.add_argument("--conf", type=float, default=0.15)
    a = ap.parse_args()

    print("Collecting validation predictions for calibration fit...", flush=True)
    vp, vy, _ = collect_predictions(a.weights, "data/fishnet/images/val", a.csv, conf=a.conf)
    t_opt, b_opt = fit_temperature_nll(vp, vy)
    print(f"Fitted on val ({len(vp)} fish boxes): T={t_opt:.3f}, bias={b_opt:.3f}", flush=True)

    print("Collecting test predictions...", flush=True)
    tp, ty, tids = collect_predictions(a.weights, "data/fishnet/images/test", a.csv, conf=a.conf)
    seen = {os.path.splitext(os.path.basename(p))[0] for p in json.load(open(a.plan, encoding="utf-8"))["seen"]}
    is_seen = np.asarray([i in seen for i in tids], dtype=bool)
    tp_cal = temperature_scale(tp, t_opt, b_opt)

    rows = []
    for label, mask in (("All test cameras", np.ones(len(tp), dtype=bool)),
                        ("Seen cameras", is_seen),
                        ("Unseen cameras", ~is_seen)):
        p_raw, p_c, y = tp[mask], tp_cal[mask], ty[mask]
        rows.append({
            "Split": label,
            "Detections": int(len(y)),
            "Precision (species+box)": round(float(np.mean(y)), 3),
            "Raw ECE": round(expected_calibration_error(p_raw, y), 3),
            "Calibrated ECE": round(expected_calibration_error(p_c, y), 3),
            "Raw Brier": round(brier_score(p_raw, y), 3),
            "Calibrated Brier": round(brier_score(p_c, y), 3),
        })
    cal_df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    cal_df.to_csv("results/calibration.csv", index=False)

    rc_all = pd.DataFrame(risk_coverage_curve(tp_cal, ty))
    rc_seen = pd.DataFrame(risk_coverage_curve(tp_cal[is_seen], ty[is_seen]))
    rc_unseen = pd.DataFrame(risk_coverage_curve(tp_cal[~is_seen], ty[~is_seen]))

    md = [
        "# Confidence calibration and selective review triage",
        "",
        f"INT8 detector, fish predictions at `conf >= {a.conf}` matched to ground truth at `IoU >= 0.50` "
        f"(correct = right species AND matched box). Platt/temperature scaling fitted on **validation only** "
        f"(`n={len(vp)}`): **T = {t_opt:.3f}, bias = {b_opt:.3f}**.",
        "",
        cal_df.to_markdown(index=False),
        "",
        "## Selective review triage (all test cameras, calibrated confidence)",
        "",
        rc_all.rename(columns={
            "coverage": "Auto-accepted share",
            "review_pct": "Sent to human review (%)",
            "threshold": "Calibrated prob threshold",
            "auto_accept_precision": "Auto-accepted precision",
            "error_rate": "Residual error rate",
            "n_accepted": "Accepted detections",
        }).to_markdown(index=False),
        "",
    ]
    with open("results/calibration.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))

    # Plot Risk-Coverage / Triage Curve
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(rc_seen["review_pct"], rc_seen["auto_accept_precision"] * 100, "o-", color="#2a9d8f", lw=2, label="Seen cameras")
    ax.plot(rc_all["review_pct"], rc_all["auto_accept_precision"] * 100, "s-", color="#0b6e99", lw=2.2, label="All test cameras")
    ax.plot(rc_unseen["review_pct"], rc_unseen["auto_accept_precision"] * 100, "^--", color="#c8553d", lw=2, label="Unseen cameras")
    ax.set(
        xlabel="Detections escalated to human review (%)",
        ylabel="Species precision on auto-accepted records (%)",
        title="Human-in-the-loop review triage: precision vs reviewer workload\n(INT8 detector, test split, validation-fitted calibration)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("results/risk_coverage.png", dpi=160)
    plt.close(fig)
    print("Saved results/calibration.csv, results/calibration.md, results/risk_coverage.png")


if __name__ == "__main__":
    main()
