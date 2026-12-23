"""Pure-numpy helpers for the trust report (no Ultralytics, no dataset): unit-testable on synthetic data.

Matching rule (per image, IoU threshold 0.5), detections processed from most to least confident:
  tp              IoU >= 0.5 with a not-yet-matched ground-truth box of the SAME class (best IoU wins)
  wrong_species   otherwise, IoU >= 0.5 with a not-yet-matched ground-truth box of a DIFFERENT class
                  (that box counts as found-but-misclassified, not as missed)
  duplicate       otherwise, IoU >= 0.5 with a ground-truth box that an earlier detection already took
  localisation    otherwise, best IoU with a same-class ground-truth box is in [0.1, 0.5)
  class_and_loc   otherwise, best IoU with any ground-truth box is in [0.1, 0.5), but only other classes
  background      best IoU with every ground-truth box < 0.1
Ground-truth boxes not taken by a tp or wrong_species detection are 'missed'.
"""
from __future__ import annotations

import math

import numpy as np

OUTCOMES = ("tp", "wrong_species", "duplicate", "localisation", "class_and_loc", "background")


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: np.clip(z[:, 2] - z[:, 0], 0, None) * np.clip(z[:, 3] - z[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_image(det_boxes, det_cls, det_conf, gt_boxes, gt_cls, iou_thr=0.5, loc_thr=0.1):
    """Returns (outcome per detection, matched gt index per detection (-1 if none), max IoU per detection,
    gt status per gt box: 'missed' | 'found' | 'misclassified')."""
    det_cls, gt_cls = np.asarray(det_cls, int), np.asarray(gt_cls, int)
    nd, ng = len(det_cls), len(gt_cls)
    iou = iou_matrix(det_boxes, gt_boxes)
    state = np.zeros(ng, int)  # 0 free, 1 tp, 2 wrong species
    outcome, matched, best = [""] * nd, np.full(nd, -1), np.zeros(nd)
    for d in np.argsort(-np.asarray(det_conf, float), kind="stable"):
        ious = iou[d] if ng else np.zeros(0)
        best[d] = ious.max() if ng else 0.0
        same = gt_cls == det_cls[d]
        free_hit = (state == 0) & (ious >= iou_thr)
        if (free_hit & same).any():
            g = int(np.argmax(np.where(free_hit & same, ious, -1))); outcome[d], state[g], matched[d] = "tp", 1, g
        elif (free_hit & ~same).any():
            g = int(np.argmax(np.where(free_hit & ~same, ious, -1))); outcome[d], state[g], matched[d] = "wrong_species", 2, g
        elif ((state != 0) & (ious >= iou_thr)).any():
            g = int(np.argmax(np.where((state != 0) & (ious >= iou_thr), ious, -1))); outcome[d], matched[d] = "duplicate", g
        elif ng and same.any() and ious[same].max() >= loc_thr:
            outcome[d] = "localisation"
        elif ng and ious.max() >= loc_thr:
            outcome[d] = "class_and_loc"
        else:
            outcome[d] = "background"
    gt_status = np.array(["missed", "found", "misclassified"])[state] if ng else np.array([], dtype="<U13")
    return outcome, matched, best, gt_status


# ---------------- calibration ----------------
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def apply_temperature(conf, T: float):
    return sigmoid(logit(conf) / T)


def nll(conf, y):
    p = np.clip(np.asarray(conf, float), 1e-6, 1 - 1e-6); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(conf, y, lo=0.05, hi=20.0, iters=200) -> float:
    """Temperature minimising binary NLL of y (1 = correct) given conf. Golden-section search on log T."""
    f = lambda lt: nll(apply_temperature(conf, math.exp(lt)), y)
    a, b = math.log(lo), math.log(hi); g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(iters):
        if f(c) < f(d): b = d
        else: a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return math.exp((a + b) / 2)


def reliability(conf, y, n_bins=15):
    """Equal-width bins on [0, 1]. Returns list of (lo, hi, count, mean_conf, accuracy) and ECE."""
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, ece = [], 0.0
    for k in range(n_bins):
        m = idx == k
        n = int(m.sum())
        mc, acc = (float(conf[m].mean()), float(y[m].mean())) if n else (float("nan"), float("nan"))
        rows.append((float(edges[k]), float(edges[k + 1]), n, mc, acc))
        if n:
            ece += n / len(conf) * abs(acc - mc)
    return rows, float(ece)


def ece(conf, y, n_bins=15) -> float:
    return reliability(conf, y, n_bins)[1]


# ---------------- review routing ----------------
def routing_curve(score, is_error, seed=0):
    """Review items in order of descending score (ties broken randomly with a fixed seed).
    Returns (fraction reviewed, fraction of errors caught) arrays, starting at (0, 0)."""
    score, is_error = np.asarray(score, float), np.asarray(is_error, bool)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -score))
    caught = np.concatenate([[0], np.cumsum(is_error[order])])
    total = max(int(is_error.sum()), 1)
    return np.arange(len(score) + 1) / max(len(score), 1), caught / total


def caught_at(score, is_error, frac, seed=0) -> float:
    """Fraction of errors caught when the top ceil(frac * N) items are reviewed."""
    x, y = routing_curve(score, is_error, seed)
    n = math.ceil(frac * (len(x) - 1) - 1e-9)
    return float(y[n])


# ---------------- AP and bootstrap ----------------
def ap50_from_matches(conf, is_tp, n_gt, weights=None) -> float:
    """101-point interpolated AP (COCO/Ultralytics style) from per-detection tp flags for ONE class.
    weights: optional multiplicity per detection (for bootstrap resamples); n_gt must then be the weighted count."""
    if n_gt == 0:
        return float("nan")
    conf, is_tp = np.asarray(conf, float), np.asarray(is_tp, bool)
    if len(conf) == 0:
        return 0.0
    w = np.ones(len(conf)) if weights is None else np.asarray(weights, float)
    o = np.argsort(-conf, kind="stable")
    tp = np.cumsum(w[o] * is_tp[o]); fp = np.cumsum(w[o] * ~is_tp[o])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-16)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))


def bootstrap_ci(n_units: int, stat_fn, n_boot=1000, seed=0, alpha=0.05):
    """Percentile CI of stat_fn(indices) over resamples of units (images) with replacement."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat_fn(rng.integers(0, n_units, n_units)) for _ in range(n_boot)], float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def group_bootstrap(groups, stat_fn, n_boot=1000, seed=0, alpha=0.05, return_samples=False):
    """Cluster bootstrap: resample whole units (cameras or images) with replacement and keep every item of each
    drawn unit. stat_fn(item_indices) returns a dict of statistics; returns {key: (lo, hi)} percentile intervals.
    Resampling cameras respects that frames from one camera are not independent."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable"); starts = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[starts[u]:starts[u + 1]] for u in range(len(uniq))]
    rng = np.random.default_rng(seed); vals = {}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[p] for p in pick]) if len(pick) else np.zeros(0, int)
        for k, v in stat_fn(idx).items():
            vals.setdefault(k, []).append(v)
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        out[k] = (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) if len(v) else (float("nan"),) * 2
    return (out, {k: np.asarray(v, float) for k, v in vals.items()}) if return_samples else out
