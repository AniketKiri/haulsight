"""Step 3: error taxonomy.

Buckets (operating threshold conf >= 0.25, IoU 0.5; rules in metrics.py):
  missed          labelled box that no detection took
  wrong_species   IoU >= 0.5 with a free labelled box of another class
  duplicate       IoU >= 0.5 with a labelled box an earlier detection already took (second detection on one object)
  localisation    same class, best IoU 0.1 to 0.5
  class_and_loc   other class only, best IoU 0.1 to 0.5 (neither of the two buckets above; kept separate, not merged)
  background      IoU < 0.1 with every labelled box

    python -m haulsight.trust.errors buckets      # results/trust/error_buckets.json and .csv
    python -m haulsight.trust.errors sample       # 60 random INT8 errors -> results/trust/error_tags.csv (+ private contact sheets)
    python -m haulsight.trust.errors examples     # 3 per bucket, crew blurred, credited -> data/trust_private/examples/ (private)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from haulsight.trust.calibration import match_split
from haulsight.trust.common import DATA, NAMES, OUT, ROOT, SEED, camera_map, derived_provenance, git_commit, write_json
from haulsight.trust.metrics import group_bootstrap, iou_matrix

TEST, N_BOOT = ("seen_test", "unseen_test"), 1000
BUCKETS = ("missed", "wrong_species", "duplicate", "localisation", "class_and_loc", "background")
PRIVATE = os.path.join(ROOT, "data", "trust_private")
TAG_SOURCE = "assistant-tagged, pending Aniket's check"
# Cameras whose frames carry a printed rights notice ("All Rights Reserved", "not to be distributed without
# permission"), found by eye. Never used for pictures, even blurred.
NOTICE_CAMERAS = {"0", "1"}
REVIEW_FILE = os.path.join(PRIVATE, "examples_review.csv")  # image_id, reason: frames rejected by eye (private)
SHARP_MARGIN = 0.6  # outside the error and label boxes grown by this share of their size (+30 px) everything is blurred


def error_table(model, split, meta):
    """One row per error: detection errors (with the detection's box) and missed labelled boxes."""
    pred, gt, _ = match_split(model, split, meta[model]["images"][split])
    det = pred[pred.kept & (pred.outcome != "tp")].copy()
    det["bucket"] = det.outcome; det["det_class"] = det.cls.map(dict(enumerate(NAMES)))
    gi = det.gt_index.astype(int)
    det["gt_class"] = [NAMES[int(gt.loc[g, "cls"])] if g >= 0 else "" for g in gi]
    miss = gt[gt.status == "missed"].copy()
    miss["bucket"] = "missed"; miss["gt_class"] = miss.cls.map(dict(enumerate(NAMES))); miss["det_class"] = ""; miss["conf"] = np.nan
    cols = ["image_id", "camera", "bucket", "det_class", "gt_class", "conf", "x1", "y1", "x2", "y2"]
    out = pd.concat([det[cols], miss[cols]], ignore_index=True); out["split"] = split
    out["fish"] = [(d or g) != "Human" if b != "missed" else g != "Human" for b, d, g in zip(out.bucket, out.det_class, out.gt_class)]
    return out


def buckets():
    meta = json.load(open(os.path.join(OUT, "preds_meta.json"))); cam = camera_map(); res = {"method": __doc__, "models": {}}; rows = []
    for model in ("int8", "fp32"):
        res["models"][model] = {"provenance": derived_provenance(meta[model]["provenance"])}
        for s in TEST:
            e = error_table(model, s, meta); imgs = meta[model]["images"][s]
            for subset, m in (("all_classes", np.ones(len(e), bool)), ("fish_only", e.fish.to_numpy())):
                sub = e[m].reset_index(drop=True); b = sub.bucket.to_numpy()
                stat = lambda idx: {k: float(np.mean(b[idx] == k)) if len(idx) else np.nan for k in BUCKETS}
                ci = group_bootstrap(sub.image_id.map(cam).to_numpy(), stat, N_BOOT, SEED)
                entry = {"errors": int(len(sub)), "images": len(imgs),
                         "buckets": {k: {"count": int((b == k).sum()), "share": float((b == k).mean()) if len(b) else np.nan,
                                         "share_ci_camera": ci[k], "per_image": float((b == k).sum()) / len(imgs)} for k in BUCKETS}}
                res["models"][model].setdefault(s, {})[subset] = entry
                for k in BUCKETS:
                    v = entry["buckets"][k]
                    rows.append({"model": model, "split": s, "subset": subset, "bucket": k, "count": v["count"], "share": v["share"],
                                 "share_ci_camera_lo": v["share_ci_camera"][0], "share_ci_camera_hi": v["share_ci_camera"][1],
                                 "per_image": v["per_image"], "total_errors": entry["errors"], "git_commit": git_commit(),
                                 "model_sha256": list(meta[model]["provenance"]["model_sha256"].values())[0], "seed": SEED})
        res["models"][model]["fish_rates"] = fish_rates(model, meta, cam)
    write_json("error_buckets.json", res); pd.DataFrame(rows).to_csv(os.path.join(OUT, "error_buckets.csv"), index=False)
    return pd.DataFrame(rows)


RATE_PER_DET = ("duplicate", "background")  # detection-side buckets: also given per 100 fish detections


def fish_rates(model, meta, cam):
    """Fish only. Rate of each bucket per 100 labelled fish (and, for duplicate and background, per 100 fish
    detections kept at conf >= 0.25), seen and unseen, with camera-level 95% intervals: cameras are resampled
    and each resample gives sum(errors) / sum(denominator) * 100. Seen and unseen test cameras are disjoint, so
    the two splits are resampled independently and the difference (unseen minus seen) is taken draw by draw;
    a difference is called real only if its interval excludes zero."""
    out, draws = {}, {}
    for i, s in enumerate(TEST):
        imgs = list(meta[model]["images"][s]); pos = {im: n for n, im in enumerate(imgs)}
        e = error_table(model, s, meta); e = e[e.fish]
        pred, gt, _ = match_split(model, s, imgs)
        n_fish = np.bincount(gt[gt.cls != 0].image_id.map(pos), minlength=len(imgs)).astype(float)
        n_det = np.bincount(pred[pred.kept & (pred.cls != 0)].image_id.map(pos), minlength=len(imgs)).astype(float)
        cnt = {k: np.bincount(e[e.bucket == k].image_id.map(pos), minlength=len(imgs)).astype(float) for k in BUCKETS}
        def stat(idx, cnt=cnt, n_fish=n_fish, n_det=n_det):
            d = {f"{k}_per_100_labelled_fish": 100 * cnt[k][idx].sum() / n_fish[idx].sum() if n_fish[idx].sum() else np.nan
                 for k in BUCKETS}
            d.update({f"{k}_per_100_fish_detections": 100 * cnt[k][idx].sum() / n_det[idx].sum() if n_det[idx].sum() else np.nan
                      for k in RATE_PER_DET})
            return d
        ci, smp = group_bootstrap(np.array([cam[im] for im in imgs]), stat, N_BOOT, SEED + i, return_samples=True)
        point = stat(np.arange(len(imgs))); draws[s] = smp
        out[s] = {"labelled_fish": int(n_fish.sum()), "fish_detections_kept": int(n_det.sum()), "cameras": len(set(cam[im] for im in imgs)),
                  "counts": {k: int(cnt[k].sum()) for k in BUCKETS},
                  "rates": {k: {"value": float(point[k]), "ci_camera": ci[k]} for k in point}}
    diff = {}
    for k in out[TEST[0]]["rates"]:
        a, b = draws[TEST[1]][k], draws[TEST[0]][k]; d = a - b; d = d[~np.isnan(d)]
        lo, hi = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
        diff[k] = {"unseen_minus_seen": out[TEST[1]]["rates"][k]["value"] - out[TEST[0]]["rates"][k]["value"],
                   "ci_camera": (lo, hi), "real_difference": bool(lo > 0 or hi < 0)}
    out["difference"] = diff
    out["method"] = fish_rates.__doc__
    return out


# ---------------- sample of 60 errors with proposed tags ----------------
def image_path(image_id, split):
    return os.path.join(DATA, "images", "test", f"{image_id}.jpg")


def hints(row, gt_img, im):
    """Automatic hints that help the visual check; they are not the tags themselves."""
    import cv2
    H, W = im.shape[:2]; x1, y1, x2, y2 = row.x1, row.y1, row.x2, row.y2
    box = np.array([[x1, y1, x2, y2]]); others = gt_img[["x1", "y1", "x2", "y2"]].to_numpy()
    iou = iou_matrix(box, others)[0] if len(others) else np.zeros(0)
    iou = iou[iou < 0.999]  # drop the box itself when it is a labelled box
    crop = im[int(max(y1, 0)):int(min(y2, H)), int(max(x1, 0)):int(min(x2, W))]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((1, 1), np.uint8)
    k = 128 / max(g.shape); g = cv2.resize(g, (max(int(g.shape[1] * k), 1), max(int(g.shape[0] * k), 1))) if crop.size else g
    edge = 0.01 * max(W, H)
    return {"hint_touches_edge": bool(x1 <= edge or y1 <= edge or x2 >= W - edge or y2 >= H - edge),
            "hint_overlapping_labels": int((iou > 0).sum()), "hint_max_iou_other_label": float(iou.max()) if len(iou) else 0.0,
            "hint_sharpness_laplacian_var": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "hint_bright_pixel_share": float((crop.min(axis=2) > 240).mean()) if crop.size else 0.0,
            "hint_box_size_px": float(np.sqrt(max(x2 - x1, 0) * max(y2 - y1, 0)))}


def sample():
    import cv2
    meta = json.load(open(os.path.join(OUT, "preds_meta.json"))); rng = np.random.default_rng(SEED); picks = []
    for s in TEST:
        e = error_table("int8", s, meta)
        picks.append(e.iloc[rng.choice(len(e), 30, replace=False)])
    smp = pd.concat(picks, ignore_index=True)
    gts = {s: pd.read_parquet(os.path.join(OUT, f"gt_{s}.parquet")) for s in TEST}
    rows = []
    for n, r in smp.iterrows():
        im = cv2.imread(image_path(r.image_id, r.split)); g = gts[r.split]; g = g[g.image_id == r.image_id]
        rows.append({"error_id": f"E{n + 1:02d}", **r.to_dict(), **hints(r, g, im)})
    df = pd.DataFrame(rows)
    df["proposed_tags"] = ""; df["tag_source"] = TAG_SOURCE; df["aniket_tags"] = ""; df["aniket_notes"] = ""
    df.to_csv(os.path.join(OUT, "error_tags.csv"), index=False)
    contact_sheets(df)
    return df


def contact_sheets(df, per_sheet=15):
    """PRIVATE: unblurred crops with context, for tagging only. Never published."""
    import cv2
    os.makedirs(os.path.join(PRIVATE, "tag_sheets"), exist_ok=True)
    tiles = []
    for r in df.itertuples():
        im = cv2.imread(image_path(r.image_id, r.split)); H, W = im.shape[:2]
        w, h = r.x2 - r.x1, r.y2 - r.y1; m = max(w, h) * 0.6 + 20
        X1, Y1, X2, Y2 = int(max(r.x1 - m, 0)), int(max(r.y1 - m, 0)), int(min(r.x2 + m, W)), int(min(r.y2 + m, H))
        c = im[Y1:Y2, X1:X2].copy()
        cv2.rectangle(c, (int(r.x1 - X1), int(r.y1 - Y1)), (int(r.x2 - X1), int(r.y2 - Y1)), (0, 140, 255), 2)
        k = 300 / max(c.shape[:2]); c = cv2.resize(c, (int(c.shape[1] * k), int(c.shape[0] * k)))
        tile = np.full((340, 300, 3), 30, np.uint8); tile[:c.shape[0], :c.shape[1]] = c
        txt = f"{r.error_id} {r.bucket} {r.det_class or '-'}/{r.gt_class or '-'}"
        cv2.putText(tile, txt[:42], (4, 333), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    for s in range(0, len(tiles), per_sheet):
        t = tiles[s:s + per_sheet] + [np.full((340, 300, 3), 30, np.uint8)] * (-len(tiles[s:s + per_sheet]) % 5)
        sheet = np.vstack([np.hstack(t[i:i + 5]) for i in range(0, len(t), 5)])
        cv2.imwrite(os.path.join(PRIVATE, "tag_sheets", f"sheet_{s // per_sheet + 1}.jpg"), sheet)


# ---------------- examples gallery (private until checked) ----------------
def examples(per_bucket=3):
    """3 random INT8 errors per bucket, fish classes only (people are blurred, so a person error cannot be shown).
    Skipped if the crew blur would cover more than half of the error box, or if the camera has a printed rights
    notice. Crew blur: make_showcase.load/blur (Fishnet labels, HaulSight, a COCO person detector, 35% margin),
    and in addition everything outside a margin around the boxes is blurred, because the detectors miss some crew."""
    import cv2
    cwd = os.getcwd(); os.chdir(ROOT)
    try:
        sys.path.insert(0, ROOT)
        from make_showcase import blur, grid, load, picture
    finally:
        os.chdir(cwd)
    meta = json.load(open(os.path.join(OUT, "preds_meta.json"))); rng = np.random.default_rng(SEED)
    e = pd.concat([error_table("int8", s, meta) for s in TEST], ignore_index=True); e = e[e.fish]
    gts = {s: pd.read_parquet(os.path.join(OUT, f"gt_{s}.parquet")) for s in TEST}
    out_dir = os.path.join(PRIVATE, "examples"); os.makedirs(out_dir, exist_ok=True); chosen, pages, crops = [], [], []
    rejected = set(pd.read_csv(REVIEW_FILE).image_id) if os.path.exists(REVIEW_FILE) else set()
    for b in BUCKETS:
        cand = e[e.bucket == b]; order = rng.permutation(len(cand)); got = 0
        for i in order:
            r = cand.iloc[i]
            if str(r.camera) in NOTICE_CAMERAS or r.image_id in rejected:
                continue
            im, people, _ = load(r.image_id, folder=os.path.join(DATA, "images", "test"))
            mask = np.zeros(im.shape[:2], bool); H, W = mask.shape
            for x1, y1, x2, y2 in people:
                px, py = 0.35 * (x2 - x1), 0.35 * (y2 - y1)
                mask[int(max(y1 - py, 0)):int(min(y2 + py, H)), int(max(x1 - px, 0)):int(min(x2 + px, W))] = True
            box = mask[int(max(r.y1, 0)):int(min(r.y2, H)), int(max(r.x1, 0)):int(min(r.x2, W))]
            if box.size == 0 or box.mean() > 0.5:
                continue
            if r.bucket == "missed":
                items = [(f"missed: {r.gt_class}".replace(" tuna", ""), [r.x1, r.y1, r.x2, r.y2], "#ff4d4d", True)]
            else:
                items = []
                items.append((f"{r.det_class} {r.conf:.2f}".replace(" tuna", ""), [r.x1, r.y1, r.x2, r.y2], "#ffb347", False))
                ga = gts[r.split]; ga = ga[ga.image_id == r.image_id]
                if len(ga):  # the best-overlapping labelled box, if it overlaps at all (IoU >= 0.1)
                    iou = iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), ga[["x1", "y1", "x2", "y2"]].to_numpy())[0]
                    if iou.max() >= 0.1:
                        lb = ga.iloc[int(iou.argmax())]
                        items.append((f"label: {NAMES[int(lb.cls)]}".replace(" tuna", ""), [lb.x1, lb.y1, lb.x2, lb.y2], "#4be36b", True))
            group = "camera seen in training" if r.split == "seen_test" else "camera never seen"
            title = f"{b.replace('_', ' ')} ({group})"
            shown = blur(im, people, [])
            small = cv2.resize(im, (max(W // 60, 1), max(H // 60, 1)), interpolation=cv2.INTER_AREA)
            soft = cv2.GaussianBlur(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), W / 90)
            keep = np.zeros((H, W), bool)
            for _, (x1, y1, x2, y2), _, _ in items:
                mx, my = SHARP_MARGIN * (x2 - x1) + 30, SHARP_MARGIN * (y2 - y1) + 30
                keep[int(max(y1 - my, 0)):int(min(y2 + my, H)), int(max(x1 - mx, 0)):int(min(x2 + mx, W))] = True
            shown = np.where(keep[..., None], shown, soft)
            try:
                page = picture(shown, items, 900, title)
            except AssertionError:
                continue
            name = f"{b}_{got + 1}.jpg"; page.save(os.path.join(out_dir, name), quality=92); pages.append(page)
            ys, xs = np.where(keep); crop = shown[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
            k = 360 / crop.shape[0]; crop = cv2.resize(crop, (max(int(crop.shape[1] * k), 1), 360))
            cv2.putText(crop, name, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2); crops.append(crop)
            chosen.append({"file": name, "bucket": b, "split": r.split, "camera": r.camera, "image_id": r.image_id,
                           "det_class": r.det_class, "gt_class": r.gt_class, "conf": r.conf}); got += 1
            if got == per_bucket:
                break
    grid(pages, 3).save(os.path.join(out_dir, "all_examples.jpg"), quality=90)
    rows, row, width = [], [], 0                       # sharp regions only, full resolution, for the by-eye check
    for c in crops:
        if width + c.shape[1] > 1800 and row:
            rows.append(row); row, width = [], 0
        row.append(c); width += c.shape[1] + 8
    rows.append(row)
    W = max(sum(c.shape[1] + 8 for c in r) for r in rows)
    sheet = np.vstack([np.hstack([np.hstack([c, np.full((360, 8, 3), 255, np.uint8)]) for c in r] + [np.full((360, W - sum(c.shape[1] + 8 for c in r), 3), 255, np.uint8)]) for r in rows])
    cv2.imwrite(os.path.join(out_dir, "review_sharp_regions.jpg"), sheet)
    pd.DataFrame(chosen).to_csv(os.path.join(out_dir, "examples.csv"), index=False)
    return pd.DataFrame(chosen)


if __name__ == "__main__":
    git_commit()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "buckets"
    if cmd == "buckets":
        df = buckets()
        for (m, sub), d in df.groupby(["model", "subset"]):
            t = d.pivot(index="bucket", columns="split", values=["count", "share"]).reindex(BUCKETS)
            print(m, sub); print(t.round(3).to_string())
    elif cmd == "sample":
        print(sample()[["error_id", "split", "bucket", "det_class", "gt_class", "hint_touches_edge", "hint_overlapping_labels",
                        "hint_sharpness_laplacian_var", "hint_bright_pixel_share", "hint_box_size_px"]].round(2).to_string(index=False))
    elif cmd == "examples":
        print(examples().to_string(index=False))
