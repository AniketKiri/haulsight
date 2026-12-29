"""What happened to every labelled fish: named correctly, given a wrong name, or missed. Also the full review curve.

error_buckets.json counts wrong names by the detection, so a labelled fish that the model called a person is left out of
its wrong-species rate, and a person called a fish is counted. Here every labelled fish is counted once, whatever the
model called it, so the three outcomes add up to all labelled fish.

    python -m haulsight.trust.outcomes      # needs only the saved predictions and labels in results/trust/
Output: results/trust/fish_outcomes_int8.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from haulsight.trust.common import NAMES, OUT, SEED, derived_provenance, git_commit, write_json
from haulsight.trust.metrics import match_image, routing_curve

CONF, SPLITS, HUMAN = 0.25, ("seen_test", "unseen_test"), NAMES.index("Human")
BOX = ["x1", "y1", "x2", "y2"]


def match(split, images):
    """Every kept detection with its outcome, and every labelled fish with its status, over the images of a split."""
    pred = pd.read_parquet(os.path.join(OUT, f"preds_int8_{split}.parquet")); pred = pred[pred.conf >= CONF]
    gt = pd.read_parquet(os.path.join(OUT, f"gt_{split}.parquet"))
    by_pred, by_gt = dict(tuple(pred.groupby("image_id"))), dict(tuple(gt.groupby("image_id"))); dets, fish = [], []
    for i in images:
        p, g = by_pred.get(i, pred.iloc[:0]), by_gt.get(i, gt.iloc[:0])
        out, took, _, status = match_image(p[BOX].to_numpy(), p.cls, p.conf, g[BOX].to_numpy(), g.cls); gc = g.cls.to_numpy()
        dets += [(c, k, o, gc[t] if t >= 0 else -1) for c, k, o, t in zip(p.cls, p.conf, out, took)]
        fish += [s for s, c in zip(status, gc) if c != HUMAN]
    return pd.DataFrame(dets, columns=["cls", "conf", "outcome", "label"]), pd.Series(fish)


def build():
    load = lambda f: json.load(open(os.path.join(OUT, f)))
    meta, eb, cal = load("preds_meta.json")["int8"], load("error_buckets.json")["models"]["int8"]["fish_rates"], load("calibration_routing_int8.json")
    res = {"method": __doc__, "provenance": derived_provenance(meta["provenance"]), "confidence": CONF, "iou": 0.5, "splits": {}}
    for s in SPLITS:
        d, fish = match(s, meta["images"][s]); n = len(fish); c = fish.value_counts(); w = d[d.outcome == "wrong_species"]
        right, wrong, missed = (int(c[k]) for k in ("found", "misclassified", "missed")); kept = d[d.cls != HUMAN]
        called_person = int(((w.label != HUMAN) & (w.cls == HUMAN)).sum()); person_called_fish = int(((w.label == HUMAN) & (w.cls != HUMAN)).sum())
        # the same matches must give the counts already published in error_buckets.json
        assert right + wrong + missed == n == eb[s]["labelled_fish"] and missed == eb[s]["counts"]["missed"] and len(kept) == eb[s]["fish_detections_kept"]
        assert wrong - called_person + person_called_fish == eb[s]["counts"]["wrong_species"]
        no_label = int((~kept.outcome.isin(["tp", "wrong_species"])).sum())
        err = (d.outcome != "tp").to_numpy(); _, y = routing_curve(1 - d.conf.to_numpy(), err, SEED)
        curve = [float(y[int(np.ceil(p / 100 * len(err) - 1e-9))]) for p in range(101)]
        for p in (5, 10, 20):
            assert abs(curve[p] - cal["splits"][s]["detection_routing"]["at"][f"{p}%"]["caught"]) < 1e-12, (s, p)
        res["splits"][s] = {"images": len(meta["images"][s]), "labelled_fish": n,
                            "counts": {"right_name": right, "wrong_name": wrong, "missed": missed},
                            "per_100_labelled_fish": {"right_name": 100 * right / n, "wrong_name": 100 * wrong / n, "missed": 100 * missed / n},
                            "fish_called_person": called_person, "person_called_fish": person_called_fish,
                            "found_share": (right + wrong) / n, "right_name_share_of_found": right / (right + wrong),
                            "fish_detections": len(kept), "fish_detections_without_label": no_label, "without_label_share": no_label / len(kept),
                            "review_curve_caught_at_percent": curve}
    return res


if __name__ == "__main__":
    git_commit(); r = build(); print(write_json("fish_outcomes_int8.json", r))
    for s in SPLITS:
        print(s, {k: v for k, v in r["splits"][s].items() if k != "review_curve_caught_at_percent"})
