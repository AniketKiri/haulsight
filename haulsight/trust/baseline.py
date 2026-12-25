"""Step 0: reproduce the baseline before building on it.

Re-evaluates the FP32 detector and the INT8 OpenVINO export on val, seen-camera test and unseen-camera test,
re-times both OpenVINO models on 1 CPU thread with the same worker as edge_benchmark.py, and records split sizes.

    python -m haulsight.trust.baseline
Output: results/trust/baseline.json
"""
from __future__ import annotations

import collections
import glob
import json
import os
import subprocess
import sys
from statistics import median

import yaml

from haulsight.trust.common import (CSV, DATA, FP32_OV, FP32_PT, INT8_OV, NAMES, ROOT, WORK, camera_map, read_labels,
                                    provenance, splits, stem, write_json)


def split_sizes(files, cam):
    """Instances after removing exact duplicate label rows (what Ultralytics scores against), plus the raw count."""
    inst, raw = collections.Counter(), 0
    for p in files:
        raw += len(read_labels(p, dedupe=False))
        for row in read_labels(p, dedupe=True):
            inst[NAMES[int(row[0])]] += 1
    return {"images": len(files), "cameras": len({cam[stem(p)] for p in files}),
            "instances": sum(inst.values()), "instances_per_class": {n: inst.get(n, 0) for n in NAMES},
            "raw_label_rows_including_exact_duplicates": raw}


def evaluate(weights, files, name, device, batch, rect):
    from ultralytics import YOLO
    os.makedirs(WORK, exist_ok=True)
    lst, yml = os.path.join(WORK, f"{name}.txt"), os.path.join(WORK, f"{name}.yaml")
    open(lst, "w").write("\n".join(files) + "\n")
    cfg = yaml.safe_load(open(os.path.join(DATA, "data.yaml")))
    yaml.safe_dump({**cfg, "val": lst}, open(yml, "w"), sort_keys=False)
    r = YOLO(weights, task="detect").val(data=yml, imgsz=640, device=device, batch=batch, rect=rect, workers=0,
                                         plots=False, verbose=False)
    return {"precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)}


def time_model(ov_dir, folder, repeats=5, images=100):
    xml = glob.glob(os.path.join(ov_dir, "*.xml"))[0]
    runs = []
    for _ in range(repeats):
        out = subprocess.run([sys.executable, os.path.join(ROOT, "edge_benchmark.py"), "--images", str(images),
                              "--worker", xml, "640", "1", folder], capture_output=True, text=True, check=True, cwd=ROOT).stdout
        runs.append(json.loads(out.strip().splitlines()[-1]))
    assert all(r["threads"] == 1 for r in runs)
    return {"median_ms_1_thread": median(r["ms"] for r in runs), "runs_ms": [r["ms"] for r in runs],
            "peak_mb": max(r["mb"] for r in runs), "images": images, "repeats": repeats}


def folder_mb(d):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*"))) / 1e6


if __name__ == "__main__":
    from haulsight.trust.common import git_commit
    git_commit()  # record the code version before this run writes anything
    if "--sizes-only" in sys.argv:  # correct split sizes in the saved file without re-running evaluation or timing
        path = os.path.join(ROOT, "results", "trust", "baseline.json"); out = json.load(open(path))
        sp, cam = splits(), camera_map()
        out["split_sizes"] = {k: split_sizes(sp[k], cam) for k in out["split_sizes"]}
        out["split_sizes_note"] = ("instances exclude exact duplicate label rows (Fishnet CSV repeats some boxes under a new "
                                   "bbox_id); Ultralytics drops these too. Corrected after the first run, metrics unchanged.")
        print(json.dumps(out["split_sizes"], indent=1)); write_json("baseline.json", out); sys.exit()
    from ultralytics import settings
    settings.update({"sync": False})
    sp, cam = splits(), camera_map()
    eval_splits = {k: sp[k] for k in ("val", "seen_test", "unseen_test")}
    out = {"provenance": provenance({"fp32_pt": FP32_PT, "fp32_openvino": FP32_OV, "int8_openvino": INT8_OV}, eval_splits),
           "split_sizes": {k: split_sizes(v, cam) for k, v in eval_splits.items()},
           "settings": {"imgsz": 640, "fp32_pt": "GPU, batch 8, rect (as evaluate.py)",
                        "openvino": "CPU, batch 1, rect False (as edge_benchmark.py)"},
           "metrics": {}, "size_mb": {"fp32_openvino": folder_mb(FP32_OV), "int8_openvino": folder_mb(INT8_OV)}}
    for split, files in eval_splits.items():
        out["metrics"][f"fp32_pt/{split}"] = evaluate(FP32_PT, files, f"fp32pt_{split}", "0", 8, True)
        for tag, d in (("fp32_openvino", FP32_OV), ("int8_openvino", INT8_OV)):
            out["metrics"][f"{tag}/{split}"] = evaluate(d, files, f"{tag}_{split}", "cpu", 1, False)
        print(split, {k: round(v["mAP50"], 3) for k, v in out["metrics"].items() if k.endswith(split)}, flush=True)
    if "--accuracy-only" in sys.argv:  # accuracy re-run from a clean commit; leaves baseline.json and its timing alone
        out["note"] = "accuracy part of baseline.py only (no timing), re-run from a clean commit to check baseline.json"
        print("wrote", write_json("baseline_accuracy_clean.json", out)); sys.exit()
    val_folder = os.path.join(DATA, "images", "val")
    out["latency"] = {"fp32_openvino": time_model(FP32_OV, val_folder), "int8_openvino": time_model(INT8_OV, val_folder)}
    print(json.dumps(out, indent=1))
    print("wrote", write_json("baseline.json", out))
