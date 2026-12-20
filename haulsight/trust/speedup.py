"""Re-measure the INT8 vs FP32 OpenVINO speed-up: model-only time, 1 CPU thread, 640 px.

Uses the same timing worker as edge_benchmark.py (fresh process per run, 10 warm-up images, median over 100
validation images). FP32 and INT8 runs are interleaved so a busy moment does not hit one model only.

    python -m haulsight.trust.speedup [--repeats 10]
Output: results/trust/speedup.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
from statistics import median

from haulsight.trust.common import DATA, FP32_OV, INT8_OV, ROOT, provenance, write_json


def one_run(ov_dir, folder, images):
    xml = glob.glob(os.path.join(ov_dir, "*.xml"))[0]
    out = subprocess.run([sys.executable, os.path.join(ROOT, "edge_benchmark.py"), "--images", str(images), "--worker",
                          xml, "640", "1", folder], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    r = json.loads(out.strip().splitlines()[-1])
    assert r["threads"] == 1
    return r["ms"]


if __name__ == "__main__":
    from haulsight.trust.common import git_commit
    git_commit()  # record the code version before this run writes anything
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--images", type=int, default=100)
    a = ap.parse_args()
    folder = os.path.join(DATA, "images", "val")
    files = sorted(glob.glob(f"{folder}/*.jpg"))[:a.images]
    runs = {"fp32": [], "int8": []}
    for i in range(a.repeats):
        for k, d in (("fp32", FP32_OV), ("int8", INT8_OV)):
            runs[k].append(one_run(d, folder, a.images))
        print(i, runs["fp32"][-1], runs["int8"][-1], flush=True)
    import openvino
    med = {k: median(v) for k, v in runs.items()}
    out = {"provenance": provenance({"fp32_openvino": FP32_OV, "int8_openvino": INT8_OV}, {"val_first_n": files}),
           "what": "model-only ms per image (no decode/resize), 1 CPU thread, 640 px, OpenVINO, median over images per run",
           "machine": {"cpu": platform.processor(), "os": platform.platform(), "openvino": openvino.__version__},
           "repeats": a.repeats, "images_per_run": a.images, "runs_ms": runs,
           "median_ms": med, "min_ms": {k: min(v) for k, v in runs.items()}, "max_ms": {k: max(v) for k, v in runs.items()},
           "speedup_of_medians": med["fp32"] / med["int8"],
           "speedup_per_paired_run": [f / i for f, i in zip(runs["fp32"], runs["int8"])]}
    print(json.dumps({k: out[k] for k in ("median_ms", "min_ms", "max_ms", "speedup_of_medians")}, indent=1))
    print("wrote", write_json("speedup.json", out))
