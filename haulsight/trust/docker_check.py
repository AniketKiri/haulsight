"""Re-measure "about 32 ms per image under 1 CPU / 1 GB": INT8 OpenVINO, 640 px, in Docker with --cpus=1
--memory=1g --memory-swap=1g, using the same container and docker/bench.py as emulated_edge.py.
Run with nothing else running on the machine.

    python -m haulsight.trust.docker_check [--repeats 5]
Output: results/trust/docker_check.json (labelled "emulated 1 CPU / 1 GB on <CPU model>")
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from statistics import median

from haulsight.trust.common import DATA, INT8_OV, ROOT, git_commit, provenance, write_json


def cpu_name():
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return platform.processor()


if __name__ == "__main__":
    git_commit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--tag", default="haulsight-edge")
    a = ap.parse_args()
    subprocess.run(["docker", "build", "-q", "-t", a.tag, os.path.join(ROOT, "docker")], check=True, capture_output=True)
    share = os.path.join(ROOT, "data", "edge", "container_images"); shutil.rmtree(share, ignore_errors=True); os.makedirs(share)
    val = os.path.join(DATA, "images", "val"); files = sorted(os.listdir(val))[:a.images]
    for f in files:
        shutil.copy(os.path.join(val, f), share)
    runs = []
    for i in range(a.repeats):
        out = subprocess.run(["docker", "run", "--rm", "--network", "none", "--cpus=1", "--memory=1g", "--memory-swap=1g",
                              "-v", f"{INT8_OV}:/model:ro", "-v", f"{share}:/images:ro", a.tag, "/model/edge_640.xml", "640", "1",
                              str(a.images)], capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(f"run {i} failed with code {out.returncode} (137 means out of memory)\n{out.stderr[-800:]}")
        r = json.loads(out.stdout.strip().splitlines()[-1]); quota, period = r["cpu_max"].split()
        assert int(quota) / int(period) == 1.0 and int(r["memory_max"]) == 2**30 and r["images"] == a.images, r
        runs.append(r); print(i, {k: r[k] for k in ("model_ms", "whole_ms", "p95_ms", "peak_mb")}, flush=True)
    dv = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True).stdout.strip()
    cpu = cpu_name()
    res = {"provenance": provenance({"int8_openvino": INT8_OV}, {"val_first_n": [os.path.join(val, f) for f in files]}),
           "label": f"emulated 1 CPU / 1 GB on {cpu}",
           "machine": {"cpu": cpu, "host_os": platform.platform(), "docker": dv, "openvino_in_container": "2026.5.1 (docker/Dockerfile)"},
           "settings": {"input": 640, "threads": 1, "images_per_run": a.images, "repeats": a.repeats, "limits": "--cpus=1 --memory=1g --memory-swap=1g"},
           "runs": runs,
           "median": {k: median(r[k] for r in runs) for k in ("model_ms", "whole_ms", "p95_ms")},
           "min_model_ms": min(r["model_ms"] for r in runs), "max_model_ms": max(r["model_ms"] for r in runs),
           "peak_mb": max(r["peak_mb"] for r in runs)}
    print(json.dumps({k: res[k] for k in ("label", "median", "min_model_ms", "max_model_ms", "peak_mb")}, indent=1))
    print("wrote", write_json("docker_check.json", res))
