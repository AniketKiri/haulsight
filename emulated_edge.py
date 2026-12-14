"""Emulated edge limits: the INT8 model in a Docker container with a capped CPU and memory budget.

The caps limit how much CPU time and memory the container may use. They do not change the processor:
each core is still a fast laptop core, with its instruction set, cache and memory speed. So this shows
that the model fits and runs within a small budget. It does not show the speed of any real edge device.

Run edge_benchmark.py first, because this uses the INT8 models that it exports.
Example:
    python emulated_edge.py
Outputs: results/emulated_edge_limits.csv and .md
"""
import argparse, json, os, shutil, subprocess
from statistics import median
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[640, 480, 320])
ap.add_argument("--limits", nargs="+", default=["1:1g", "2:2g"], help="CPUs:memory")
ap.add_argument("--images", type=int, default=100)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--tag", default="haulsight-edge")
a = ap.parse_args()

subprocess.run(["docker", "build", "-q", "-t", a.tag, "docker"], check=True)
share = os.path.abspath("data/edge/container_images"); shutil.rmtree(share, ignore_errors=True); os.makedirs(share)
for f in sorted(os.listdir("data/fishnet/images/val"))[:a.images]: shutil.copy(f"data/fishnet/images/val/{f}", share)

runs = {}
for _ in range(a.repeats):
    for size in a.sizes:
        for limit in a.limits:
            cpus, mem = limit.split(":")
            out = subprocess.run(["docker", "run", "--rm", "--network", "none", f"--cpus={cpus}", f"--memory={mem}", f"--memory-swap={mem}",
                                  "-v", f"{os.path.abspath(f'data/edge/edge_{size}_int8_openvino_model')}:/model:ro", "-v", f"{share}:/images:ro",
                                  a.tag, f"/model/edge_{size}.xml", str(size), cpus, str(a.images)], capture_output=True, text=True)
            if out.returncode: raise SystemExit(f"{limit} at {size} px failed with code {out.returncode} (137 means out of memory)\n{out.stderr[-800:]}")
            r = json.loads(out.stdout.strip().splitlines()[-1]); quota, period = r["cpu_max"].split()
            assert int(quota) / int(period) == float(cpus) and int(r["memory_max"]) == int(mem[:-1]) * 2**30 and r["images"] == a.images, r
            runs.setdefault((size, limit), []).append(r)

rows = []
for (size, limit), v in runs.items():
    cpus, mem = limit.split(":"); m = lambda k: round(median(r[k] for r in v), 1)
    rows.append({"Emulated limit": f"{cpus} CPU{'s' * (cpus != '1')}, {mem[:-1]} GB", "Input": size, "Model ms": m("model_ms"), "Decode, resize and model ms": m("whole_ms"),
                 "95th percentile ms": m("p95_ms"), "Fastest to slowest run, model ms": f"{min(r['model_ms'] for r in v):.1f} to {max(r['model_ms'] for r in v):.1f}",
                 "Peak memory (MB)": round(max(r["peak_mb"] for r in v))})
df = pd.DataFrame(rows).sort_values(["Emulated limit", "Input"], ascending=[True, False])
df.to_csv("results/emulated_edge_limits.csv", index=False)
open("results/emulated_edge_limits.md", "w").write(df.to_markdown(index=False))
print(df.to_string(index=False))
