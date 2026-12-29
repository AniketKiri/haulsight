"""The final timing run: one script, four setups, everything from the same run.

    1. laptop, 1 thread, original model (FP32)          3. Docker, 1 processor and 1 GB, original model
    2. laptop, 1 thread, compressed model (INT8)        4. Docker, 1 processor and 1 GB, compressed model

Rules, fixed before the run:
- the first 100 validation pictures, 640 px, 10 warm-up pictures, 10 rounds, a fresh process every time
- the order of the four setups changes every round, with a cool-down before every process
- the published value is the middle value (median) of the 10 processes; the lowest and highest are saved too
- if the highest process is more than 25% above the lowest, the table shows the range
- if the original model cannot run in 1 GB, its row says "Needs more than 1 GB"
- the run is published whatever it shows; it is repeated only if something broke (sleep, a crash, an update)

All four setups run worker() below, the same code. Timed: open (decode) the picture, resize and pad it, the model, sort the
results (keep confident boxes, best first, drop overlapping ones). Not timed: reading the file from disk, drawing. Memory is the peak physical memory of the whole
process, as the operating system reports it (peak working set on Windows, maximum resident set in the container).

    python -m haulsight.trust.final_timing --data <folder with data/ and runs/>
Output: results/trust/final_timing.json. Older timing files are kept.
"""
import argparse, glob, json, os, platform, shutil, subprocess, sys, time

ROUNDS, PICTURES, WARMUP, SIZE, COOL_S = 10, 100, 10, 640, 10
SETUPS = {"laptop_fp32": ("laptop", "fp32"), "laptop_int8": ("laptop", "int8"), "docker_fp32": ("docker", "fp32"), "docker_int8": ("docker", "int8")}
ORDERS = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]  # over 4 rounds each setup runs once in every place
LIMITS = ["--cpus=1", "--memory=1g", "--memory-swap=1g"]
KEYS = ("model_ms", "whole_ms", "p95_ms", "peak_mb")
BROWSERS = ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe")


def worker(xml, folder, count):
    """Times one model in this process and prints one JSON line. Needs only OpenVINO, OpenCV and NumPy, so it also runs in the container."""
    import cv2, numpy as np, openvino as ov
    cv2.setNumThreads(1)
    model = ov.Core().compile_model(xml, "CPU", {"INFERENCE_NUM_THREADS": 1, "PERFORMANCE_HINT": "LATENCY"})
    request, files = model.create_infer_request(), sorted(glob.glob(f"{folder}/*.jpg"))[:count]
    infer, whole, boxes = [], [], 0
    for n, p in enumerate(files[:WARMUP] + files):
        raw = np.fromfile(p, np.uint8)
        t0 = time.perf_counter()
        im = cv2.imdecode(raw, cv2.IMREAD_COLOR); k = SIZE / max(im.shape[:2])
        im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)))
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8); y, x = (SIZE - im.shape[0]) // 2, (SIZE - im.shape[1]) // 2
        pad[y:y + im.shape[0], x:x + im.shape[1]] = im
        data = pad[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        t1 = time.perf_counter(); out = next(iter(request.infer({0: data}).values())); t2 = time.perf_counter()
        best = out[0][4:].max(axis=0); keep = best >= 0.25; cx, cy, w, h = out[0][:4, keep]  # sort the results: confident boxes, best first, overlaps dropped
        found = cv2.dnn.NMSBoxes(np.stack([cx - w / 2, cy - h / 2, w, h], 1).tolist(), best[keep].tolist(), 0.25, 0.7)
        t3 = time.perf_counter(); boxes += len(found)
        if n >= WARMUP: infer.append((t2 - t1) * 1000); whole.append((t3 - t0) * 1000)
    assert out.shape == (1, 11, 8400), out.shape  # 4 box values and 7 classes for each possible box
    if os.name == "nt":
        import psutil
        peak = psutil.Process().memory_info().peak_wset / 1e6
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6
    cg = lambda f: open(f"/sys/fs/cgroup/{f}").read().strip() if os.path.exists(f"/sys/fs/cgroup/{f}") else None
    print(json.dumps({"pictures": len(infer), "boxes_found": boxes, "model_ms": float(np.median(infer)), "whole_ms": float(np.median(whole)), "p95_ms": float(np.percentile(whole, 95)),
                      "peak_mb": peak, "threads": model.get_property("INFERENCE_NUM_THREADS"), "cpu_max": cg("cpu.max"), "memory_max": cg("memory.max"),
                      "openvino": ov.__version__, "opencv": cv2.__version__, "numpy": np.__version__, "python": platform.python_version()}))


def ps(command):
    return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout.strip()


def state(seconds):
    """Is the laptop on mains power and idle? Looks at the whole processor for some seconds."""
    import psutil
    return {"on_mains": bool(psutil.sensors_battery() is None or psutil.sensors_battery().power_plugged), "processor_use_percent": psutil.cpu_percent(seconds),
            "browsers_open": sorted({p.info["name"] for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() in BROWSERS})}


def summary(runs):
    from statistics import median
    ok = [r for r in runs if "failed" not in r]
    if len(ok) < len(runs):
        return {"runs": runs, "failed": runs[[("failed" in r) for r in runs].index(True)]["failed"]}
    v = {k: [r[k] for r in runs] for k in KEYS}
    return {"runs": runs, "median": {k: median(x) for k, x in v.items()}, "lowest": {k: min(x) for k, x in v.items()}, "highest": {k: max(x) for k, x in v.items()},
            "range_over_25_percent": {k: max(x) > 1.25 * min(x) for k, x in v.items()}}


def main():
    import psutil
    from haulsight.trust import common
    common.git_commit()  # the code version, before this run writes anything
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=common.ROOT, help="checkout that holds data/ (models and pictures)")
    ap.add_argument("--check-script", metavar="FILE", help="a short check that the script works: 1 round, 12 pictures, written to FILE and never published")
    ap.add_argument("--tag", default="haulsight-edge"); a = ap.parse_args()
    rounds, pictures, cool = (1, 12, 1) if a.check_script else (ROUNDS, PICTURES, COOL_S)
    models = {"fp32": os.path.join(a.data, "data", "edge", "edge_640_openvino_model"), "int8": os.path.join(a.data, "data", "edge", "edge_640_int8_openvino_model")}
    val = os.path.join(a.data, "data", "fishnet", "images", "val"); files = sorted(glob.glob(f"{val}/*.jpg"))[:pictures]; assert len(files) == pictures
    share = os.path.join(a.data, "data", "edge", "final_timing_images"); os.makedirs(share, exist_ok=True)  # laptop and container read the same copies
    for f in files: shutil.copy(f, share)
    assert len(glob.glob(f"{share}/*.jpg")) >= pictures
    before = state(10); print("before:", before, flush=True)
    if not a.check_script:
        assert before["on_mains"], "the laptop is not plugged in"
        assert not before["browsers_open"], f"a browser is open: {before['browsers_open']}"
        assert before["processor_use_percent"] < 5, f"the laptop is not idle: {before['processor_use_percent']}% processor use"
    here, names, runs, t_start = os.path.abspath(__file__), list(SETUPS), {k: [] for k in SETUPS}, time.time()
    for i in range(rounds):
        for place, j in enumerate(ORDERS[i % 4]):
            name = names[j]; where, m = SETUPS[name]; xml = glob.glob(os.path.join(models[m], "*.xml"))[0]
            use = psutil.cpu_percent(cool); mains = state(None)["on_mains"]; t0, w0 = time.monotonic(), time.time()  # processor use by everything else, during the cool-down
            if where == "laptop":
                cmd = [sys.executable, here, "--worker", xml, share, str(pictures)]
            else:
                cmd = ["docker", "run", "--rm", "--network", "none", *LIMITS, "-v", f"{models[m]}:/model:ro", "-v", f"{share}:/images:ro", "-v", f"{here}:/final_timing.py:ro",
                       "--entrypoint", "python", a.tag, "/final_timing.py", "--worker", "/model/" + os.path.basename(xml), "/images", str(pictures)]
            out = subprocess.run(cmd, capture_output=True, text=True)
            r = {"round": i + 1, "place": place + 1, "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(w0)), "seconds": round(time.time() - w0, 1),
                 "processor_use_before_percent": use, "on_mains": mains, "slept": abs((time.time() - w0) - (time.monotonic() - t0)) > 2}
            if out.returncode == 137 and where == "docker":
                r["failed"] = "Needs more than 1 GB"
            elif out.returncode:
                raise SystemExit(f"{name}, round {i + 1} broke with code {out.returncode}\n{out.stderr[-1500:]}")
            else:
                w = json.loads(out.stdout.strip().splitlines()[-1]); assert w["threads"] == 1 and w["pictures"] == pictures, w
                if where == "docker":
                    quota, period = w["cpu_max"].split(); assert int(quota) == int(period) and int(w["memory_max"]) == 2 ** 30, w
                r.update(w)
            runs[name].append(r); print(i + 1, name, "failed" if "failed" in r else {k: round(r[k], 1) for k in KEYS}, f"processor use before {use}%", flush=True)
    res = {k: summary(v) for k, v in runs.items()}
    pick = lambda n, k: res[n]["median"][k] if "median" in res[n] else None
    speed = lambda w, k: pick(w + "_fp32", k) / pick(w + "_int8", k) if pick(w + "_fp32", k) and pick(w + "_int8", k) else None
    soft = lambda n: {k: next((r[k] for r in runs[n] if k in r), None) for k in ("python", "openvino", "opencv", "numpy")}
    report = {"provenance": common.provenance({"fp32_openvino": models["fp32"], "int8_openvino": models["int8"]}, {"val_first_n": files}),
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t_start)), "minutes": round((time.time() - t_start) / 60, 1),
              "machine": {"cpu": ps("(Get-CimInstance Win32_Processor).Name"), "os": platform.platform(), "power_mode": ps("(powercfg /getactivescheme) -replace '.*\\((.*)\\).*','$1'"),
                          "before": before, "after": state(5), "docker": subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True).stdout.strip(),
                          "software_laptop": soft("laptop_fp32"), "software_docker": soft("docker_int8")},
              "settings": {"input": SIZE, "threads": 1, "pictures": pictures, "warmup": WARMUP, "processes": rounds, "cool_down_s": cool, "docker_limits": " ".join(LIMITS),
                           "order": [[names[j] for j in ORDERS[i % 4]] for i in range(rounds)],
                           "timed": "open (decode), resize and pad, model, sort results (keep confident boxes, best first, drop overlapping ones); not reading the file or drawing",
                           "p95": "95th percentile of the whole step over the pictures of one process", "published": "median over the processes; lowest and highest saved",
                           "peak_mb": "peak physical memory of the whole process, as the operating system reports it"},
              "setups": res, "speedup": {w: {k: speed(w, k) for k in ("model_ms", "whole_ms")} for w in ("laptop", "docker")}}
    if a.check_script:
        json.dump(report, open(a.check_script, "w"), indent=1); print("script check written to", a.check_script, "(not for publishing)")
    else:
        print("wrote", common.write_json("final_timing.json", report))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
