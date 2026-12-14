"""How the detector behaves with less compute: fewer CPU threads, smaller inputs, FP32 vs INT8.

Accuracy is mAP on the Fishnet validation subset. Speed and memory are measured with OpenVINO alone,
in a fresh process per setting, because a deployed device would not load PyTorch. Latency is the median
time for the model itself on real validation images, without image decoding or resizing. Peak memory is
the highest use of the whole process: Python, OpenCV, OpenVINO, the model and one image at a time.

This still runs on a laptop CPU, whose cores are much faster than those of a typical vessel device.
It shows how speed scales with threads and input size. It does not predict speed on target hardware.

Example:
    python edge_benchmark.py --weights <best.pt> --data data/fishnet/data.yaml
Outputs: results/edge_benchmark.csv, .md and .png, and results/edge_benchmark_repeats.csv (fastest, median, slowest)
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--weights")
ap.add_argument("--data", default="data/fishnet/data.yaml")
ap.add_argument("--sizes", type=int, nargs="+", default=[640, 480, 320])
ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
ap.add_argument("--images", type=int, default=100)
ap.add_argument("--repeats", type=int, default=5, help="separate runs per setting; the median is reported")
ap.add_argument("--reuse", action="store_true", help="keep the exported models and their accuracy, and only repeat the timing")
ap.add_argument("--work", default="data/edge", help="folder for the exported models (git-ignored)")
ap.add_argument("--worker", nargs=4, metavar=("XML", "SIZE", "THREADS", "IMAGES"), help=argparse.SUPPRESS)


def peak_mb():
    """Highest memory use of this process so far."""
    if os.name == "nt":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e6


def worker(xml, size, threads, folder, count):
    import cv2, numpy as np, openvino as ov
    size, times = int(size), []
    cv2.setNumThreads(1)
    model = ov.Core().compile_model(xml, "CPU", {"INFERENCE_NUM_THREADS": int(threads), "PERFORMANCE_HINT": "LATENCY"})
    request, files = model.create_infer_request(), sorted(glob.glob(f"{folder}/*.jpg"))[:count]
    for n, p in enumerate(files[:10] + files):       # the first 10 are warm-up
        im = cv2.imread(p); k = size / max(im.shape[:2])
        im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)))
        pad = np.full((size, size, 3), 114, np.uint8); y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
        pad[y:y + im.shape[0], x:x + im.shape[1]] = im
        data = pad[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        t = time.perf_counter(); request.infer({0: data}); dt = time.perf_counter() - t
        if n >= 10: times.append(dt * 1000)
    print(json.dumps({"ms": float(np.median(times)), "mb": peak_mb(), "threads": model.get_property("INFERENCE_NUM_THREADS")}))


if __name__ == "__main__":
    a = ap.parse_args()
    if a.worker:
        worker(*a.worker, a.images); sys.exit()

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd, yaml
    from statistics import median
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # no usage analytics
    os.makedirs("results", exist_ok=True); os.makedirs(a.work, exist_ok=True)
    val = os.path.join(yaml.safe_load(open(a.data))["path"], "images", "val")

    cache = f"{a.work}/models.json"
    models = json.load(open(cache)) if a.reuse else []
    for size in [] if a.reuse else a.sizes:                             # export and score everything first, then time it
        for name, extra in (("FP32", {}), ("INT8", {"quantize": 8, "data": a.data, "split": "train", "fraction": 0.04})):
            pt = f"{a.work}/edge_{size}.pt"; shutil.copy(a.weights, pt)
            folder = str(YOLO(pt).export(format="openvino", imgsz=size, **extra)).rstrip("\\/")
            r = YOLO(folder, task="detect").val(data=a.data, imgsz=size, device="cpu", batch=1, plots=False, verbose=False,
                                                rect=False, workers=0)
            mb = sum(os.path.getsize(f) for f in glob.glob(f"{folder}/*")) / 1e6
            models.append((size, name, glob.glob(f"{folder}/*.xml")[0], mb, float(r.box.map50), float(r.box.map)))
            print(size, name, round(r.box.map50, 3), round(r.box.map, 3), flush=True)

    json.dump(models, open(cache, "w"))

    runs = {}
    for _ in range(a.repeats):                       # interleave the repeats, so a busy moment does not hit one setting only
        for size, name, xml, *_rest in models:
            for th in a.threads:
                out = subprocess.run([sys.executable, __file__, "--images", str(a.images), "--worker", xml, str(size), str(th), val],
                                     capture_output=True, text=True, check=True).stdout
                res = json.loads(out.strip().splitlines()[-1])
                assert res["threads"] == th, f"asked for {th} threads, got {res['threads']}"
                runs.setdefault((size, name, th), []).append(res)

    rows = []
    for size, name, xml, mb, m50, m5095 in models:
        row = {"Input": size, "Model": name, "Size (MB)": round(mb, 1), "mAP50": round(m50, 3), "mAP50-95": round(m5095, 3)}
        for th in a.threads: row[f"ms, {th} thread{'s' * (th > 1)}"] = round(median(r["ms"] for r in runs[size, name, th]), 1)
        row["Peak memory (MB)"] = round(max(r["mb"] for th in a.threads for r in runs[size, name, th]))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("results/edge_benchmark.csv", index=False)
    open("results/edge_benchmark.md", "w").write(df.to_markdown(index=False))
    raw = pd.DataFrame([{"Input": s, "Model": n, "Threads": t, "Fastest ms": round(min(x["ms"] for x in v), 1), "Median ms": round(median(x["ms"] for x in v), 1),
                         "Slowest ms": round(max(x["ms"] for x in v), 1)} for (s, n, t), v in runs.items()])
    raw.to_csv("results/edge_benchmark_repeats.csv", index=False); print(raw.to_string(index=False))
    spread = max((max(x["ms"] for x in v) - min(x["ms"] for x in v)) / median(x["ms"] for x in v) for v in runs.values())
    print(df.to_string(index=False)); print(f"Largest spread between repeats: {spread:.0%}")

    one = f"ms, {a.threads[0]} thread" + "s" * (a.threads[0] > 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, c in (("FP32", "#2a6f97"), ("INT8", "#d9822b")):
        d = df[df.Model == name]; ax.plot(d[one], d["mAP50"], "o-", color=c, label=name)
        for _, r in d.iterrows(): ax.annotate(f"{r['Input']} px", (r[one], r["mAP50"]), textcoords="offset points", xytext=(0, 9) if name == "INT8" else (4, -14), ha="center" if name == "INT8" else "left", fontsize=8, color=c)
    ax.set(xlabel=f"Model time per image on {a.threads[0]} CPU thread (ms, lower is better)", ylabel="Validation mAP50 (higher is better)",
           title="Smaller inputs: speed gained, accuracy lost", ylim=(0, 0.5), xlim=(0, df[one].max() * 1.15))
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("results/edge_benchmark.png", dpi=150)
