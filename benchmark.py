"""Export a trained detector to edge formats and benchmark size, CPU speed and accuracy.

Formats compared (all run on CPU, the way an edge device would):
  1. PyTorch FP32 (baseline)
  2. ONNX FP32
  3. OpenVINO FP32
  4. OpenVINO INT8 (post-training quantisation, calibrated on the training images)

Example:
    python benchmark.py --weights <best.pt path printed by train.py> --data data/fishnet/data.yaml
Outputs: results/benchmark.csv, results/benchmark.md, results/per_class.md, results/speed_vs_accuracy.png

Timing: every format is timed several times in alternating order, after all accuracy runs, and the median pass
is reported. "Whole call" includes reading and resizing the image. "Model only" is the network by itself.
--timing-only repeats the timing for models that are already exported and keeps the saved accuracy.

Every format gets the same square input (rect=False). Ultralytics otherwise gives the PyTorch model
a smaller rectangular input than the fixed-shape exports, which would make the speeds incomparable.
"""
import argparse, os, time, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO, settings
settings.update({"sync": False})  # no usage analytics

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--calib-fraction", type=float, default=0.04, help="share of training images used for INT8 calibration")
ap.add_argument("--timing-images", type=int, default=100, help="images used for the latency test")
ap.add_argument("--repeats", type=int, default=5, help="timing passes per format; the median is reported")
ap.add_argument("--timing-only", action="store_true", help="keep the exports and accuracy, repeat only the timing")

def size_mb(path):
    if os.path.isdir(path):
        return sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "**", "*"), recursive=True) if os.path.isfile(f)) / 1e6
    return os.path.getsize(path) / 1e6

def val_images(data_yaml):
    from ultralytics.data.utils import check_det_dataset
    v = check_det_dataset(data_yaml)["val"]
    v = v if isinstance(v, str) else v[0]
    if v.endswith(".txt"):
        return [l.strip() for l in open(v) if l.strip()]
    return sorted(f for f in glob.glob(os.path.join(v, "**", "*"), recursive=True)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))

def time_pass(path, images, imgsz):
    """Median (whole call, model only) in ms for one freshly loaded model."""
    model = YOLO(path, task="detect"); run = lambda im: model.predict(im, imgsz=imgsz, device="cpu", verbose=False, rect=False)[0]
    for im in images[:10]: run(im)             # warm-up
    whole, net = [], []
    for im in images:
        t = time.perf_counter(); r = run(im)
        whole.append((time.perf_counter() - t) * 1000); net.append(r.speed["inference"])
    return float(np.median(whole)), float(np.median(net))

if __name__ == "__main__":  # needed on Windows
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    stem = os.path.splitext(a.weights)[0]
    variants = [("PyTorch FP32", a.weights), ("ONNX FP32", f"{stem}.onnx"),
                ("OpenVINO FP32", f"{stem}_openvino_model"), ("OpenVINO INT8", f"{stem}_int8_openvino_model")]
    rows, results = [], {}
    if a.timing_only:
        rows = pd.read_csv("results/benchmark.csv")[["Model", "Size (MB)", "mAP50", "mAP50-95"]].to_dict("records")
    else:
        print("Exporting...")
        YOLO(a.weights).export(format="onnx", imgsz=a.imgsz)
        YOLO(a.weights).export(format="openvino", imgsz=a.imgsz)
        YOLO(a.weights).export(format="openvino", imgsz=a.imgsz, quantize=8, data=a.data, split="train", fraction=a.calib_fraction)
        for name, path in variants:
            print(f"\n=== {name} ===")
            r = results[name] = YOLO(path, task="detect").val(data=a.data, imgsz=a.imgsz, device="cpu", batch=1, plots=False, verbose=False, rect=False, workers=0)
            rows.append({"Model": name, "Size (MB)": round(size_mb(path), 1), "mAP50": round(float(r.box.map50), 3), "mAP50-95": round(float(r.box.map), 3)})

    imgs = val_images(a.data)[: a.timing_images]
    print(f"Timing on {len(imgs)} validation images (CPU, batch 1), {a.repeats} passes")
    passes = {name: [] for name, _ in variants}
    for k in range(a.repeats):
        for name, path in variants[k % 4:] + variants[:k % 4]: passes[name].append(time_pass(path, imgs, a.imgsz))
    for row in rows:
        whole, net = zip(*passes[row["Model"]])
        row.update({"Whole call (ms)": round(float(np.median(whole)), 1), "Whole call, fastest to slowest pass": f"{min(whole):.1f} to {max(whole):.1f}",
                    "Model only (ms)": round(float(np.median(net)), 1), "Model only, fastest to slowest pass": f"{min(net):.1f} to {max(net):.1f}"})
    df = pd.DataFrame(rows)
    df.to_csv("results/benchmark.csv", index=False)
    open("results/benchmark.md", "w").write(df.to_markdown(index=False))
    print("\n" + df.to_string(index=False))

    if results:
        per_class = pd.DataFrame([{"Class": r.names[c], "Val boxes": int(r.nt_per_class[c]),
                                   **{f"{v} mAP50-95": round(float(results[v].box.maps[c]), 3) for v in ("PyTorch FP32", "OpenVINO INT8")}}
                                  for c in r.names])
        open("results/per_class.md", "w").write(per_class.to_markdown(index=False))
        print("\n" + per_class.to_string(index=False))

    plt.figure(figsize=(6, 4))
    for _, r in df.iterrows():
        plt.scatter(r["Whole call (ms)"], r["mAP50-95"], s=60, label=r["Model"])
    plt.legend(loc="lower left")
    plt.xlabel("CPU time per image, including loading and resizing it (ms, lower is better)")
    plt.ylabel("mAP50-95 (higher is better)")
    plt.title("Speed vs accuracy on CPU"); plt.ylim(0, df["mAP50-95"].max() * 1.2); plt.xlim(0, df["Whole call (ms)"].max() * 1.15)
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/speed_vs_accuracy.png", dpi=150)
    print("\nSaved results/benchmark.csv, results/benchmark.md, results/speed_vs_accuracy.png")
