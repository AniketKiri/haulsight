"""Portable edge runtime benchmark: ONNX Runtime (FP32 & INT8) vs OpenVINO (FP32 & INT8).

Why this matters: OpenVINO excels on Intel x86 CPUs, whereas many real vessel edge devices
use ARM64 CPUs (Raspberry Pi 5, Jetson Orin Nano CPU fallback). ONNX Runtime runs cleanly
across both x86 and ARM64.

Also reports a full stage-by-stage latency breakdown:
  - decode_ms: JPEG decode from memory buffer
  - preprocess_ms: letterbox resize + RGB CHW float32 scaling
  - infer_ms: neural network forward pass
  - postprocess_ms: box filtering / decoding from raw output tensor

Usage:
    python onnx_edge_benchmark.py --weights runs/detect/runs/fish/weights/best.pt --data data/fishnet/data.yaml
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time
from statistics import median
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd


def letterbox(im: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = im.shape[:2]
    k = size / max(h, w)
    nh, nw = round(h * k), round(w * k)
    resized = cv2.resize(im, (nw, nh))
    pad = np.full((size, size, 3), 114, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    pad[y0:y0 + nh, x0:x0 + nw] = resized
    tensor = pad[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), k, (x0, y0)


def decode_yolo26_output(output: np.ndarray, conf_thresh: float = 0.25) -> int:
    """Minimal postprocess matching YOLO26 end-to-end [1, N, 6] or classic [1, C+4, N] outputs."""
    arr = output[0]
    if arr.ndim == 2 and arr.shape[1] == 6:
        # YOLO26 end-to-end NMS-free: [x1, y1, x2, y2, score, cls]
        return int(np.sum(arr[:, 4] >= conf_thresh))
    if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
        # Classic [4+C, N] layout
        scores = arr[4:].max(axis=0)
        return int(np.sum(scores >= conf_thresh))
    return int(arr.size > 0)


def bench_ort(onnx_path: str, files: List[str], size: int, threads: int, warmup: int = 10) -> Dict[str, float]:
    import onnxruntime as ort
    cv2.setNumThreads(1)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    t_dec, t_pre, t_inf, t_post = [], [], [], []
    raw_bufs = [np.fromfile(p, dtype=np.uint8) for p in files]
    for n, buf in enumerate(raw_bufs[:warmup] + raw_bufs):
        t0 = time.perf_counter()
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        x, _, _ = letterbox(im, size)
        t2 = time.perf_counter()
        outs = sess.run(None, {in_name: x})
        t3 = time.perf_counter()
        _ = decode_yolo26_output(outs[0], conf_thresh=0.25)
        t4 = time.perf_counter()
        if n >= warmup:
            t_dec.append((t1 - t0) * 1000.0)
            t_pre.append((t2 - t1) * 1000.0)
            t_inf.append((t3 - t2) * 1000.0)
            t_post.append((t4 - t3) * 1000.0)
    total = [a + b + c + d for a, b, c, d in zip(t_dec, t_pre, t_inf, t_post)]
    return {
        "decode_ms": float(np.median(t_dec)),
        "preprocess_ms": float(np.median(t_pre)),
        "infer_ms": float(np.median(t_inf)),
        "postprocess_ms": float(np.median(t_post)),
        "total_ms": float(np.median(total)),
        "p95_total_ms": float(np.percentile(total, 95)),
    }


def bench_ov(xml_path: str, files: List[str], size: int, threads: int, warmup: int = 10) -> Dict[str, float]:
    import openvino as ov
    cv2.setNumThreads(1)
    model = ov.Core().compile_model(xml_path, "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"})
    req = model.create_infer_request()

    t_dec, t_pre, t_inf, t_post = [], [], [], []
    raw_bufs = [np.fromfile(p, dtype=np.uint8) for p in files]
    for n, buf in enumerate(raw_bufs[:warmup] + raw_bufs):
        t0 = time.perf_counter()
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        x, _, _ = letterbox(im, size)
        t2 = time.perf_counter()
        res = req.infer({0: x})
        t3 = time.perf_counter()
        out_arr = next(iter(res.values()))
        _ = decode_yolo26_output(out_arr, conf_thresh=0.25)
        t4 = time.perf_counter()
        if n >= warmup:
            t_dec.append((t1 - t0) * 1000.0)
            t_pre.append((t2 - t1) * 1000.0)
            t_inf.append((t3 - t2) * 1000.0)
            t_post.append((t4 - t3) * 1000.0)
    total = [a + b + c + d for a, b, c, d in zip(t_dec, t_pre, t_inf, t_post)]
    return {
        "decode_ms": float(np.median(t_dec)),
        "preprocess_ms": float(np.median(t_pre)),
        "infer_ms": float(np.median(t_inf)),
        "postprocess_ms": float(np.median(t_post)),
        "total_ms": float(np.median(total)),
        "p95_total_ms": float(np.percentile(total, 95)),
    }


def make_onnx_int8(onnx_fp32: str, onnx_int8: str, calib_files: List[str], size: int) -> str:
    """Static QDQ INT8 quantization with ONNX Runtime, calibrated on training images only."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_fp32, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self, paths: List[str]):
            self.paths = iter(paths)

        def get_next(self):
            p = next(self.paths, None)
            if p is None:
                return None
            im = cv2.imread(p)
            x, _, _ = letterbox(im, size)
            return {in_name: x}

    quantize_static(
        model_input=onnx_fp32,
        model_output=onnx_int8,
        calibration_data_reader=Reader(calib_files),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    return onnx_int8


def make_onnx_dynamic_int8(onnx_fp32: str, onnx_dyn: str) -> str:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(model_input=onnx_fp32, model_output=onnx_dyn, weight_type=QuantType.QUInt8)
    return onnx_dyn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/fish/weights/best.pt")
    ap.add_argument("--data", default="data/fishnet/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--calib-images", type=int, default=120)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--work", default="data/edge")
    a = ap.parse_args()

    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    os.makedirs("results", exist_ok=True)
    os.makedirs(a.work, exist_ok=True)

    stem = os.path.splitext(a.weights)[0]
    onnx_fp32 = f"{stem}.onnx"
    ov_fp32_dir = f"{stem}_openvino_model"
    ov_int8_dir = f"{stem}_int8_openvino_model"
    onnx_qdq = os.path.join(a.work, f"ort_qdq_int8_{a.imgsz}.onnx")

    if not os.path.exists(onnx_fp32):
        YOLO(a.weights).export(format="onnx", imgsz=a.imgsz)
    if not os.path.exists(ov_fp32_dir):
        YOLO(a.weights).export(format="openvino", imgsz=a.imgsz)
    if not os.path.exists(ov_int8_dir):
        YOLO(a.weights).export(format="openvino", imgsz=a.imgsz, quantize=8, data=a.data, split="train", fraction=0.04)

    train_files = sorted(glob.glob("data/fishnet/images/train/*.jpg"))[:a.calib_images]
    val_files = sorted(glob.glob("data/fishnet/images/val/*.jpg"))[:a.images]

    # Preprocess ONNX model for clean static quantization (fallback to dynamic if shape infer fails)
    if not os.path.exists(onnx_qdq):
        print("Quantizing ONNX Runtime INT8 (QDQ, training-only calibration)...", flush=True)
        try:
            make_onnx_int8(onnx_fp32, onnx_qdq, train_files, a.imgsz)
            quant_kind = "ORT INT8 (QDQ)"
        except Exception as exc:
            print(f"QDQ quantization failed ({exc}); falling back to dynamic INT8.", flush=True)
            make_onnx_dynamic_int8(onnx_fp32, onnx_qdq)
            quant_kind = "ORT INT8 (dynamic)"
    else:
        quant_kind = "ORT INT8 (QDQ)"

    variants = [
        ("ONNX Runtime FP32", onnx_fp32, "ort"),
        (quant_kind, onnx_qdq, "ort"),
        ("OpenVINO FP32", glob.glob(f"{ov_fp32_dir}/*.xml")[0], "ov"),
        ("OpenVINO INT8", glob.glob(f"{ov_int8_dir}/*.xml")[0], "ov"),
    ]

    # Score mAP on full validation split (fair comparison across runtimes)
    scores: Dict[str, Tuple[float, float]] = {}
    for name, path, kind in variants:
        eval_path = path if kind == "ort" else os.path.dirname(path)
        print(f"Scoring {name} on val split...", flush=True)
        r = YOLO(eval_path, task="detect").val(data=a.data, imgsz=a.imgsz, device="cpu", batch=1, plots=False, verbose=False, rect=False, workers=0)
        scores[name] = (float(r.box.map50), float(r.box.map))

    # Latency breakdown with repeating alternating passes
    rows = []
    for th in a.threads:
        collected = {name: [] for name, _, _ in variants}
        for k in range(a.repeats):
            order = variants[k % len(variants):] + variants[:k % len(variants)]
            for name, path, kind in order:
                res = bench_ort(path, val_files, a.imgsz, th) if kind == "ort" else bench_ov(path, val_files, a.imgsz, th)
                collected[name].append(res)
        for name, path, kind in variants:
            size_mb = (os.path.getsize(path) if kind == "ort" else sum(os.path.getsize(f) for f in glob.glob(f"{os.path.dirname(path)}/*"))) / 1e6
            m50, m5095 = scores[name]
            med = lambda k: round(median(x[k] for x in collected[name]), 2)
            rows.append({
                "Runtime": name,
                "Threads": th,
                "Size (MB)": round(size_mb, 1),
                "mAP50": round(m50, 3),
                "mAP50-95": round(m5095, 3),
                "Decode (ms)": med("decode_ms"),
                "Preprocess (ms)": med("preprocess_ms"),
                "Infer (ms)": med("infer_ms"),
                "Postprocess (ms)": med("postprocess_ms"),
                "Total (ms)": med("total_ms"),
                "p95 Total (ms)": med("p95_total_ms"),
            })

    df = pd.DataFrame(rows)
    df.to_csv("results/runtime_comparison.csv", index=False)
    md = [
        "# Portable edge runtime comparison (ONNX Runtime vs OpenVINO)",
        "",
        f"Laptop CPU (Intel x86), {a.imgsz} px input, {a.images} val images, median of {a.repeats} alternating passes. "
        "ONNX Runtime is included because it also targets ARM64 vessel devices (e.g. Raspberry Pi 5 / Jetson CPU).",
        "",
        df.to_markdown(index=False),
        "",
    ]
    with open("results/runtime_comparison.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
