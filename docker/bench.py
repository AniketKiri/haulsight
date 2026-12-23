"""Runs inside the container: time one OpenVINO model on mounted images and print one JSON line."""
import glob, json, os, resource, sys, time
import cv2, numpy as np, openvino as ov

xml, size, threads, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cv2.setNumThreads(threads)
model = ov.Core().compile_model(xml, "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"})
request, files = model.create_infer_request(), sorted(glob.glob("/images/*.jpg"))[:count]
infer, post, whole = [], [], []
for n, p in enumerate(files[:10] + files):           # the first 10 are warm-up
    raw = np.fromfile(p, np.uint8)                   # reading the file is not timed: the mount is not a real disk
    t0 = time.perf_counter()
    im = cv2.imdecode(raw, cv2.IMREAD_COLOR); k = size / max(im.shape[:2])
    im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)))
    pad = np.full((size, size, 3), 114, np.uint8); y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
    pad[y:y + im.shape[0], x:x + im.shape[1]] = im
    data = pad[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    t1 = time.perf_counter(); out = next(iter(request.infer({0: data}).values())); t2 = time.perf_counter()
    arr = out[0]
    _ = int(np.sum(arr[:, 4] >= 0.25)) if (arr.ndim == 2 and arr.shape[1] == 6) else int(np.sum(arr[4:].max(axis=0) >= 0.25))
    t3 = time.perf_counter()
    if n >= 10:
        infer.append((t2 - t1) * 1000)
        post.append((t3 - t2) * 1000)
        whole.append((t3 - t0) * 1000)

def cgroup(name):
    try: return open(f"/sys/fs/cgroup/{name}").read().strip()
    except OSError: return None
print(json.dumps({"images": len(infer), "model_ms": float(np.median(infer)), "postprocess_ms": float(np.median(post)),
                  "whole_ms": float(np.median(whole)), "p95_ms": float(np.percentile(whole, 95)),
                  "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6, "cpu_max": cgroup("cpu.max"), "memory_max": cgroup("memory.max"),
                  "threads": model.get_property("INFERENCE_NUM_THREADS")}))
