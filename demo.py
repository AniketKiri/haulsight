"""Run a detector on a video and save an annotated clip with live FPS.

Example:
    python demo.py --weights runs/fish/weights/best_int8_openvino_model --video sample.mp4
"""
import argparse, time, cv2
from ultralytics import YOLO, settings
settings.update({"sync": False})  # no usage analytics

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True, help=".pt file or exported model folder/file")
ap.add_argument("--video", required=True)
ap.add_argument("--out", default="results/demo.mp4")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default="cpu")
ap.add_argument("--conf", type=float, default=0.3)
a = ap.parse_args()

model = YOLO(a.weights, task="detect")
cap = cv2.VideoCapture(a.video)
fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
n, total = 0, 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.perf_counter()
    res = model.predict(frame, imgsz=a.imgsz, device=a.device, conf=a.conf, verbose=False)[0]
    dt = time.perf_counter() - t
    n += 1
    if n > 1: total += dt  # skip first frame (model warm-up)
    img = res.plot()
    cv2.putText(img, f"{1/dt:.1f} FPS ({a.device})  |  {len(res.boxes)} detections", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    out.write(img)
cap.release(); out.release()
print(f"Processed {n} frames, average {(n-1)/total:.1f} FPS on {a.device} (excluding warm-up). Saved {a.out}")
