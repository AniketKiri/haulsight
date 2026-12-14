"""Edge pipeline for one fishing event: from on-board video to a compact, reviewable catch record.

What it does, per frame, only while the sensors say gear is being hauled:
  1. Detect catch and people with a compact (e.g. INT8) detector.
  2. Track objects so each fish is counted once, not once per frame.
  3. Blur people before anything is stored or sent (crew privacy).
  4. Flag uncertain tracks (low confidence or species flipping) for human review.
At the end it writes a small JSON event record, the kind of payload a vessel gateway could send
over satellite or cellular, and reports how much computation and bandwidth were saved.

Sensor input (optional): CSV with columns t_seconds,hauling (1 while gear is hauled).
Use --simulate-haul START END to mark a haul window when you have no sensor file.

Example:
    python event_pipeline.py --weights runs/detect/runs/fish/weights/best_int8_openvino_model \
        --video haul_clip.mp4 --simulate-haul 5 40 --privacy-class Human
"""
import argparse, csv, json, os, time
from collections import Counter, defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO, settings
settings.update({"sync": False})

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--sensors", help="CSV with t_seconds,hauling")
ap.add_argument("--simulate-haul", nargs=2, type=float, metavar=("START", "END"))
ap.add_argument("--privacy-class", default="Human", help="class name to blur (Human for Fishnet, person for COCO)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--privacy-conf", type=float, default=0.25, help="blur people from this confidence up; lower misses fewer people but hides more of the deck")
ap.add_argument("--blur-hold", type=int, default=8, help="keep blurring an area for this many frames after the last detection")
ap.add_argument("--blur-pad", type=float, default=0.15, help="grow each blurred box by this share on every side")
ap.add_argument("--review-conf", type=float, default=0.5, help="tracks with mean confidence below this are flagged")
ap.add_argument("--min-track-frames", type=int, default=3)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--device", default="cpu")
ap.add_argument("--vessel-id", default="DEMO-VESSEL")
ap.add_argument("--out-dir", default="results/event")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

def hauling_fn():
    if a.sensors:
        rows = [(float(r["t_seconds"]), int(r["hauling"])) for r in csv.DictReader(open(a.sensors))]
        rows.sort()
        def f(t):
            state = 0
            for ts, h in rows:
                if ts <= t: state = h
                else: break
            return bool(state)
        return f
    if a.simulate_haul:
        s, e = a.simulate_haul
        return lambda t: s <= t <= e
    return lambda t: True
hauling = hauling_fn()

model = YOLO(a.weights, task="detect")
names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(f"{a.out_dir}/review_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

raw = {}
def before_tracking(predictor):
    """Runs on the raw detections, before the tracker replaces them with confirmed tracks.
    1. Keeps every detection for the blur, so a person is blurred from the first frame they are detected.
    2. Drops a catch box that mostly overlaps a more confident one, whatever its species. Otherwise one
       fish with two species guesses becomes two tracks and is counted twice."""
    res = predictor.results[0]
    b = res.boxes.cpu().numpy(); raw["boxes"] = b
    keep = []
    for i in np.argsort(-b.conf):
        person = names[int(b.cls[i])].lower() == a.privacy_class.lower()
        if person or all(iou(b.xyxy[i], b.xyxy[j]) < 0.7 for j in keep if names[int(b.cls[j])].lower() != a.privacy_class.lower()):
            keep.append(int(i))
    predictor.results[0] = res[sorted(keep)] if len(b) else res

def iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - inter + 1e-9)

model.add_callback("on_predict_postprocess_end", before_tracking)
recent = deque(maxlen=a.blur_hold + 1)              # padded person boxes from the last few frames

log = []                                            # one row per box per frame, for drawing the event without video
tracks = defaultdict(lambda: {"classes": Counter(), "confs": [], "first": None, "last": None})
n = processed = 0; infer_time = 0.0; blurred = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    t = n / fps; n += 1
    if not hauling(t):
        continue                                   # gear not hauled: skip vision entirely (saves power)
    processed += 1
    t0 = time.perf_counter()
    r = model.track(frame, persist=True, conf=min(a.conf, a.privacy_conf), imgsz=a.imgsz, device=a.device,
                    tracker="bytetrack.yaml", verbose=False)[0]
    infer_time += time.perf_counter() - t0
    people = []
    for b in raw["boxes"]:                          # people are blurred, never counted
        if names[int(b.cls[0])].lower() != a.privacy_class.lower() or b.conf[0] < a.privacy_conf: continue
        x1, y1, x2, y2 = b.xyxy[0]; px, py = a.blur_pad * (x2 - x1), a.blur_pad * (y2 - y1)
        people.append([int(v) for v in (max(x1 - px, 0), max(y1 - py, 0), min(x2 + px, W), min(y2 + py, H))]); blurred += 1
        log.append([n - 1, round(t, 2), "", "person", round(float(b.conf[0]), 3), *people[-1]])
    recent.append(people)
    mask = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in (b for boxes in recent for b in boxes): mask[y1:y2, x1:x2] = True
    if mask.any(): frame[mask] = cv2.GaussianBlur(frame, (61, 61), 0)[mask]
    if r.boxes is not None and len(r.boxes):
        for b in r.boxes:
            cls = names[int(b.cls)]; conf = float(b.conf)
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            if b.id is None or conf < a.conf or cls.lower() == a.privacy_class.lower(): continue
            tid = int(b.id)
            tr = tracks[tid]; tr["classes"][cls] += 1; tr["confs"].append(conf)
            tr["first"] = t if tr["first"] is None else tr["first"]; tr["last"] = t
            log.append([n - 1, round(t, 2), tid, cls, round(conf, 3), x1, y1, x2, y2])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(frame, f"#{tid} {cls} {conf:.2f}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    out.write(frame)
cap.release(); out.release()

catch, review = Counter(), []
for tid, tr in tracks.items():
    nfr = sum(tr["classes"].values())
    if nfr < a.min_track_frames: continue           # too brief to count as a catch item
    label, votes = tr["classes"].most_common(1)[0]
    mean_conf = sum(tr["confs"]) / len(tr["confs"])
    agreement = votes / nfr
    catch[label] += 1
    reasons = []
    if mean_conf < a.review_conf: reasons.append("low confidence")
    if agreement < 0.7: reasons.append("species uncertain across frames")
    if reasons:
        review.append({"track": tid, "label": label, "mean_conf": round(mean_conf, 3),
                       "label_agreement": round(agreement, 2), "t_start": round(tr["first"], 1),
                       "t_end": round(tr["last"], 1), "why": reasons})

with open(f"{a.out_dir}/boxes.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["frame", "t_seconds", "track", "label", "confidence", "x1", "y1", "x2", "y2"]); w.writerows(log)

video_bytes = os.path.getsize(a.video)
event = {"vessel_id": a.vessel_id, "source_video": os.path.basename(a.video),
         "haul_window_s": a.simulate_haul or ("from sensor file" if a.sensors else "whole video"),
         "catch_counts": dict(catch), "items_for_review": review,
         "people_blurred_detections": blurred,
         "model": os.path.basename(str(a.weights)), "device": a.device}
path = f"{a.out_dir}/event.json"
json.dump(event, open(path, "w"), indent=2)
event_bytes = os.path.getsize(path)
summary = {"frames_total": n, "frames_processed": processed,
           "compute_saved_pct": round(100 * (1 - processed / max(n, 1)), 1),
           "avg_fps_processed": round(processed / infer_time, 1) if infer_time else None,
           "video_size_mb": round(video_bytes / 1e6, 2), "event_record_kb": round(event_bytes / 1e3, 2),
           "payload_reduction_x": round(video_bytes / event_bytes)}
json.dump(summary, open(f"{a.out_dir}/summary.json", "w"), indent=2)
print(json.dumps(event, indent=2)); print(json.dumps(summary, indent=2))
