"""Edge pipeline for one fishing event: from on-board video to a compact, reviewable catch record.

What it does, per frame, only while the sensors say gear is being hauled:
  1. Detect catch and people with a compact (e.g. INT8) detector.
  2. Filter low-confidence catch detections out BEFORE tracking (so privacy_conf < conf never feeds
     junk fish boxes into ByteTrack) and apply cross-class deduplication.
  3. Blur detected people inside each ROI with pixelation + smoothing (fast on edge CPUs, stronger
     than plain Gaussian blur) before anything is stored or sent.
  4. Flag uncertain tracks (low confidence or species flipping) for human review.
  5. Fuse optional vessel telemetry CSV (lat, lon, speed_knots, heading_deg, in_mpa, hauling).
  6. Write a small JSON event record + compact binary Iridium SBD packet (<= 340 bytes) and
     optionally queue the event in an offline store-and-forward outbox.

Sensor input (optional): CSV with columns t_seconds,hauling (optional: lat,lon,speed_knots,heading_deg,in_mpa).
Use --simulate-haul START END to mark a haul window when you have no sensor file.

Example:
    python event_pipeline.py --weights runs/detect/runs/fish/weights/best_int8_openvino_model \
        --video data/clip_seq4691.mp4 --simulate-haul 2 12 --privacy-class Human
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict, deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from telemetry_packet import (
    SBD_MAX_BYTES,
    encode_sbd_packet,
    enqueue_event,
    load_telemetry_csv,
    split_sbd_frames,
    summarise_telemetry,
    telemetry_at,
)


def iou(p: Sequence[float], q: Sequence[float]) -> float:
    w = min(p[2], q[2]) - max(p[0], q[0])
    h = min(p[3], q[3]) - max(p[1], q[1])
    inter = max(w, 0.0) * max(h, 0.0)
    return inter / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter + 1e-9)


def select_indices_for_tracking(
    boxes_xyxy: np.ndarray,
    boxes_conf: np.ndarray,
    boxes_cls: np.ndarray,
    names: Dict[int, str],
    privacy_class: str,
    catch_conf: float,
    iou_thresh: float = 0.7,
) -> List[int]:
    """Return sorted detection indices to pass into ByteTrack.

    - Privacy-class boxes are NOT passed to the fish tracker (blurred separately from raw boxes).
    - Catch boxes below `catch_conf` are excluded before tracking so lowering `privacy_conf`
      cannot pollute ByteTrack with low-confidence fish detections.
    - Cross-class deduplication keeps only the highest-confidence catch box when two overlap >= iou_thresh.
    """
    keep: List[int] = []
    priv_low = privacy_class.lower()
    for i in np.argsort(-boxes_conf):
        cls_name = names[int(boxes_cls[i])].lower()
        if cls_name == priv_low:
            continue
        if float(boxes_conf[i]) < catch_conf:
            continue
        if all(iou(boxes_xyxy[i], boxes_xyxy[j]) < iou_thresh for j in keep):
            keep.append(int(i))
    return sorted(keep)


def blur_rois(frame: np.ndarray, boxes: Sequence[Sequence[int]], pixel_size: int = 16) -> np.ndarray:
    """Pixelate and softly blur only the specified ROI rectangles (avoids costly full-frame blur)."""
    if not boxes:
        return frame
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        roi = frame[cy1:cy2, cx1:cx2]
        rh, rw = roi.shape[:2]
        sw, sh = max(1, rw // pixel_size), max(1, rh // pixel_size)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        k = max(3, (min(rw, rh) // 8) | 1)
        frame[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(pix, (k, k), 0)
    return frame


def summarise_tracks(
    tracks: Dict[int, dict],
    min_track_frames: int = 3,
    review_conf: float = 0.5,
    agreement_thresh: float = 0.7,
) -> Tuple[Dict[str, int], List[dict]]:
    """Aggregate frame-level tracks into catch counts and human-review flags."""
    catch: Counter = Counter()
    review: List[dict] = []
    for tid, tr in tracks.items():
        nfr = sum(tr["classes"].values())
        if nfr < min_track_frames:
            continue
        label, votes = tr["classes"].most_common(1)[0]
        mean_conf = sum(tr["confs"]) / len(tr["confs"])
        agreement = votes / nfr
        catch[label] += 1
        reasons = []
        if mean_conf < review_conf:
            reasons.append("low confidence")
        if agreement < agreement_thresh:
            reasons.append("species uncertain across frames")
        if reasons:
            review.append({
                "track": tid,
                "label": label,
                "mean_conf": round(mean_conf, 3),
                "label_agreement": round(agreement, 2),
                "t_start": round(tr["first"], 1),
                "t_end": round(tr["last"], 1),
                "why": reasons,
            })
    return dict(catch), review


def build_hauling_fn(sensors_path: Optional[str], simulate_haul: Optional[Sequence[float]]):
    """Return (hauling_fn, telemetry_points)."""
    if sensors_path:
        points = load_telemetry_csv(sensors_path)
        def fn(t: float) -> bool:
            p = telemetry_at(points, t)
            return bool(p.hauling) if p is not None else False
        return fn, points
    if simulate_haul:
        s, e = simulate_haul
        return (lambda t: s <= t <= e), []
    return (lambda t: True), []


def main() -> None:
    from ultralytics import YOLO, settings
    settings.update({"sync": False})

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--sensors", help="CSV with t_seconds,hauling (optional lat,lon,speed_knots,heading_deg,in_mpa)")
    ap.add_argument("--simulate-haul", nargs=2, type=float, metavar=("START", "END"))
    ap.add_argument("--privacy-class", default="Human", help="class name to blur (Human for Fishnet, person for COCO)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--privacy-conf", type=float, default=0.25, help="blur people from this confidence up")
    ap.add_argument("--blur-hold", type=int, default=8, help="keep blurring an area for this many frames after last detection")
    ap.add_argument("--blur-pad", type=float, default=0.15, help="grow each blurred box by this share on every side")
    ap.add_argument("--review-conf", type=float, default=0.5, help="tracks with mean confidence below this are flagged")
    ap.add_argument("--min-track-frames", type=int, default=3)
    ap.add_argument("--flagged-only", action="store_true", help="only write frames containing flagged/low-confidence tracks to review_clip.mp4")
    ap.add_argument("--queue-dir", help="optional directory for offline store-and-forward outbox.jsonl")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vessel-id", default="DEMO-VESSEL")
    ap.add_argument("--out-dir", default="results/event")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    hauling, telemetry_points = build_hauling_fn(a.sensors, a.simulate_haul)
    model = YOLO(a.weights, task="detect")
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.join(a.out_dir, "review_clip.mp4")
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    raw: Dict[str, object] = {}

    def before_tracking(predictor):
        res = predictor.results[0]
        b = res.boxes.cpu().numpy()
        raw["boxes"] = b
        if len(b):
            keep = select_indices_for_tracking(
                b.xyxy, b.conf, b.cls, names, a.privacy_class, catch_conf=a.conf, iou_thresh=0.7
            )
            predictor.results[0] = res[keep]

    model.add_callback("on_predict_postprocess_end", before_tracking)
    recent: deque = deque(maxlen=a.blur_hold + 1)
    log: List[list] = []
    tracks: Dict[int, dict] = defaultdict(lambda: {"classes": Counter(), "confs": [], "first": None, "last": None})
    n = processed = written = blurred = 0
    infer_time = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        if not hauling(t):
            continue
        processed += 1
        t0 = time.perf_counter()
        r = model.track(frame, persist=True, conf=min(a.conf, a.privacy_conf), imgsz=a.imgsz, device=a.device,
                        tracker="bytetrack.yaml", verbose=False)[0]
        infer_time += time.perf_counter() - t0

        people_padded: List[List[int]] = []
        raw_boxes = raw.get("boxes")
        if raw_boxes is not None:
            for b in raw_boxes:
                if names[int(b.cls[0])].lower() != a.privacy_class.lower() or float(b.conf[0]) < a.privacy_conf:
                    continue
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                px, py = a.blur_pad * (x2 - x1), a.blur_pad * (y2 - y1)
                people_padded.append([
                    int(max(x1 - px, 0)), int(max(y1 - py, 0)),
                    int(min(x2 + px, W)), int(min(y2 + py, H)),
                ])
                blurred += 1
                # Log raw unpadded detection coordinates and actual privacy class name.
                log.append([n - 1, round(t, 2), "", a.privacy_class, round(float(b.conf[0]), 3),
                            int(x1), int(y1), int(x2), int(y2)])
        recent.append(people_padded)
        blur_rois(frame, [box for boxes in recent for box in boxes])

        has_uncertain = False
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes:
                cls = names[int(b.cls)]
                conf = float(b.conf)
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
                if b.id is None or conf < a.conf or cls.lower() == a.privacy_class.lower():
                    continue
                tid = int(b.id)
                tr = tracks[tid]
                tr["classes"][cls] += 1
                tr["confs"].append(conf)
                tr["first"] = t if tr["first"] is None else tr["first"]
                tr["last"] = t
                if conf < a.review_conf or len(tr["classes"]) > 1:
                    has_uncertain = True
                log.append([n - 1, round(t, 2), tid, cls, round(conf, 3), x1, y1, x2, y2])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(frame, f"#{tid} {cls} {conf:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        if not a.flagged_only or has_uncertain:
            out.write(frame)
            written += 1

    cap.release()
    out.release()

    catch, review = summarise_tracks(tracks, min_track_frames=a.min_track_frames, review_conf=a.review_conf)
    with open(os.path.join(a.out_dir, "boxes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_seconds", "track", "label", "confidence", "x1", "y1", "x2", "y2"])
        w.writerows(log)

    video_bytes = os.path.getsize(a.video)
    event: Dict[str, object] = {
        "vessel_id": a.vessel_id,
        "source_video": os.path.basename(a.video),
        "haul_window_s": a.simulate_haul or ("from sensor file" if a.sensors else "whole video"),
        "catch_counts": catch,
        "items_for_review": review,
        "people_blurred_detections": blurred,
        "model": os.path.basename(str(a.weights)),
        "device": a.device,
    }
    tel_summary = summarise_telemetry(telemetry_points)
    if tel_summary is not None:
        event["telemetry"] = tel_summary

    event_path = os.path.join(a.out_dir, "event.json")
    with open(event_path, "w", encoding="utf-8") as f:
        json.dump(event, f, indent=2)
    event_bytes = os.path.getsize(event_path)

    # Compact binary Iridium SBD packet framing (<= 340 bytes per MO message)
    sbd_bytes = b""
    sbd_frames = 0
    try:
        sbd_bytes = encode_sbd_packet(event, unix_ts=int(time.time()))
        sbd_frames = len(split_sbd_frames(sbd_bytes, SBD_MAX_BYTES))
        with open(os.path.join(a.out_dir, "event.sbd"), "wb") as f:
            f.write(sbd_bytes)
        if a.queue_dir:
            priority = "high" if review else "normal"
            enqueue_event(a.queue_dir, event, sbd_bytes, priority=priority)
    except ValueError:
        # Custom class names outside default Fishnet taxonomy: skip binary packet gracefully
        pass

    summary = {
        "frames_total": n,
        "frames_processed": processed,
        "review_clip_frames": written,
        "compute_saved_pct": round(100 * (1 - processed / max(n, 1)), 1),
        "avg_fps_processed": round(processed / infer_time, 1) if infer_time else None,
        "video_size_mb": round(video_bytes / 1e6, 2),
        "event_record_kb": round(event_bytes / 1e3, 2),
        "payload_reduction_x": round(video_bytes / max(event_bytes, 1)),
        "sbd_packet_bytes": len(sbd_bytes) if sbd_bytes else None,
        "sbd_frames_340b": sbd_frames if sbd_bytes else None,
    }
    with open(os.path.join(a.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(event, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
