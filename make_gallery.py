"""Predictions checked against labels on test images. FOR LOCAL USE ONLY: the blur misses some crew.

The picture contains Fishnet frames (CC BY-SA 4.0), so it goes to data/, which git ignores.
Choice of images: cameras are shuffled with a fixed seed and one random test image is taken from each. The image
must have a labelled fish that no person box overlaps, because people are blurred and the blur would hide it.
That rule looks at the labels and person boxes only, never at whether the model was right about the fish.
"""
import csv, glob, json, os, random
from collections import defaultdict
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from ultralytics import YOLO, settings
settings.update({"sync": False})

SKIP_CAMERAS = {"0", "1",                              # printed rights notice
                "74", "77", "24", "83", "86", "95", "98"}  # crew that neither the labels nor the detectors found, seen by eye
MARGIN = 0.35                                        # share of a person box added on every side
PER_SIDE, CONF = 6, 0.25
GREEN, ORANGE, RED = "#2ecc40", "#ff9f1c", "#ff4136"
model = YOLO("runs/detect/runs/fish/weights/best_int8_openvino_model", task="detect")
person = YOLO("yolo26n.pt")                           # general COCO model: finds crew that the labels and HaulSight both miss
KNOWN = {"Human", "Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi"}
info, boxes = {}, defaultdict(list)
for r in csv.DictReader(open("data/fishnet_labels/foid_labels_v100.csv", encoding="utf-8")):
    info[r["img_id"]] = r
    if r["label_l1"] not in ("No fish", "Water", "Unknown"):
        boxes[r["img_id"]].append((r["label_l1"] if r["label_l1"] in KNOWN else "OTHER", [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]))
plan = json.load(open("data/adapt/plan.json"))
path = {i: f"data/adapt/images/{i}.jpg" for i in plan["test"]["eval"]}
seen = {os.path.splitext(os.path.basename(f))[0]: f for f in plan["seen"]}


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def iou(a, b):
    i = overlap(a, b)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def look(i, file):
    """Read, detect, and return None if a person box touches every labelled fish."""
    im = cv2.imread(file); H, W = im.shape[:2]
    res = model.predict(im, conf=0.05, device="cpu", verbose=False)[0]
    pred = [(res.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf)) for b in res.boxes]
    extra = person.predict(im, conf=0.05, imgsz=1280, classes=[0], device="cpu", verbose=False)[0]
    people = []
    for n, (x1, y1, x2, y2) in boxes[i] + [p[:2] for p in pred] + [("Human", b) for b in extra.boxes.xyxy.tolist()]:
        if n == "Human":
            px, py = MARGIN * (x2 - x1), MARGIN * (y2 - y1); people.append((max(x1 - px, 0), max(y1 - py, 0), min(x2 + px, W), min(y2 + py, H)))
    if not any(n != "Human" and not any(overlap(b, p) for p in people) for n, b in boxes[i]): return None
    soft = cv2.GaussianBlur(im, (0, 0), W / 70)
    for x1, y1, x2, y2 in people: im[int(y1):int(y2), int(x1):int(x2)] = soft[int(y1):int(y2), int(x1):int(x2)]
    return im, [(n, b) for n, b in boxes[i] if n != "Human"], [p for p in pred if p[0] != "Human" and p[2] >= CONF]


def match(truth, pred):
    """Pair predictions with labels, most confident first, at 50% overlap. Returns (prediction, label or None) pairs and unmatched labels."""
    left, pairs = list(truth), []
    for p in sorted(pred, key=lambda p: -p[2]):
        m = max(left, key=lambda t: iou(t[1], p[1]), default=None)
        if m and iou(m[1], p[1]) >= 0.5: left.remove(m)
        else: m = None
        pairs.append((p, m))
    return pairs, left


def pick(files, title, successes):
    by = defaultdict(list)
    for i in sorted(files): by[info[i]["cam_id"]].append(i)
    rng = random.Random(0); cams = sorted(set(by) - SKIP_CAMERAS); rng.shuffle(cams); out = []
    for c in cams:
        rng.shuffle(by[c]); best = None
        for i in by[c][:40]:
            got = look(i, files[i])
            if not got: continue
            good = max((p[2] for p, m in match(*got[1:])[0] if m and m[0] == p[0]), default=0)
            if not successes: best = (1, got); break
            if good and (not best or good > best[0]): best = (good, got)
        if best: out.append((f"{title}, camera {c}", *best[1]))
        if len(out) == PER_SIDE: break
    return out


def picture(successes, head, file):
    panels = [p for pair in zip(pick(seen, "Seen in training", successes), pick(path, "Never seen", successes)) for p in pair]
    fig, ax = plt.subplots(PER_SIDE, 2, figsize=(13, 3.75 * PER_SIDE)); count = defaultdict(int)
    for x in ax.flat[len(panels):]: x.axis("off")
    for x, (title, im, truth, pred) in zip(ax.flat, panels):
        x.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), aspect="auto"); x.set_title(title, fontsize=11); x.axis("off"); k = im.shape[1]

        def box(b, colour, text, style="-"):
            x.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=colour, lw=2.2, ls=style))
            x.text(min(b[0], k * 0.72), max(b[1] - 0.012 * k, 0.025 * k), text, color="black", fontsize=8.5, bbox=dict(fc=colour, ec="none", pad=1.5))

        pairs, left = match(truth, pred)
        for n, b in left: count["missed"] += 1; box(b, RED, f"missed: {n}", "--")
        for (n, b, c), m in pairs:
            kind = "no matching label" if not m else "right" if m[0] == n else "wrong species"; count[kind] += 1
            box(b, GREEN if kind == "right" else ORANGE, f"{n} {c:.2f}" + {"right": "", "no matching label": " (no label)"}.get(kind, f" (label: {m and m[0]})"))
    fig.suptitle(head + "\nGreen: right. Orange: wrong species or no matching label. Red dashed: missed.", fontsize=12, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(file, dpi=80); plt.close(fig)
    print(file, [p[0] for p in panels], dict(count))


if __name__ == "__main__":
    picture(False, "One random test image per camera", "data/gallery.jpg")
    picture(True, "Chosen successes: the most confident correct fish per camera", "data/gallery_successes.jpg")
