"""How the blur confidence trades crew privacy against hidden fish, on single test images (no hold over time).

A person counts as covered when at least 80% of their labelled box is blurred, and a fish counts as
hidden when at least 50% of its box is. Boxes are grown by 15% per side, as in event_pipeline.py.

Example:
    python blur_tradeoff.py --weights <best_int8_openvino_model>
Output: results/blur_tradeoff.md
"""
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd


def label_path_for(image_path: str) -> str:
    """Safely map .../images/.../foo.jpg -> .../labels/.../foo.txt even if a parent contains 'images'."""
    p = Path(image_path)
    parts = list(p.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return str(Path(*parts).with_suffix(".txt"))
    return str(p.with_suffix(".txt"))


def box_coverage(mask: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> float:
    """Return fraction of mask pixels that are True inside [y1:y2, x1:x2]; 0.0 if slice is empty."""
    h, w = mask.shape
    cy1, cy2 = max(0, min(h, y1)), max(0, min(h, y2))
    cx1, cx2 = max(0, min(w, x1)), max(0, min(w, x2))
    if cy2 <= cy1 or cx2 <= cx1:
        return 0.0
    return float(mask[cy1:cy2, cx1:cx2].mean())


def main() -> None:
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", default="data/fishnet/images/test")
    ap.add_argument("--pad", type=float, default=0.15)
    a = ap.parse_args()
    LEVELS, Q = (0.05, 0.1, 0.25, 0.4), 4                # Q: masks are kept at quarter resolution
    model = YOLO(a.weights, task="detect")
    people, fish, area = ({t: [] for t in LEVELS} for _ in range(3))
    for p in sorted(glob.glob(f"{a.images}/*.jpg")):
        r = model.predict(p, conf=min(LEVELS), device="cpu", verbose=False)[0]; H, W = r.orig_shape
        label = label_path_for(p)
        with open(label, encoding="utf-8") as lf:
            truth = [[float(v) for v in l.split()] for l in lf if l.strip()]
        for t in LEVELS:
            M = np.zeros((H // Q + 1, W // Q + 1), bool)
            for b in r.boxes:
                if r.names[int(b.cls)] != "Human" or float(b.conf) < t: continue
                x1, y1, x2, y2 = b.xyxy[0].tolist(); px, py = a.pad * (x2 - x1), a.pad * (y2 - y1)
                M[max(0, int(max(y1 - py, 0) / Q)):int((y2 + py) / Q) + 1, max(0, int(max(x1 - px, 0) / Q)):int((x2 + px) / Q) + 1] = True
            area[t].append(M.mean())
            for c, x, y, w, h in truth:
                part = box_coverage(M, int((y - h/2) * H / Q), int((y + h/2) * H / Q) + 1,
                                    int((x - w/2) * W / Q), int((x + w/2) * W / Q) + 1)
                if r.names[int(c)] == "Human": people[t].append(part >= 0.8)
                else: fish[t].append(part >= 0.5)
    pct = lambda v: f"{100 * np.mean(v):.1f}%"
    df = pd.DataFrame([{"Blur confidence": t, "People covered": pct(people[t]), "Fish hidden by the blur": pct(fish[t]),
                        "Image area blurred": pct(area[t])} for t in LEVELS])
    os.makedirs("results", exist_ok=True)
    with open("results/blur_tradeoff.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
