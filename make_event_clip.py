"""Preview the reported event with real Fishnet camera frames and its logged predictions.

This does not rerun the model or change the event results. It draws the saved boxes from boxes.csv
on the corresponding source frames. People are covered using Fishnet labels, the event's person
log, a COCO person detector and hand-marked regions, with each area held for one second either side.
The source is a sequence of real camera stills joined at a nominal 5 fps, not a native video file.
Check every output frame by eye before publishing.

    python make_event_clip.py
"""
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

from make_showcase import COLOURS, CREDIT, blur, grid, labels, person_model, picture

EVENT, VIDEO = Path("results/event"), Path("data/clip_seq4691.mp4")
OUT = EVENT / "event_clip.gif"
CONTACT = Path("data/work/event_clip_contact.jpg")
FIRST, LAST, STEP, HOLD, FPS = 12, 60, 2, 5, 5
WIDTH = 640
# The lower-left head/hand was missed by both detectors in the earlier review. Cover it throughout.
CORNER = (0.0, 0.45, 0.42, 1.0)
# A crew member crosses the left side in these frames; cover the whole walking area generously.
BY_HAND = {f: [CORNER] + ([(0.0, 0.22, 0.48, 1.0)] if 15 <= f <= 30 else [])
           for f in range(FIRST, LAST + 1)}


def main():
    boxes = pd.read_csv(EVENT / "boxes.csv")
    fish = boxes[boxes.label != "person"].copy()
    fish["track"] = fish.track.astype(int)
    counted = [t for t, n in fish.track.value_counts().sort_index().items() if n >= 3]
    number = {t: k + 1 for k, t in enumerate(counted)}

    sequence = labels[labels.seq_id == 4691]
    frame_order = sorted(sequence.frame_id.unique())
    position = {frame: n for n, frame in enumerate(frame_order)}
    people = {f: [] for f in range(FIRST - HOLD, LAST + HOLD + 1)}
    for row in sequence[sequence.label_l1 == "Human"].itertuples():
        f = position[row.frame_id]
        if f in people:
            people[f].append([row.x_min, row.y_min, row.x_max, row.y_max])
    for row in boxes[boxes.label == "person"].itertuples():
        people[int(row.frame)].append([row.x1, row.y1, row.x2, row.y2])

    cap = cv2.VideoCapture(str(VIDEO))
    raw = {}
    for f in range(LAST + HOLD + 1):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(f"source video ended at frame {f}")
        if f in people:
            raw[f] = im
            people[f] += person_model.predict(im, conf=0.1, imgsz=1280, classes=[0],
                                              device="cpu", verbose=False)[0].boxes.xyxy.tolist()
    cap.release()

    pages = []
    shown = list(range(FIRST, LAST + 1, STEP))
    for f in shown:
        nearby = [b for g in range(f - HOLD, f + HOLD + 1) if g in people for b in people[g]]
        items = []
        rows = fish[(fish.frame == f) & fish.track.isin(counted)]
        for row in rows.itertuples():
            items.append((f"Fish {number[int(row.track)]}: {row.label} {row.confidence:.2f}",
                          [row.x1, row.y1, row.x2, row.y2], COLOURS.get(row.label, "#ffffff"), False))
        title = f"Real event footage | {f / FPS:.1f} s | source frame {f}"
        pages.append(picture(blur(raw[f], nearby, BY_HAND[f]), items, WIDTH, title))

    swatch = Image.new("RGB", (WIDTH, 20 * len(COLOURS)))
    for n, colour in enumerate(COLOURS.values()):
        swatch.paste(colour, (0, 20 * n, WIDTH, 20 * n + 20))
    palette = grid(pages[::8] + [swatch], 1).quantize(255, dither=Image.Dither.NONE)
    frames = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pages]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], optimize=False,
                   duration=round(1000 * STEP / FPS), loop=0)
    CONTACT.parent.mkdir(parents=True, exist_ok=True)
    grid(pages, 3).save(CONTACT, quality=90)
    print(f"{OUT}: {len(frames)} real frames, {OUT.stat().st_size / 1e6:.2f} MB, "
          f"{STEP / FPS:.1f} s/frame; credit: {CREDIT}")
    print(f"Private contact sheet: {CONTACT.resolve()}")


if __name__ == "__main__":
    main()
