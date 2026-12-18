"""Public pictures with real Fishnet frames: one short clip and six still examples, with every person blurred.

People are found in four ways, because none of them is enough alone: Fishnet's labels, HaulSight, a general COCO
detector, and regions marked by hand after looking at every frame. Each area gets a wide margin. In the clip an area
stays blurred for 1 second (5 frames at the nominal 5 frames per second) before and after it was last needed.
No chosen frame carries a printed rights notice. Check every picture by eye before publishing it.

    python make_showcase.py          # writes results/showcase/
"""
import os
import cv2, matplotlib, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO, settings
from fetch_fishnet import fetch, load_index
from label_layout import overlap, place
settings.update({"sync": False})

OUT, RAW, FPS, HOLD, CREDIT = "results/showcase", "data/showcase", 5, 5, "Fishnet images, CC BY-SA 4.0; people blurred"
SEQ, FIRST, LAST = 5046, 26, 50                      # test split, camera not in the training split
# Regions marked by hand, as fractions of the picture (x1, y1, x2, y2). The clip ones also cover crew just outside the clip.
CORNER, TOP = (0.0, 0.50, 0.40, 1.0), (0.64, 0.0, 0.94, 0.27)
BY_HAND = {f: [CORNER] + ([TOP] if f <= 27 or f >= 49 else []) for f in range(FIRST, LAST + 1)}
STILLS = [  # chosen by hand: one right, one wrong species and one missed fish for each group of cameras
    ("fc3126d0-5952-11ec-a27d-8fb43b47783e", "Camera seen in training: right species", [(0.06, 0.78, 0.46, 1.0), (0.0, 0.18, 0.07, 0.40)]),
    ("94f2abaa-23f0-11e9-b513-672e80a7ab1c", "Camera never seen: right species", []),
    ("94f2d8c8-23f0-11e9-b540-07b15d7a7470", "Camera seen in training: wrong species", []),
    ("94fac9de-23f0-11e9-bd4a-e3813a778c65", "Camera never seen: wrong species", []),
    ("94e21894-23f0-11e9-ba5f-7f98bc43b666", "Camera seen in training: fish missed", []),
    ("dac78dee-db28-11ea-bf34-238d0d36afd4", "Camera never seen: fish missed", [])]
MORE = [  # chosen by hand from frames where the model found a fish and nobody is visible; all cameras never seen in training
    ("94d8a354-23f0-11e9-af14-3f8f3bc1dd19", "Camera never seen: camera 7", []),
    ("94dfa942-23f0-11e9-b78b-07833c87a523", "Camera never seen: camera 26", []),
    ("94e5e6ea-23f0-11e9-bf2a-a7eb8b25fa71", "Camera never seen: camera 27", []),
    ("dac5f89e-db28-11ea-bd43-fb9ccb21b01a", "Camera never seen: camera 63", [CORNER])]
COLOURS = {"Albacore": "#5ff0d8", "Yellowfin tuna": "#ffd23f", "Bigeye tuna": "#ff8fa3", "Mahi mahi": "#9ad1ff", "Opah": "#d7b8ff", "OTHER": "#ffffff"}
fish_model = YOLO("runs/detect/runs/fish/weights/best_int8_openvino_model", task="detect")
person_model = YOLO("yolo26n.pt")
labels = pd.read_csv("data/fishnet_labels/foid_labels_v100.csv")


def font(size): return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def load(i, folder=RAW):
    """The picture, the boxes of people that any source finds, and HaulSight's fish at 0.25 confidence."""
    im = cv2.imread(f"{folder}/{i}.jpg"); g = labels[labels.img_id == i]
    r = fish_model.predict(im, conf=0.1, device="cpu", verbose=False)[0]
    found = [(r.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]
    people = g[g.label_l1 == "Human"][["x_min", "y_min", "x_max", "y_max"]].values.tolist() + [b for n, b, _ in found if n == "Human"]
    people += person_model.predict(im, conf=0.1, imgsz=1280, classes=[0], device="cpu", verbose=False)[0].boxes.xyxy.tolist()
    fish = []                                        # one box per fish: the surer one wins when two overlap by 70% or more, as in the pipeline
    for n, b, c in sorted((f for f in found if f[0] != "Human" and f[2] >= 0.25), key=lambda f: -f[2]):
        area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
        if all(overlap(b, q) / (area(b) + area(q) - overlap(b, q)) < 0.7 for _, q, _ in fish): fish.append((n, b, c))
    return im, people, fish


def blur(im, people, by_hand):
    """Pixelate, then smooth. Detected people get a margin of 35% of their box on every side."""
    H, W = im.shape[:2]; small = cv2.resize(im, (max(W // 60, 1), max(H // 60, 1)), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), W / 90); out = im.copy()
    areas = [(x1 - 0.35 * (x2 - x1), y1 - 0.35 * (y2 - y1), x2 + 0.35 * (x2 - x1), y2 + 0.35 * (y2 - y1)) for x1, y1, x2, y2 in people]
    for x1, y1, x2, y2 in areas + [(a * W, b * H, c * W, d * H) for a, b, c, d in by_hand]:
        s = np.s_[max(int(y1), 0):min(int(y2) + 1, H), max(int(x1), 0):min(int(x2) + 1, W)]; out[s] = soft[s]
    return out


def picture(im, items, width, title=""):
    """Scale, draw boxes and labels that never overlap, and add the title and the credit line."""
    H, W = im.shape[:2]; k = width / W; h = round(H * k); bar, top = round(width * 0.042), round(width * 0.05) if title else 0
    page = Image.new("RGB", (width, top + h + bar), "#15202b"); view = Image.fromarray(cv2.cvtColor(cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    d, f = ImageDraw.Draw(view), font(round(width * 0.023)); rects = [[v * k for v in b] for _, b, _, _ in items]; taken, tags = [], []
    for (text, _, colour, dashed), (x1, y1, x2, y2) in zip(items, rects):
        x1, y1, x2, y2 = max(x1, 2), max(y1, 2), min(x2, width - 3), min(y2, h - 3); lw = max(2, round(width / 320))
        if dashed:
            for a in np.arange(x1, x2, 14): d.line([(a, y1), (min(a + 8, x2), y1)], fill=colour, width=lw); d.line([(a, y2), (min(a + 8, x2), y2)], fill=colour, width=lw)
            for a in np.arange(y1, y2, 14): d.line([(x1, a), (x1, min(a + 8, y2))], fill=colour, width=lw); d.line([(x2, a), (x2, min(a + 8, y2))], fill=colour, width=lw)
        else: d.rectangle([x1, y1, x2, y2], outline=colour, width=lw)
        e = d.textbbox((0, 0), text, font=f); at = place((e[2] - e[0] + 10, e[3] - e[1] + 8), (x1, y1, x2, y2), taken, rects, (width, h))
        assert at, "no room for a label"
        if at[0] > x2 + 8 or at[2] < x1 - 8 or at[1] > y2 + 8 or at[3] < y1 - 8:   # not next to its box: join them with a line
            end = (min(max((at[0] + at[2]) / 2, x1), x2), y2 if at[1] > y2 else y1); d.line([((at[0] + at[2]) / 2, at[1] if at[1] > y2 else at[3]), end], fill=colour, width=lw)
        tags.append((at, colour, text, e[1]))
    for at, colour, text, up in tags: d.rectangle(at, fill=colour); d.text((at[0] + 5, at[1] + 4 - up), text, font=f, fill="#10151a")
    page.paste(view, (0, top)); d = ImageDraw.Draw(page)
    if title: d.text((10, top / 2), title, font=font(round(width * 0.025)), fill="white", anchor="lm")
    d.text((10, top + h + bar / 2), CREDIT, font=font(round(width * 0.021)), fill="white", anchor="lm")
    return page


def grid(pages, columns, gap=12):
    """Rows of pictures. Shorter pictures in a row are padded with the colour of the caption bar."""
    rows = [pages[k:k + columns] for k in range(0, len(pages), columns)]; w = max(p.width for p in pages); tall = [max(p.height for p in r) for r in rows]
    out = Image.new("RGB", (columns * w + (columns - 1) * gap, sum(tall) + (len(rows) - 1) * gap), "white"); y = 0
    for r, h in zip(rows, tall):
        for n, p in enumerate(r): out.paste("#15202b", (n * (w + gap), y, n * (w + gap) + w, y + h)); out.paste(p, (n * (w + gap), y + h - p.height))
        y += h + gap
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(RAW, exist_ok=True); index = load_index()
    seq = labels[(labels.seq_id == SEQ) & labels.test].drop_duplicates("img_id").set_index("frame_id").img_id.sort_index()
    near = {f: i for f, i in seq.items() if FIRST - HOLD <= f <= LAST + HOLD}        # crew just outside the clip count too
    for i in list(near.values()) + [s[0] for s in STILLS + MORE]: fetch(index[i], RAW)
    got = {f: load(i) for f, i in near.items()}; pages = []
    for f in range(FIRST, LAST + 1):
        im, _, fish = got[f]
        people = [b for g in range(f - HOLD, f + HOLD + 1) if g in got for b in got[g][1]]
        pages.append(picture(blur(im, people, BY_HAND[f]), [(f"{n} {c:.2f}", b, COLOURS[n], False) for n, b, c in fish], 640))
    swatch = Image.new("RGB", (640, 20 * len(COLOURS)))                             # keeps every label colour in the palette
    for n, c in enumerate(COLOURS.values()): swatch.paste(c, (0, 20 * n, 640, 20 * n + 20))
    palette = grid(pages[::8] + [swatch], 1).quantize(255, dither=Image.Dither.NONE)           # one palette stops the colours flickering
    gif = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pages]
    gif[0].save(f"{OUT}/clip.gif", save_all=True, append_images=gif[1:], duration=1000 // FPS, loop=0, optimize=False)
    grid([pages[k] for k in (0, 12, 22)], 3).save(f"{OUT}/clip_frames.jpg", quality=88)
    said = {f: [(n, round(c, 2)) for n, _, c in got[f][2]] for f in range(FIRST, LAST + 1)}
    print(f"clip: {len(pages)} frames, {os.path.getsize(OUT + '/clip.gif') / 1e6:.1f} MB, albacore drawn in {sum(any(n == 'Albacore' for n, _ in v) for v in said.values())}, other fish boxes {[(f, v) for f, v in said.items() if any(n != 'Albacore' for n, _ in v) or len(v) != 1]}")
    stills = []
    for i, title, by_hand in STILLS + MORE:
        im, people, fish = load(i); g = labels[(labels.img_id == i) & ~labels.label_l1.isin(["Human", "No fish", "Water", "Unknown"])]
        truth = [(n if n in COLOURS else "OTHER", [a, b, c, e]) for n, a, b, c, e in g[["label_l1", "x_min", "y_min", "x_max", "y_max"]].itertuples(index=False)]; items = []
        for n, b, c in fish:
            area = lambda q: (q[2] - q[0]) * (q[3] - q[1]); hit = next((t for t in truth if overlap(b, t[1]) / (area(b) + area(t[1]) - overlap(b, t[1])) >= 0.5), None)
            if hit: truth.remove(hit)
            items.append((f"{n} {c:.2f}".replace(" tuna", "") + ("" if hit and hit[0] == n else f" (label: {hit[0]})".replace(" tuna", "") if hit else " (no label)"), b, "#4be36b" if hit and hit[0] == n else "#ffb347", False))
        items += [(f"missed: {'other species' if n == 'OTHER' else n}", b, "#ff7b72", True) for n, b in truth]; print(title, "|", [t[0] for t in items], "| people boxes", len(people))
        stills.append(picture(blur(im, people, by_hand), items, 900, title))
    grid(stills[:6], 2).save(f"{OUT}/examples.jpg", quality=86); grid(stills[6:], 2).save(f"{OUT}/examples_more.jpg", quality=88)
    grid(stills[:2], 2).save(f"{OUT}/examples_right.jpg", quality=88); grid(stills[2:4], 2).save(f"{OUT}/examples_wrong.jpg", quality=88)
