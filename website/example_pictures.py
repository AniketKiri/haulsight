"""The example pictures in the accuracy section: the ten frames already public in results/showcase/examples.jpg and examples_more.jpg.

Each one is remade from its original frame with load() and blur() of make_showcase.py, so people are found and blurred exactly as in
the public pictures. Then it is cropped to 16:10. No box or word is drawn into the file: the page does that from examples.json, which
holds what the model said, what the label says and where. Look at every picture before publishing it.

    cd <folder with data/ and runs/>;  python <this file>      # writes results/showcase/examples.json and website/src/media/photos/
"""
import json
import os
import sys
sys.path.insert(0, os.getcwd())
import cv2
import make_showcase as m
from label_layout import overlap
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "website/src/media/photos")
# start of the image id: file name, where it goes, crop (x, y, width, height) and the line under the picture
SHOW = {
    "fc3126d0": ("known-right", "known", (540, 100, 800, 500), "It said yellowfin. The label says the same."),
    "94f2d8c8": ("known-wrong", "known", (328, 0, 880, 550), "It said albacore. The label says mahi mahi."),
    "94e21894": ("known-missed", "known", (186, 0, 880, 550), "It marked nothing. The label says yellowfin."),
    "94f2abaa": ("new-right", "new", (120, 130, 960, 600), "It said yellowfin. The label says the same."),
    "94fac9de": ("new-wrong", "new", (328, 0, 880, 550), "It said yellowfin, and albacore for the tail on the right. The labels say mahi mahi."),
    "dac78dee": ("new-missed", "new", (244, 430, 960, 600), "It marked nothing. The label says another species."),
    "94d8a354": ("camera-7", "more", (0, 0, 1120, 700), "It said yellowfin for both fish and marked one of them twice. The labels say bigeye."),
    "94dfa942": ("camera-26", "more", (328, 0, 880, 550), "It named one albacore correctly and missed another at the edge."),
    "94e5e6ea": ("camera-27", "more", (0, 160, 800, 500), "It said albacore. The label says yellowfin."),
    "dac5f89e": ("camera-63", "more", (480, 60, 800, 500), "It said yellowfin. The label says albacore.")}


def outcomes(i, fish):
    """Each box as right, wrong, extra (no label matches it) or missed, by the same rule as the public pictures."""
    g = m.labels[(m.labels.img_id == i) & ~m.labels.label_l1.isin(["Human", "No fish", "Water", "Unknown"])]
    truth = [(n if n in m.COLOURS else "OTHER", b) for n, *b in g[["label_l1", "x_min", "y_min", "x_max", "y_max"]].itertuples(index=False)]; out = []
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    for n, b, c in fish:
        hit = next((t for t in truth if overlap(b, t[1]) / (area(b) + area(t[1]) - overlap(b, t[1])) >= 0.5), None)
        if hit: truth.remove(hit)
        out.append({"result": "extra" if not hit else "right" if hit[0] == n else "wrong", "said": n, "confidence": round(c, 2), "label": hit and hit[0], "box": [round(v) for v in b], "label_box": hit and [int(v) for v in hit[1]]})
    return out + [{"result": "missed", "said": None, "confidence": None, "label": n, "box": [int(v) for v in b], "label_box": [int(v) for v in b]} for n, b in truth]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); made = {}
    for i, _, by_hand in m.STILLS + m.MORE:
        name, group, (x, y, w, h), line = SHOW[i[:8]]; im, people, fish = m.load(i); H, W = im.shape[:2]; found = outcomes(i, fish)
        assert w * 10 == h * 16 and x + w <= W and y + h <= H
        for f in found:                                   # the crop cuts off no box and no label (a box may already touch the edge of the frame)
            for a, b, c, d in filter(None, (f["box"], f["label_box"])): assert x <= max(a, 0) and y <= max(b, 0) and min(c, W) <= x + w and min(d, H) <= y + h, name
        full = m.blur(im, people, by_hand); path = f"{OUT}/{name}.webp"
        if len(sys.argv) > 1: cv2.imwrite(f"{sys.argv[1]}/{name}.png", full)      # whole blurred frames, for comparing with the public sheets
        view = Image.fromarray(cv2.cvtColor(full[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
        for q in range(88, 40, -4):
            view.save(path, quality=q, method=6)
            if os.path.getsize(path) < 140_000: break
        cam = m.labels[m.labels.img_id == i].iloc[0]
        made[name] = {"image": i, "group": group, "camera": int(cam.cam_id), "camera_in_training": group == "known", "frame": [W, H], "crop": [x, y, w, h], "line": line, "found": found}
        assert bool(m.labels[(m.labels.cam_id == cam.cam_id) & m.labels.train].shape[0]) == (group == "known"), name
        print(name, q, os.path.getsize(path) // 1000, "kB", [(f["result"], f["said"], f["confidence"], f["label"]) for f in found])
    json.dump(made, open(f"{ROOT}/results/showcase/examples.json", "w", encoding="utf-8", newline="\n"), indent=1)
