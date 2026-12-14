"""Pick a Fishnet v1.0.0 subset and convert its labels (CSV, one box per row) to YOLO format.

Fishnet (The Nature Conservancy, https://www.fishnet.ai, CC BY-SA 4.0) contains electronic
monitoring (EM) images taken on board commercial longline vessels, with fish species and Human boxes.

Splitting matters here. Fishnet images come in sequences of near-identical frames, so a random
split by image puts the same fish in train and val and inflates accuracy. This script uses the
official train/val/test columns (about half of val comes from cameras never seen in training) and also
drops training images whose sequence appears in val or test, because some sequences span splits.
Images are drawn one per sequence in turn, so a small subset still covers many fishing events.

Labels that are not objects ("No fish", "Water") produce no box; those images stay as negatives.

Run it twice with the same options:
    python fishnet_to_yolo.py --csv labels.csv --select-ids data/subset_ids.txt     # 1. choose images
    python fetch_fishnet.py --ids data/subset_ids.txt --out data/fishnet_images     # 2. download them
    python fishnet_to_yolo.py --csv labels.csv --images data/fishnet_images         # 3. convert
"""
import argparse, csv, os, random, shutil
from collections import Counter, defaultdict
from PIL import Image

NOT_OBJECTS = {"No fish", "Water"}


def pick(ids, info, n, seed):
    """Choose n images, taking one per sequence in turn so no long sequence dominates."""
    rng = random.Random(seed)
    seqs = defaultdict(list)
    for i in sorted(ids): seqs[info[i]["seq_id"]].append(i)
    groups = [seqs[s] for s in sorted(seqs)]
    for g in groups: rng.shuffle(g)
    rng.shuffle(groups)
    out, depth = [], 0
    while len(out) < n and any(len(g) > depth for g in groups):
        out += [g[depth] for g in groups if len(g) > depth]
        depth += 1
    return out[:n]


def yolo_box(r, W, H):
    """Corner pixels to clipped, normalised centre format. None if nothing is left inside the image."""
    x1, x2 = (min(max(float(r[k]), 0), W) for k in ("x_min", "x_max"))
    y1, y2 = (min(max(float(r[k]), 0), H) for k in ("y_min", "y_max"))
    if x2 - x1 < 1 or y2 - y1 < 1: return None
    return (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", help="folder with the downloaded images (step 3)")
    ap.add_argument("--select-ids", help="write the chosen image ids to this file and stop (step 1)")
    ap.add_argument("--out", default="data/fishnet")
    ap.add_argument("--top-k", type=int, default=6, help="keep the k most common classes; others become OTHER")
    ap.add_argument("--max-train", type=int, default=8000)
    ap.add_argument("--max-val", type=int, default=1500)
    ap.add_argument("--max-test", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.images and not a.select_ids: ap.error("give --select-ids or --images")

    rows = list(csv.DictReader(open(a.csv, newline="", encoding="utf-8")))
    missing = [c for c in ("img_id", "seq_id", "cam_id", "label_l1", "train", "val", "test") if c not in rows[0]]
    if missing: raise SystemExit(f"Columns {missing} not found. This script needs the Fishnet v1.0.0 labels CSV.")
    info, boxes = {}, defaultdict(list)
    for r in rows:
        info[r["img_id"]] = r; boxes[r["img_id"]].append(r)

    val = [i for i, r in info.items() if r["val"] == "True"]
    test = [i for i, r in info.items() if r["test"] == "True"]
    held_out = {r["seq_id"] for r in info.values() if r["train"] != "True"}
    train = [i for i, r in info.items() if r["train"] == "True" and r["seq_id"] not in held_out]
    subset = {"train": pick(train, info, a.max_train, a.seed), "val": pick(val, info, a.max_val, a.seed),
              "test": pick(test, info, a.max_test, a.seed)}
    cams = {info[i]["cam_id"] for i in subset["train"]}
    for s, ids in subset.items():
        print(f"{s}: {len(ids)} images, {len({info[i]['seq_id'] for i in ids})} sequences, "
              f"{len({info[i]['cam_id'] for i in ids})} cameras")
    for s in ("val", "test"):
        print(f"{s} images from cameras not in the training subset:", sum(info[i]["cam_id"] not in cams for i in subset[s]))

    # "Unknown" is a catch-all, so it belongs in OTHER rather than being a class of its own.
    counts = Counter(b["label_l1"] for i in train for b in boxes[i] if b["label_l1"] not in NOT_OBJECTS | {"Unknown"})
    classes = [c for c, _ in counts.most_common(a.top_k)]
    if "Human" not in classes: classes.append("Human")
    classes.append("OTHER")
    cid = {c: n for n, c in enumerate(classes)}
    for s, ids in subset.items():
        n = Counter(b["label_l1"] if b["label_l1"] in cid else "OTHER" for i in ids for b in boxes[i] if b["label_l1"] not in NOT_OBJECTS)
        print(f"{s} boxes:", {c: n[c] for c in classes})

    if a.select_ids:
        os.makedirs(os.path.dirname(a.select_ids) or ".", exist_ok=True)
        with open(a.select_ids, "w") as f: f.write("\n".join(i for ids in subset.values() for i in ids) + "\n")
        print("Wrote", a.select_ids); return

    absent = [i for ids in subset.values() for i in ids if not os.path.isfile(f"{a.images}/{i}.jpg")]
    if absent: raise SystemExit(f"{len(absent)} chosen images are not in {a.images}, e.g. {absent[0]}.jpg. Run fetch_fishnet.py first.")
    for s, ids in subset.items():
        for kind in ("images", "labels"):
            shutil.rmtree(f"{a.out}/{kind}/{s}", ignore_errors=True); os.makedirs(f"{a.out}/{kind}/{s}")
        for i in ids:
            src = f"{a.images}/{i}.jpg"
            with Image.open(src) as im: W, H = im.size
            shutil.copy(src, f"{a.out}/images/{s}/{i}.jpg")
            with open(f"{a.out}/labels/{s}/{i}.txt", "w") as f:
                for r in boxes[i]:
                    if r["label_l1"] in NOT_OBJECTS: continue
                    b = yolo_box(r, W, H)
                    if b: f.write(f"{cid.get(r['label_l1'], cid['OTHER'])} " + " ".join(f"{v:.6f}" for v in b) + "\n")
    with open(f"{a.out}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for c in classes: f.write(f"  {cid[c]}: {c}\n")
    print(f"Wrote {a.out} (data.yaml included)")


if __name__ == "__main__":
    main()
