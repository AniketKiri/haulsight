"""How many labelled frames does the detector need to recover accuracy on cameras it has never seen?

Cameras: "dev" cameras come from the official validation split and "test" cameras from the official test
split. None of them appear in the official training split, and the two groups do not overlap. Fine-tuning
settings are chosen on the dev cameras only. The reported curve uses the test cameras only.

Leakage control: every sequence goes wholly to the adaptation pool or to evaluation. An evaluation frame
that looks as similar to an adaptation frame as neighbouring frames of one sequence do is dropped.

Fishnet publishes camera ids but not vessel ids, so "new camera" is the closest available stand-in for
"new vessel". Some of these cameras may share a vessel with each other or with a training camera.

Steps:
    python adapt_cameras.py prepare --csv data/fishnet_labels/foid_labels_v100.csv   # choose, download, convert
    python adapt_cameras.py tune                                                     # dev cameras
    python adapt_cameras.py run                                                      # test cameras
    python adapt_cameras.py report
"""
import argparse, csv, gc, glob, json, os, random, shutil
from collections import defaultdict

ROOT, BASE = "data/adapt", "runs/detect/runs/fish/weights/best.pt"
SIZES, SEEDS, PER_SEQ = (50, 100, 200), (0, 1, 2), 4
EPOCHS, REPLAY = 30, 400
SETTINGS = {                                         # candidates compared on the dev cameras
    "all layers, lr 5e-4": dict(lr0=5e-4, freeze=None, replay=0),
    "all layers, lr 1e-4": dict(lr0=1e-4, freeze=None, replay=0),
    "frozen backbone, lr 5e-4": dict(lr0=5e-4, freeze=10, replay=0),
    "all layers, lr 5e-4, with replay": dict(lr0=5e-4, freeze=None, replay=REPLAY),
}


def draw(pool, info, seed, n):
    """n frames, one per sequence, cycling over the cameras so each is covered as evenly as its data allows.
    The order does not depend on n, so smaller sets are always contained in larger ones."""
    rng = random.Random(seed); cams = defaultdict(lambda: defaultdict(list))
    for i in sorted(pool): cams[info[i]["cam_id"]][info[i]["seq_id"]].append(i)
    queues = []
    for c in sorted(cams, key=int):
        seqs = sorted(cams[c]); rng.shuffle(seqs); queues.append([rng.choice(cams[c][s]) for s in seqs])
    rng.shuffle(queues); out, k = [], 0
    while len(out) < n and any(len(q) > k for q in queues):
        out += [q[k] for q in queues if len(q) > k]; k += 1
    return out[:n]


def prepare(a):
    import cv2, numpy as np, yaml
    from concurrent.futures import ThreadPoolExecutor
    from fetch_fishnet import fetch, load_index
    from fishnet_to_yolo import NOT_OBJECTS, yolo_box
    info, boxes = {}, defaultdict(list)
    for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8")):
        info[r["img_id"]] = r; boxes[r["img_id"]].append(r)
    cfg = yaml.safe_load(open("data/fishnet/data.yaml")); cid = {n: k for k, n in cfg["names"].items()}
    trained = {os.path.splitext(f)[0] for f in os.listdir("data/fishnet/images/train")}
    train_cams = {r["cam_id"] for r in info.values() if r["train"] == "True"} | {info[i]["cam_id"] for i in trained}
    train_seqs = {info[i]["seq_id"] for i in trained}
    idx, plan = load_index(), {}
    for group, split in (("dev", "val"), ("test", "test")):
        ids = [i for i, r in info.items() if r[split] == "True" and r["cam_id"] not in train_cams]
        assert not {info[i]["seq_id"] for i in ids} & train_seqs, "a sequence is also in the training images"
        rng, side, per_cam = random.Random(0), {}, defaultdict(set)
        for i in ids: per_cam[info[i]["cam_id"]].add(info[i]["seq_id"])
        for c in sorted(per_cam, key=int):               # alternate the shuffled sequences of each camera
            seqs = sorted(per_cam[c]); rng.shuffle(seqs)
            for k, s in enumerate(seqs): side.setdefault(s, "pool" if k % 2 else "eval")
        pool = [i for i in ids if side[info[i]["seq_id"]] == "pool"]
        seqs = defaultdict(list)
        for i in sorted(ids):
            if side[info[i]["seq_id"]] == "eval": seqs[info[i]["seq_id"]].append(i)
        ev = [i for s in sorted(seqs) for i in rng.sample(seqs[s], min(PER_SEQ, len(seqs[s])))]
        plan[group] = {"draws": {str(sd): draw(pool, info, sd, max(SIZES)) for sd in SEEDS}, "eval": ev}
    need = sorted({i for g in plan.values() for i in g["eval"] + sum(g["draws"].values(), [])})
    print(f"{len(need)} images, {sum(idx[i][2] for i in need) / 1e9:.2f} GB", flush=True)
    os.makedirs(f"{ROOT}/images", exist_ok=True); os.makedirs(f"{ROOT}/labels", exist_ok=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda i: fetch(idx[i], f"{ROOT}/images"), need))

    thumb = {}
    for i in need:
        im = cv2.imread(f"{ROOT}/images/{i}.jpg"); H, W = im.shape[:2]
        thumb[i] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        with open(f"{ROOT}/labels/{i}.txt", "w") as f:
            for r in boxes[i]:
                b = None if r["label_l1"] in NOT_OBJECTS else yolo_box(r, W, H)
                if b: f.write(f"{cid.get(r['label_l1'], cid['OTHER'])} " + " ".join(f"{v:.6f}" for v in b) + "\n")
    gap = lambda p, q: float(np.abs(thumb[p] - thumb[q]).mean())
    for group, g in plan.items():
        near, by = [], defaultdict(list)                 # how alike are frames of one sequence?
        for i in g["eval"]: by[info[i]["seq_id"]].append(i)
        for v in by.values():
            v.sort(key=lambda i: int(info[i]["frame_id"])); near += [gap(p, q) for p, q in zip(v, v[1:])]
        limit = float(np.median(near)); drawn = defaultdict(list)
        for i in set(sum(g["draws"].values(), [])): drawn[info[i]["cam_id"]].append(i)
        keep = [i for i in g["eval"] if all(gap(i, j) > limit for j in drawn[info[i]["cam_id"]])]
        g.update(dropped=len(g["eval"]) - len(keep), limit=limit, eval=keep)
        pools = {info[i]["seq_id"] for v in g["draws"].values() for i in v}
        assert not pools & {info[i]["seq_id"] for i in keep}, "a sequence is on both sides"
        for sd, v in g["draws"].items(): assert len(v) == len(set(v)) == max(SIZES)
        print(f"{group}: evaluation {len(keep)} frames, {len({info[i]['seq_id'] for i in keep})} sequences, "
              f"{len({info[i]['cam_id'] for i in keep})} cameras ({g['dropped']} near-duplicates dropped, limit {limit:.1f}); "
              + "; ".join(f"{n} frames cover {len({info[i]['cam_id'] for i in g['draws']['0'][:n]})} cameras" for n in SIZES))
    assert not {info[i]["cam_id"] for i in plan["dev"]["eval"]} & {info[i]["cam_id"] for i in plan["test"]["eval"]}
    plan["seen"] = [f for f in sorted(glob.glob("data/fishnet/images/test/*.jpg"))
                    if info[os.path.splitext(os.path.basename(f))[0]]["cam_id"] in {info[i]["cam_id"] for i in trained}]
    json.dump(plan, open(f"{ROOT}/plan.json", "w")); print("seen-camera test images:", len(plan["seen"]))


def listing(name, files):
    import yaml
    cfg = yaml.safe_load(open("data/fishnet/data.yaml"))
    lst = os.path.abspath(f"{ROOT}/{name}.txt"); open(lst, "w").write("\n".join(os.path.abspath(f) for f in files) + "\n")
    yml = f"{ROOT}/{name}.yaml"
    yaml.safe_dump({"path": os.path.abspath(ROOT), "train": lst, "val": lst, "names": cfg["names"]}, open(yml, "w"), sort_keys=False)
    return yml


def score(weights, name, files):
    from ultralytics import YOLO
    r = YOLO(weights).val(data=listing(name, files), imgsz=640, device="0", batch=8, workers=0, plots=False, verbose=False)
    ap = {r.names[c]: float(r.box.ap50[k]) for k, c in enumerate(r.box.ap_class_index)}
    fish = [v for n, v in ap.items() if n != "Human"]
    return {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map), "fish mAP50": sum(fish) / len(fish), "ap50": ap}


def tune_model(files, setting, seed, tag):
    """Fine-tune the base model for a fixed number of epochs. The last weights are used, so no test data picks the epoch."""
    import torch
    from ultralytics import YOLO
    old = sorted(glob.glob("data/fishnet/images/train/*.jpg")); files = files + random.Random(seed).sample(old, setting["replay"])
    m = YOLO(BASE)
    m.train(data=listing(f"train_{tag}", files), epochs=EPOCHS, imgsz=640, batch=16, nbs=16, optimizer="AdamW", lr0=setting["lr0"],
            freeze=setting["freeze"], warmup_epochs=1, warmup_bias_lr=0.0, cache="ram", workers=0, device="0", seed=seed, val=False,
            plots=False, verbose=False, project="runs/adapt", name=tag, exist_ok=True)
    last = f"{m.trainer.save_dir}/weights/last.pt"
    del m; gc.collect(); torch.cuda.empty_cache()
    return last


def stage(group, jobs, path):
    """Run jobs and save after each one, so an interrupted stage continues where it stopped."""
    plan = json.load(open(f"{ROOT}/plan.json")); done = json.load(open(path)) if os.path.exists(path) else {}
    ev = [f"{ROOT}/images/{i}.jpg" for i in plan[group]["eval"]]
    for key, name, n, seed in jobs:
        if key in done: continue
        files = [f"{ROOT}/images/{i}.jpg" for i in plan[group]["draws"][str(seed)][:n]]
        w = BASE if n == 0 else tune_model(files, SETTINGS[name], seed, key.replace(" ", "_").replace(",", ""))
        done[key] = {"setting": name, "frames": n, "seed": seed, "new": score(w, f"eval_{group}", ev), "seen": score(w, "eval_seen", plan["seen"])}
        json.dump(done, open(path, "w"), indent=1)
        print(f"RESULT {group} {key}: new cameras {done[key]['new']['mAP50']:.3f}, seen cameras {done[key]['seen']['mAP50']:.3f}", flush=True)
    return done


def report(best, dev):
    """Table and recovery curve from the saved runs. Three draws give a range, not a confidence interval."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plan, runs = json.load(open(f"{ROOT}/plan.json")), json.load(open(f"{ROOT}/test.json"))
    rows, mean = [], lambda v: sum(v) / len(v)
    for n in (0,) + SIZES:
        rs = [r for r in runs.values() if r["frames"] == n]; assert len(rs) == (len(SEEDS) if n else 1), f"{n} frames: runs missing"
        col = lambda side, key: [r[side][key] for r in rs]
        v = col("new", "mAP50")
        rows.append({"labelled frames": n, "draws": len(rs), "new cameras mAP50": mean(v), "lowest": min(v), "highest": max(v),
                     "new cameras mAP50-95": mean(col("new", "mAP50-95")), "new cameras fish mAP50": mean(col("new", "fish mAP50")),
                     "seen cameras mAP50": mean(col("seen", "mAP50")), "seen lowest": min(col("seen", "mAP50")), "seen highest": max(col("seen", "mAP50"))})
    with open("results/adaptation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    base = rows[0]; out = ["# New-camera adaptation", "",
        f"Evaluation: {len(plan['test']['eval'])} frames from official test cameras that are not in the training split. The same frames score every row.",
        f"Seen cameras: {len(plan['seen'])} test images from cameras in the training images. Fine-tuning setting, chosen on other cameras: {best}.", "",
        "| Labelled frames | New cameras mAP50 (mean) | Range over 3 draws | Change | New cameras, fish classes only | Seen cameras mAP50 |",
        "|---:|---:|:---:|---:|---:|---:|"]
    for r in rows:
        n = r["labelled frames"]
        out.append(f"| {n} | {r['new cameras mAP50']:.3f} | " + (f"{r['lowest']:.3f} to {r['highest']:.3f}" if n else "one model") +
                   f" | {format(r['new cameras mAP50'] - base['new cameras mAP50'], '+.3f') if n else 'none'} | {r['new cameras fish mAP50']:.3f} | {r['seen cameras mAP50']:.3f} |")
    names = list(next(iter(runs.values()))["new"]["ap50"])
    out += ["", "AP50 per class on the new cameras (mean of the draws):", "", "| Labelled frames | " + " | ".join(names) + " |", "|---:" * (len(names) + 1) + "|"]
    for n in (0,) + SIZES:
        out.append(f"| {n} | " + " | ".join(f"{mean([r['new']['ap50'][c] for r in runs.values() if r['frames'] == n]):.3f}" for c in names) + " |")
    out += ["", f"Settings compared on the {len(plan['dev']['eval'])} dev-camera frames with 100 labelled frames (mean of 2 draws; "
            f"no fine-tuning: {dev['base']['new']['mAP50']:.3f} new, {dev['base']['seen']['mAP50']:.3f} seen). "
            "Settings within 0.01 of the best on new cameras count as tied, and the one that keeps the most accuracy on seen cameras is chosen. "
            "This tie-break was added after these runs and before any test-camera run.", "",
            "| Setting | New cameras mAP50 | Seen cameras mAP50 |", "|---|---:|---:|"]
    for name in SETTINGS:
        rs = [r for r in dev.values() if r["setting"] == name]
        out.append(f"| {name}{' (chosen)' if name == best else ''} | {mean([r['new']['mAP50'] for r in rs]):.3f} | {mean([r['seen']['mAP50'] for r in rs]):.3f} |")
    open("results/adaptation.md", "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))

    fig, ax = plt.subplots(figsize=(7.4, 4.4)); x = [r["labelled frames"] for r in rows]
    for key, lo, hi, colour, name in (("seen cameras mAP50", "seen lowest", "seen highest", "#8a8f98", "cameras seen in training"),
                                      ("new cameras mAP50", "lowest", "highest", "#0b6e99", "new cameras")):
        y = [r[key] for r in rows]
        ax.fill_between(x, [r[lo] for r in rows], [r[hi] for r in rows], color=colour, alpha=0.18, lw=0)
        ax.plot(x, y, "o-", color=colour, lw=2, label=name)
        for a, b in zip(x, y): ax.annotate(f"{b:.3f}", (a, b), (0, -17 if key.startswith("new") else 9), textcoords="offset points", ha="center", fontsize=9, color=colour)
    ax.set(xlabel="labelled frames from the new cameras, in total", ylabel="mAP50", xticks=x, ylim=(0, 0.65), xlim=(-12, 212))
    ax.set_title("Recovery on new cameras after fine-tuning\n(line: mean of 3 draws, band: lowest to highest)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig("results/adaptation.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "tune", "run", "report"]); ap.add_argument("--csv")
    a = ap.parse_args()
    if a.step == "prepare":
        prepare(a); raise SystemExit
    from ultralytics import settings
    settings.update({"sync": False})  # no usage analytics
    if a.step == "tune":
        jobs = [("base", None, 0, 0)] + [(f"dev {k} seed{s}", name, 100, s) for k, name in enumerate(SETTINGS) for s in (0, 1)]
        stage("dev", jobs, f"{ROOT}/dev.json")
    if a.step in ("run", "report"):
        # Best on new dev cameras. Settings within 0.01 of the best count as tied, and the one that forgets the seen
        # cameras least wins. The tie-break was added after the dev runs and before any test-camera run.
        dev = json.load(open(f"{ROOT}/dev.json"))
        dev_mean = lambda n, side: sum(r[side]["mAP50"] for r in dev.values() if r["setting"] == n) / sum(r["setting"] == n for r in dev.values())
        top = max(dev_mean(n, "new") for n in SETTINGS)
        best = max((n for n in SETTINGS if dev_mean(n, "new") >= top - 0.01), key=lambda n: dev_mean(n, "seen")); print("Setting chosen on the dev cameras:", best)
    if a.step == "run":
        stage("test", [("base", None, 0, 0)] + [(f"test {n} seed{s}", best, n, s) for s in SEEDS for n in SIZES], f"{ROOT}/test.json")
    if a.step == "report":
        report(best, dev)
