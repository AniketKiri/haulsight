"""Does choosing uncertain frames to label beat choosing them at random, when adapting to new cameras?

Follows adapt_cameras.py: same base model, fine-tuning setting, seeds, sizes and test frames. Only the choice of
frames differs. In each run every method chooses from the same shuffled list, which holds one frame per sequence and
camera (a few sequences cover two cameras).

  random              the first n of the list, spread evenly over the cameras (from adapt_cameras.py)
  uncertain           the n frames with the lowest mean detection confidence, from any camera (the main comparison)
  uncertain, balanced the least confident frames of each camera, with as many per camera as the random draw

Mean confidence covers every box the base model predicts at 0.05 or above. A frame without any such box ranks last:
the model is sure that it is empty. Labels are never used to choose. These rules were fixed before any score was seen.

Leakage control: the test frames stay exactly as they were. A candidate that looks as similar to a test frame of its
camera as neighbouring frames of one sequence do is removed. The random draws already satisfy this.

    python active_learning.py select --csv data/fishnet_labels/foid_labels_v100.csv
    python active_learning.py run
    python active_learning.py report
"""
import argparse, csv, json, os, random
from collections import Counter, defaultdict
from adapt_cameras import BASE, ROOT, SEEDS, SETTINGS, SIZES, draw, score, tune_model

CHOSEN, METHODS, FLOOR = "all layers, lr 1e-4", ("uncertain", "uncertain, balanced"), 0.05   # setting chosen in adapt_cameras.py
PICKS, RUNS = f"{ROOT}/active_picks.json", f"{ROOT}/active.json"


def candidates(info, plan):
    """Rebuild the adaptation side of the test cameras as in adapt_cameras.prepare, and check it against the saved draws."""
    trained = {os.path.splitext(f)[0] for f in os.listdir("data/fishnet/images/train")}
    train_cams = {r["cam_id"] for r in info.values() if r["train"] == "True"} | {info[i]["cam_id"] for i in trained}
    ids = [i for i, r in info.items() if r["test"] == "True" and r["cam_id"] not in train_cams]
    rng, side, per_cam = random.Random(0), {}, defaultdict(set)
    for i in ids: per_cam[info[i]["cam_id"]].add(info[i]["seq_id"])
    for c in sorted(per_cam, key=int):
        seqs = sorted(per_cam[c]); rng.shuffle(seqs)
        for k, s in enumerate(seqs): side.setdefault(s, "pool" if k % 2 else "eval")
    pool = [i for i in ids if side[info[i]["seq_id"]] == "pool"]
    out = {s: draw(pool, info, s, len(pool)) for s in SEEDS}
    for s in SEEDS: assert out[s][:max(SIZES)] == plan["draws"][str(s)], "the candidate list does not match the random experiment"
    assert not {info[i]["seq_id"] for i in pool} & {info[i]["seq_id"] for i in plan["eval"]}, "a sequence is on both sides"
    return out


def select(path):
    import cv2, numpy as np, yaml
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO
    from fetch_fishnet import fetch, load_index
    from fishnet_to_yolo import NOT_OBJECTS, yolo_box
    info, boxes = {}, defaultdict(list)
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")): info[r["img_id"]] = r; boxes[r["img_id"]].append(r)
    plan = json.load(open(f"{ROOT}/plan.json"))["test"]; cand = candidates(info, plan)
    need = sorted(set(sum(cand.values(), []))); idx = load_index()
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda i: fetch(idx[i], f"{ROOT}/images"), need))
    cfg = yaml.safe_load(open("data/fishnet/data.yaml")); cid = {n: k for k, n in cfg["names"].items()}

    def thumb(i):
        return cv2.resize(cv2.cvtColor(cv2.imread(f"{ROOT}/images/{i}.jpg"), cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    test = defaultdict(list)
    for i in plan["eval"]: test[info[i]["cam_id"]].append(thumb(i))
    model, conf, near = YOLO(BASE), {}, set()
    for i in need:
        im = cv2.imread(f"{ROOT}/images/{i}.jpg"); H, W = im.shape[:2]
        if not os.path.exists(f"{ROOT}/labels/{i}.txt"):
            lines = [(r, yolo_box(r, W, H)) for r in boxes[i] if r["label_l1"] not in NOT_OBJECTS]
            open(f"{ROOT}/labels/{i}.txt", "w").write("".join(f"{cid.get(r['label_l1'], cid['OTHER'])} " + " ".join(f"{v:.6f}" for v in b) + "\n" for r, b in lines if b))
        t = thumb(i)
        if any(float(np.abs(t - e).mean()) <= plan["limit"] for e in test[info[i]["cam_id"]]): near.add(i)
        c = model.predict(im, imgsz=640, conf=FLOOR, device="0", verbose=False)[0].boxes.conf
        conf[i] = float(c.mean()) if len(c) else 1.0
    picks, rows = {"random": {}, **{m: {} for m in METHODS}}, []
    for s in SEEDS:
        ok = sorted((i for i in cand[s] if i not in near), key=lambda i: conf[i]); rand = plan["draws"][str(s)]
        assert not near & set(rand)
        print(f"run {s}: {len(cand[s])} candidates, {len(cand[s]) - len(ok)} too similar to a test frame, {sum(conf[i] == 1.0 for i in ok)} without any detection")
        picks["random"][s] = {n: rand[:n] for n in SIZES}; picks["uncertain"][s] = {n: ok[:n] for n in SIZES}
        quota = {n: Counter(info[i]["cam_id"] for i in rand[:n]) for n in SIZES}
        picks["uncertain, balanced"][s] = {n: [i for c, q in quota[n].items() for i in [j for j in ok if info[j]["cam_id"] == c][:q]] for n in SIZES}
    for m in picks:
        for n in SIZES:
            sets = [picks[m][s][n] for s in SEEDS]; flat = sum(sets, [])
            for v in sets: assert len(v) == n == len({(info[i]["seq_id"], info[i]["cam_id"]) for i in v}) and not set(v) & set(plan["eval"])
            fish = lambda i: [b for b in boxes[i] if b["label_l1"] not in NOT_OBJECTS and b["label_l1"] != "Human"]
            rows.append({"Frames": n, "Chosen by": m, "Mean confidence": round(float(np.mean([conf[i] for i in flat])), 3),
                         "Cameras": round(float(np.mean([len({info[i]["cam_id"] for i in v}) for v in sets])), 1),
                         "Share from the largest camera": f"{np.mean([Counter(info[i]['cam_id'] for i in v).most_common(1)[0][1] / n for v in sets]):.0%}",
                         "Labelled fish per frame": round(len(sum((fish(i) for i in flat), [])) / len(flat), 2),
                         "Frames without a labelled fish": f"{np.mean([not fish(i) for i in flat]):.0%}",
                         "Shared with the random draw": f"{np.mean([len(set(v) & set(r)) / n for v, r in zip(sets, (picks['random'][s][n] for s in SEEDS))]):.0%}"})
    json.dump({"picks": picks, "stats": sorted(rows, key=lambda r: r["Frames"])}, open(PICKS, "w"))
    import pandas as pd; print(pd.DataFrame(rows).to_string(index=False))


def run():
    plan = json.load(open(f"{ROOT}/plan.json")); picks = json.load(open(PICKS))["picks"]
    done = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
    ev = [f"{ROOT}/images/{i}.jpg" for i in plan["test"]["eval"]]
    jobs = [("random", 200, 0)] + [(m, n, s) for m in METHODS for s in SEEDS for n in SIZES]   # the first repeats a finished run as a check
    for m, n, s in jobs:
        key = f"{m} {n} seed{s}"
        if key in done: continue
        w = tune_model([f"{ROOT}/images/{i}.jpg" for i in picks[m][str(s)][str(n)]], SETTINGS[CHOSEN], s, "active_" + key.replace(" ", "_").replace(",", ""))
        done[key] = {"method": m, "frames": n, "seed": s, "new": score(w, "eval_test", ev), "seen": score(w, "eval_seen", plan["seen"])}
        json.dump(done, open(RUNS, "w"), indent=1)
        print(f"RESULT {key}: new cameras {done[key]['new']['mAP50']:.4f}, seen cameras {done[key]['seen']['mAP50']:.4f}", flush=True)


def report():
    """Compare each method with the random runs, run by run. Three runs show a range, not statistical significance."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, pandas as pd
    rand, act, picks = json.load(open(f"{ROOT}/test.json")), json.load(open(RUNS)), json.load(open(PICKS))
    base = rand["base"]; res = {}
    for r in rand.values():
        if r["frames"]: res["random", r["frames"], r["seed"]] = r
    check = act.pop("random 200 seed0"); first = res["random", 200, 0]
    for r in act.values(): res[r["method"], r["frames"], r["seed"]] = r
    get = lambda m, n, side="new", key="mAP50": [res[m, n, s][side][key] for s in SEEDS]
    mean, rows = lambda v: sum(v) / len(v), []
    for n in SIZES:
        for m in ("random",) + METHODS:
            v, d = get(m, n), [a - b for a, b in zip(get(m, n), get("random", n))]
            rows.append({"Labelled frames": n, "Chosen by": m, "New cameras mAP50": f"{mean(v):.3f}", "Range over 3 runs": f"{min(v):.3f} to {max(v):.3f}",
                         "Against random": "" if m == "random" else f"{mean(d):+.3f}", "Each run against random": "" if m == "random" else ", ".join(f"{x:+.3f}" for x in d),
                         "Fish classes only": f"{mean(get(m, n, key='fish mAP50')):.3f}", "Seen cameras mAP50": f"{mean(get(m, n, 'seen')):.3f}"})
    df = pd.DataFrame(rows); df.to_csv("results/active_learning.csv", index=False)
    names = list(base["new"]["ap50"]); ap = pd.DataFrame([{"Labelled frames": n, "Chosen by": m, **{c: f"{mean([res[m, n, s]['new']['ap50'][c] for s in SEEDS]):.3f}" for c in names}}
                                                         for n in SIZES for m in ("random",) + METHODS])
    md = lambda d: d.to_markdown(index=False, disable_numparse=True)
    text = (f"# Choosing frames by uncertainty\n\nNo fine-tuning: {base['new']['mAP50']:.3f} on new cameras, {base['seen']['mAP50']:.3f} on seen cameras. Same test frames, setting and seeds as the random runs.\n\n"
            f"{md(df)}\n\nAP50 per class on the new cameras (mean of 3 runs):\n\n{md(ap)}\n\nWhat each method chose (mean of 3 runs):\n\n{md(pd.DataFrame(picks['stats']).astype(str))}\n\n"
            f"Repeat of one random run (200 frames, run 0): {check['new']['mAP50']:.4f}, against {first['new']['mAP50']:.4f} the first time.\n")
    open("results/active_learning.md", "w", encoding="utf-8").write(text); print(text)
    fig, ax = plt.subplots(figsize=(7.4, 4.6)); x = (0,) + SIZES
    for m, colour, style in (("random", "#8a8f98", "o-"), ("uncertain", "#c8553d", "s-"), ("uncertain, balanced", "#0b6e99", "^--")):
        v = [[base["new"]["mAP50"]]] + [get(m, n) for n in SIZES]
        ax.fill_between(x, [min(q) for q in v], [max(q) for q in v], color=colour, alpha=0.15, lw=0)
        ax.plot(x, [mean(q) for q in v], style, color=colour, lw=2, label=m if m != "uncertain, balanced" else "uncertain, same frames per camera as random")
    ax.set(xlabel="labelled frames from the new cameras, in total", ylabel="mAP50 on new cameras", xticks=x, ylim=(0.25, 0.5))
    ax.set_title("Choosing which frames to label\n(line: mean of 3 runs, band: lowest to highest)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig("results/active_learning.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["select", "run", "report"]); ap.add_argument("--csv")
    a = ap.parse_args()
    from ultralytics import settings
    settings.update({"sync": False})  # no usage analytics
    if a.step == "select": select(a.csv)
    if a.step == "run": run()
    if a.step == "report": report()
