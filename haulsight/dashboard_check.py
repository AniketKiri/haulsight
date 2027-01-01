"""Check every number on docs/results.html against its results file.

    python -m haulsight.dashboard_check

1. Each sourced number (<span class="n" data-f data-k data-fmt>) is looked up again in its file and re-formatted here,
   independently of haulsight/dashboard.py; derived numbers are recomputed from their inputs.
2. The boxes on the clip must equal the pipeline's rows in results/event_showcase/boxes.csv, here and in the opening, every mark in the timeline must be a row of
   results/event/boxes.csv, the record must be event.json, and nothing may be drawn for a person.
3. Images on the page must be plots drawn by the builder; the clip and its first picture must be the approved copies in website/src/media.
4. Any other digit in the visible text is listed: allowed only with a written reason below, else reported as UNSOURCED.
5. Banned words are searched for in the whole file, scripts included.
Exits non-zero on any failure.
"""
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "docs", "results.html")
BANNED = [r"real[- ]?time", r"\blive\b", r"edge[- ]deployed", r"raspberry", r"succorfish", r"aquawatch", r"jetson", r"\barm\b", r"next test", r"not measured yet"]
# digits in the visible text that are not results: each needs a reason
ALLOWED = {
    "1 CPU / 1 GB": "the emulated limit, fixed wording (final_timing.json settings: --cpus=1 --memory=1g)",
    "1 CPU and 1 GB": "the same emulated limit (final_timing.json settings: --cpus=1 --memory=1g)",
    "1 in 5": "approved privacy wording; 17.8% and 19.9% next to it are sourced",
    "CC BY-SA 4.0": "licence name", "AGPL-3.0": "licence name",
    "mAP50": "metric name", "FP32": "model name", "INT8": "model name",
    "95%": "interval level used for every camera interval",
    "200 frames": "adaptation setting; adaptation_check.json keys are named *_ft200_*",
    "3 seeds": "adaptation setting; the range keys hold the 3 seed results",
    "10%": "review share named in the header and Demo text; key '10%' in calibration_routing_int8.json",
    "1 MB = 1,000 KB": "unit definition (event_pipeline.py divides bytes by 1e6 and 1e3)",
    "30 days": "calculator period, stated as such",
    "COCO": "name", "haulsight.dashboard": "command",
    "per 100 labelled fish": "rate unit (keys *_per_100_labelled_fish in error_buckets.json)",
    "Per 100 labelled fish": "rate unit (keys *_per_100_labelled_fish in error_buckets.json)",
    "/ 100 fish": "rate unit in the card title (keys *_per_100_labelled_fish)",
    "from 0 to 1": "range of the mAP50 score (definition)",
    "0 is perfect": "definition of calibration error",
    "5%": "routing table row label (key '5%' in calibration_routing_int8.json)",
    "20%": "routing table row label (key '20%' in calibration_routing_int8.json)",
    "slowest 5%": "definition of the 95th percentile",
    "Fish 1": "row name in the timeline", "Fish 2": "row name in the timeline", "Fish 3": "row name in the timeline",
    "10 seconds": "length of the haul window (event.json haul_window_s)",
    "1 thread": "timing setting (final_timing.json settings: threads 1)",
}
STRIP = [(r"results/[\w/]+\.(png|json|csv|parquet)", "file name"), (r"commit [0-9a-f]{12}", "build commit"),
         (r"Picture \d+ of \d+", "place in the clip, checked in part 2"), (r"\d+% sure", "confidence in the clip, checked in part 2")]


GENERATED = {"preview.png"}


def routing_from_matches():
    """Re-derive the review curve values from the saved matches and compare them with the JSON the page quotes."""
    import numpy as np
    import pandas as pd
    cal, bad = load("results/trust/calibration_routing_int8.json"), 0
    for s in ("seen_test", "unseen_test"):
        m = pd.read_parquet(os.path.join(ROOT, f"results/trust/matches_int8_{s}.parquet")); k = m[m.kept]
        err = (k.outcome != "tp").to_numpy(); score = 1 - k.conf.to_numpy()
        rng = np.random.default_rng(0); order = np.lexsort((rng.random(len(score)), -score))
        caught = np.cumsum(err[order]) / err.sum()
        for f in ("5%", "10%", "20%"):
            n = math.ceil(int(f[:-1]) / 100 * len(err) - 1e-9)
            got, want = caught[n - 1], cal["splits"][s]["detection_routing"]["at"][f]["caught"]
            ok = abs(got - want) < 1e-12; bad += not ok
            print(f"  review curve {s} at {f}: from matches {got:.4f}, file {want:.4f}: {'ok' if ok else 'MISMATCH'}")
    return bad


def load(f):
    p = os.path.join(ROOT, f)
    if f.endswith(".csv"):
        return list(csv.DictReader(open(p, encoding="utf-8")))
    return json.load(open(p, encoding="utf-8"))


def get(f, key):
    o = load(f)
    if f.endswith(".csv"):
        hit = [r for r in o if all(r[c] == str(v) for c, v in key["row"].items())]
        assert len(hit) == 1, (f, key)
        return hit[0][key["col"]]
    for k in key:
        o = o[k]
    return o


def show(v, f):
    if f == "str":
        return str(v)
    v = float(v)
    if f == "raw":
        return f"{int(v):,}" if v == int(v) else repr(v)
    if f == "int":
        return f"{int(round(v)):,}"
    if f[:2] == "sf":
        return ("+" if v >= 0 else "-") + f"{abs(v):.{int(f[2:])}f}"
    if f[:3] == "pct":
        return f"{v * 100:.{int(f[3:])}f}%"
    return f"{v:.{int(f[1:])}f}"


def recompute(op, inputs):
    x = [get(f, k) for f, k in inputs]
    if op == "speedup_about":
        r = x[0] / x[1]
        return f"about {int(r * 10) / 10:.1f}×"  # truncates, never rounds up
    if op == "speedup_f1":
        return f"{int(x[0] / x[1] * 10) / 10:.1f}"
    if op == "count":
        return str(len(x[0]))
    if op == "diff_f3":
        return f"{x[0] - x[1]:.3f}"
    if op == "diff_below_0.0001":
        return "less than 0.0001" if abs(x[0] - x[1]) < 0.0001 else f"NOT below 0.0001 ({x[0] - x[1]})"
    if op == "range_f1":
        return f"{min(x[0]):.1f} to {max(x[0]):.1f}"
    if op == "range_f2x":
        return f"{min(x[0]):.2f}× to {max(x[0]):.2f}×"
    if op == "between_f1":
        return "{:.1f} to {:.1f}".format(*x)
    if op == "between_f0":
        return "{:.0f} to {:.0f}".format(*x)
    return f"unknown op {op}"


class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nums, self.stack, self.text, self.imgs, self.skip, self.cur = [], [], [], [], 0, None
        self.demo, self.in_demo, self.pre, self.in_pre = "", False, "", False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "style"):
            self.skip += 1; self.in_demo = a.get("id") == "clip-data"
        if tag == "pre" and a.get("id") == "dRecord":
            self.in_pre = True
        if tag == "img":
            self.imgs.append(a.get("src"))
        if tag == "source" and a.get("srcset"):
            self.imgs.append(a.get("srcset"))
        if tag == "span" and "n" in (a.get("class") or "").split():
            self.cur = {"attrs": a, "text": ""}; self.stack.append("n")
        elif tag == "span":
            self.stack.append("s")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.in_pre = False
        if tag in ("script", "style"):
            self.skip -= 1; self.in_demo = False
        if tag == "span" and self.stack:
            if self.stack.pop() == "n":
                self.nums.append(self.cur); self.cur = None; self.text.append(" ⟨N⟩ ")

    def handle_data(self, d):
        if self.in_demo:
            self.demo += d
        elif self.skip:
            return
        elif self.in_pre:
            self.pre += d
        elif self.cur is not None:
            self.cur["text"] += d
        else:
            self.text.append(d)


def main():
    raw = open(PAGE, encoding="utf-8").read()
    p = Page(); p.feed(raw)
    fails = 0
    print(f"== 1. sourced numbers: {len(p.nums)}")
    by_file = {}
    for n in p.nums:
        a, shown = n["attrs"], n["text"].strip()
        if a["data-f"] == "derived":
            want = recompute(a["data-op"], json.loads(a["data-in"])); where = f"derived {a['data-op']}"
        else:
            key = json.loads(a["data-k"])
            want = show(get(a["data-f"], key), a["data-fmt"]); where = a["data-f"]
        ok = want == shown
        by_file.setdefault(where.split()[0] if where.startswith("derived") else where, [0, 0])[0 if ok else 1] += 1
        if not ok:
            fails += 1; print(f"  MISMATCH {where} {a.get('data-k', a.get('data-in'))}: page '{shown}', file gives '{want}'")
    for f, (ok, bad) in sorted(by_file.items()):
        print(f"  {f}: {ok} ok, {bad} mismatch")

    print("== 2. clip and timeline")
    clip = json.load(open(os.path.join(ROOT, "website/src/media/open/opening.json"), encoding="utf-8")); half = len(clip["box"]) // 2 + 1
    wrote = [[r["label"], float(r["confidence"]), *(int(r[k]) for k in ("x1", "y1", "x2", "y2"))] for r in csv.DictReader(open(os.path.join(ROOT, "results/event_showcase/boxes.csv"), encoding="utf-8"))]
    same = json.loads(p.demo) == wrote and [[b[0], *b[2:]] for b in clip["box"][:half]] == [[f"{s[0].replace(' tuna', '')} {s[1]:.2f}", *s[2:]] for s in wrote]
    b = wrote[clip["still"]]; first = f"Picture {clip['still'] + 1} of {half}" in raw and f"{b[1] * 100:.0f}% sure" in raw
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/event/boxes.csv"), encoding="utf-8"))]
    frames = sorted({int(r["frame"]) for r in rows}); want = []
    for t in sorted({int(float(r["track"])) for r in rows if r["track"]}):
        mine = [r for r in rows if r["track"] and int(float(r["track"])) == t]
        for name in ("Bigeye tuna", "Yellowfin tuna", "Albacore"):
            marks = [f"{frames.index(int(r['frame'])) / len(frames) * 100:.2f}" for r in mine if r["label"] == name]
            want += [marks] if marks else []
    got = [re.findall(r"left:([\d.]+)%", x) for x in re.findall(r'<div class="lane">(.*?)</div>', raw)]
    rec = p.pre == open(os.path.join(ROOT, "results/event/event.json"), encoding="utf-8").read()
    grey = [w for w in ("dSvg", "dTracks", "sw person", "person, blurred", "frame by frame") if w in raw]
    print(f"  {half} boxes on the clip identical to event_showcase/boxes.csv, in the opening too: {same}; first picture right: {first}")
    print(f"  timeline: {sum(map(len, got))} marks, identical to boxes.csv: {got == want}; record is event.json byte for byte: {rec}; parts of the old grey-box player left: {grey}")
    fails += (not same) + (not first) + (got != want) + (not rec) + len(grey)
    for a, b in (("docs/img/open/clip.mp4", "website/src/media/open/clip.mp4"), ("docs/img/deck.jpg", "website/src/media/deck.jpg")):
        ok = open(os.path.join(ROOT, a), "rb").read() == open(os.path.join(ROOT, b), "rb").read()
        print(f"  {a} is the approved copy: {ok}"); fails += not ok

    print("== 3. images")
    for src in p.imgs:
        local = os.path.join(ROOT, "docs", src)
        if os.path.basename(src) in GENERATED:
            print(f"  {src}: plot drawn by the builder from results files (no camera image)"); continue
        cands = [os.path.join(ROOT, "results", d, os.path.basename(src)) for d in ("trust", "showcase")]
        orig = next((c for c in cands if os.path.exists(c)), cands[0])
        if "showcase" in orig:  # camera footage must already be public on main
            pub = subprocess.run(["git", "ls-tree", "--name-only", "origin/main", os.path.relpath(orig, ROOT).replace(os.sep, "/")],
                                 cwd=ROOT, capture_output=True, text=True).stdout.strip()
            print(f"  {src}: camera footage, public on origin/main: {bool(pub)}"); fails += not pub
        h = lambda x: hashlib.sha256(open(x, "rb").read()).hexdigest()
        ok = os.path.exists(orig) and h(local) == h(orig)
        print(f"  {src}: {'identical to ' + os.path.relpath(orig, ROOT) if ok else 'NOT a copy of a results plot'}")
        fails += not ok

    print("== 3c. Trust Report copies in docs/")
    for f in ("trust_report.html", "trust_report.pdf"):
        d, r = os.path.join(ROOT, "docs", f), os.path.join(ROOT, "reports", f)
        same = lambda: open(d, "rb").read() == open(r, "rb").read().replace(b'href="../docs/', b'href="')  # links are made local, nothing else changes
        ok = os.path.exists(d) and os.path.exists(r) and same()
        print(f"  docs/{f}: {'identical to reports/' + f if ok else 'NOT identical to reports/' + f}"); fails += not ok

    print("== 3b. drawn charts against the files")
    d = json.loads(re.search(r'id="chart-data">(.*?)</script>', raw, re.S)[1]); near = lambda a, b: abs(a - b) <= 5.1e-5
    for i, s in enumerate(("seen_test", "unseen_test")):
        c = load("results/trust/calibration_routing_int8.json")["splits"][s]; curve = load("results/trust/fish_outcomes_int8.json")["splits"][s]["review_curve_caught_at_percent"]
        ok = len(curve) == len(d["curve"][i]) and all(map(near, curve, d["curve"][i])) and near(c["detection_routing"]["items"] / c["detection_routing"]["errors"], d["best"][i])
        for j, w in enumerate(("before", "after")):
            want = [r for r in c[f"reliability_{w}"] if r[2]]; ok = ok and len(want) == len(d["rel"][i][j]) and all(near(x, y) for p, q in zip(want, d["rel"][i][j]) for x, y in zip(p, q))
        print(f"  {s}: confidence bars and review curve as in the files: {ok}"); fails += not ok
    need = [os.path.join(ROOT, f"results/trust/matches_int8_{s}.parquet") for s in ("seen_test", "unseen_test")]
    skipped = not all(map(os.path.exists, need))
    if skipped:
        print("  SKIPPED: needs results/trust/matches_int8_*.parquet, the per-image matches, which are worked out locally and stay out of git")
    else:
        fails += routing_from_matches()

    print("== 4. other digits in the visible text")
    text = re.sub(r"\s+", " ", "".join(p.text))
    for rx, _ in STRIP:
        text = re.sub(rx, " ", text)
    for k in sorted(ALLOWED, key=len, reverse=True):
        text = text.replace(k, " ")
    left = [(m.group(0), text[max(0, m.start() - 45):m.end() + 25]) for m in re.finditer(r"\d[\d,.]*", text)]
    for k, why in ALLOWED.items():
        print(f"  allowed  '{k}': {why}")
    for tok, ctx in left:
        print(f"  UNSOURCED '{tok}': …{ctx}…"); fails += 1
    if not left:
        print("  no unsourced digits")

    print("== 5. banned words (whole file, scripts included)")
    for b in BANNED:
        hits = re.findall(b, raw, flags=re.I)
        print(f"  {b}: {len(hits)}"); fails += len(hits)

    print(f"== RESULT: {'PASS' if fails == 0 else 'FAIL'} ({fails} problems{', 1 check skipped' if skipped else ''})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
