"""HaulSight technical dashboard: one static page (docs/results.html) built from saved results files.

    python -m haulsight.dashboard

Every number on the page is read from a results file by its key path (num) or computed from such numbers (derived).
Each one is written as <span class="n" data-f=... data-k=... data-fmt=...>, so haulsight/dashboard_check.py can re-read
the file and confirm the text. Nothing is typed in by hand. The page needs no server: open docs/results.html directly or
serve the docs/ folder with GitHub Pages. The main site, docs/index.html, is built by website/build.py, which also copies the font used here.
"""
import html
import json
import math
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
AUTHOR = "Aniketkumar Hareshbhai Kiri"
REPO = "https://github.com/AniketKiri/haulsight"
SITE = "https://aniketkiri.github.io/haulsight/"  # GitHub Pages address once Pages serves docs/ from main
TITLE = "HaulSight technical dashboard: every test result and its source"
DESCRIPTION = ("Measured results for HaulSight, a small model that finds and names fish in public fishing-boat camera images: "
               "accuracy on seen and unseen cameras, review of uncertain detections, a cost calculator and the limitations.")
FISH = ["Albacore", "Yellowfin tuna", "Bigeye tuna", "Mahi mahi", "Opah", "OTHER"]
BANNED = [r"real[- ]?time", r"\blive\b", r"edge[- ]deployed", r"raspberry", r"succorfish", r"aquawatch", r"jetson",
          r"\barm\b", r"next test", r"not measured yet"]

# results files (paths relative to the repo root)
ACC = "results/trust/baseline_accuracy_clean.json"
BASE = "results/trust/baseline.json"
CAL = "results/trust/calibration_routing_int8.json"
EB = "results/trust/error_buckets.json"
SPJ = "results/trust/species.json"
SPC = "results/trust/species.csv"
PRIV = "results/trust/privacy.json"
ADAPT = "results/trust/adaptation_check.json"
DOCK = "results/trust/docker_check.json"
SPD = "results/trust/speedup.json"
FIN = "results/trust/final_timing.json"
SUM = "results/event/summary.json"
EVT = "results/event/event.json"
BOX = "results/event/boxes.csv"
CLIP = "website/src/media/open/opening.json"  # the pipeline's box in each frame of the approved clip, copied from SHOWBOX by website/opening_media.py
SHOW, SHOWSUM, SHOWBOX = (f"results/event_showcase/{f}" for f in ("event.json", "summary.json", "boxes.csv"))  # event_pipeline.py on the frames of that clip
# every published timing comes from one run, haulsight/trust/final_timing.py; the main site and the dashboard show the same four rows
TIME = {m: [FIN, ["setups", f"laptop_{m}", "median", "model_ms"]] for m in ("fp32", "int8")}
SETUPS = [("laptop_fp32", "Laptop, 1 thread", "Original"), ("laptop_int8", "Laptop, 1 thread", "Compressed"),
          ("docker_fp32", "Docker, 1 CPU and 1 GB", "Original"), ("docker_int8", "Docker, 1 CPU and 1 GB", "Compressed")]
TIMED = [("model_ms", "Model only", "f1", "ms"), ("whole_ms", "Whole step", "f1", "ms"), ("p95_ms", "Slowest 5%", "f1", "ms"), ("peak_mb", "Peak memory", "f0", "MB")]


def timing_cells(value, worked_out):
    """The four rows. Model and whole-step times always show lowest to highest; the others only if the highest run is more than 25% above the lowest."""
    rows = []
    for s, where, model in SETUPS:
        at = lambda which, k: [FIN, ["setups", s, which, k]]
        cells = [(name, value(*at("median", k), f) + " " + unit, worked_out("between_" + f, [at("lowest", k), at("highest", k)]) + " " + unit
                  if k in ("model_ms", "whole_ms") or lookup(*at("range_over_25_percent", k)) else "") for k, name, f, unit in TIMED]
        rows.append((where, model, cells))
    return rows


def faster(where, k):
    return [[FIN, ["setups", f"{where}_{m}", "median", k]] for m in ("fp32", "int8")]
PLOTS = []  # plots are redrawn by plots() with larger text
REPORT = ["reports/trust_report.html", "reports/trust_report.pdf"]  # copied into docs/, with links to ../docs/ made local
KNOWN, NEW, INK, SOFT, RULE = "#0a6b58", "#b9501a", "#14181a", "#555d61", "#d3d8da"  # same two chart colours as the main site

_cache = {}


def load(f):
    if f not in _cache:
        p = os.path.join(ROOT, f)
        _cache[f] = pd.read_csv(p) if f.endswith(".csv") else json.load(open(p, encoding="utf-8"))
    return _cache[f]


def lookup(f, key):
    """key is a list of JSON keys, or {"row": {col: value}, "col": name} for a CSV."""
    o = load(f)
    if f.endswith(".csv"):
        d = o
        for c, v in key["row"].items():
            d = d[d[c] == v]
        assert len(d) == 1, (f, key)
        return d.iloc[0][key["col"]]
    for k in key:
        o = o[k]
    return o


def fmt(v, f):
    if f == "str":
        return str(v)
    if f == "raw":
        return f"{int(v):,}" if float(v).is_integer() else str(v)
    if f == "int":
        return f"{int(round(float(v))):,}"
    if f.startswith("sf"):
        return f"{float(v):+.{int(f[2:])}f}"
    if f.startswith("pct"):
        return f"{float(v) * 100:.{int(f[3:])}f}%"
    if f.startswith("f"):
        return f"{float(v):.{int(f[1:])}f}"
    raise ValueError(f)


def num(f, key, f_="f3", cls=""):
    v = lookup(f, key)
    text = fmt(v, f_)
    ktxt = " › ".join(map(str, key)) if isinstance(key, list) else f"row {key['row']} › {key['col']}"
    return (f'<span class="n{" " + cls if cls else ""}" data-f="{f}" data-k="{html.escape(json.dumps(key))}" data-fmt="{f_}" '
            f'data-v="{html.escape(str(v))}" title="{html.escape(f + " › " + ktxt)}">{html.escape(text)}</span>')


# derived numbers: op names are re-implemented independently in dashboard_check.py
def derive(op, inputs):
    vals = [lookup(f, k) for f, k in inputs]
    if op == "speedup_about":   # floor to one decimal, so it never rounds up
        return f"about {math.floor(vals[0] / vals[1] * 10) / 10:.1f}×"
    if op == "speedup_f1":
        return f"{math.floor(vals[0] / vals[1] * 10) / 10:.1f}"
    if op == "count":
        return str(len(vals[0]))
    if op == "clip_seconds":    # make_clip.py joins the pictures at 5 a second
        return f"{vals[0] / 5:.1f}"
    if op == "mb_per_minute":
        return f"{vals[0] / (vals[1] / 5) * 60:.1f}"
    if op == "diff_f3":
        return f"{vals[0] - vals[1]:.3f}"
    if op == "diff_below_0.0001":
        assert abs(vals[0] - vals[1]) < 0.0001
        return "less than 0.0001"
    if op == "range_f1":
        return f"{min(vals[0]):.1f} to {max(vals[0]):.1f}"
    if op == "range_f2x":
        return f"{min(vals[0]):.2f}× to {max(vals[0]):.2f}×"
    if op in ("between_f1", "between_f0"):
        return f"{vals[0]:.{op[-1]}f} to {vals[1]:.{op[-1]}f}"
    raise ValueError(op)


def der(op, inputs):
    text = derive(op, inputs)
    srcs = "; ".join(f"{f} › {' › '.join(map(str, k))}" for f, k in inputs)
    return (f'<span class="n d" data-f="derived" data-op="{op}" data-in="{html.escape(json.dumps(inputs))}" '
            f'title="{html.escape(op + " of " + srcs)}">{html.escape(text)}</span>')


def ci(f, key, f_="f3"):
    return f"{num(f, key + [0], f_)} to {num(f, key + [1], f_)}"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- page parts
def kpis():
    w = lambda s: num(EB, ["models", "int8", "fish_rates", s, "rates", "wrong_species_per_100_labelled_fish", "value"], "f1", "big")
    r10 = lambda s: num(CAL, ["splits", s, "detection_routing", "at", "10%", "caught"], "pct1", "big")
    return f"""
<div class="kpis" role="list">
 <div class="kpi" role="listitem"><div class="k">Accuracy, mAP50</div>
  <div class="v">{num(ACC, ["metrics", "fp32_pt/seen_test", "mAP50"], "f3", "big")} <small>seen</small> · {num(ACC, ["metrics", "fp32_pt/unseen_test", "mAP50"], "f3", "big")} <small>unseen</small></div>
  <div class="c">mAP50 is a score from 0 to 1 for how well the boxes and species match the labelled fish. Original model (FP32), test cameras seen and not seen in training.</div></div>
 <div class="kpi" role="listitem"><div class="k">Wrong species / 100 fish</div>
  <div class="v">{w("seen_test")} <small>seen</small> · {w("unseen_test")} <small>unseen</small></div>
  <div class="c">Per 100 labelled fish, compressed model (INT8). The rise on unseen cameras is confirmed by a camera-level interval.</div></div>
 <div class="kpi" role="listitem"><div class="k">Review the least confident {num(CAL, ["splits", "seen_test", "detection_routing", "at", "10%", "random"], "pct0")}</div>
  <div class="v">{r10("seen_test")} <small>seen</small> · {r10("unseen_test")} <small>unseen</small></div>
  <div class="c">of wrong-species and false detections caught, against {num(CAL, ["splits", "seen_test", "detection_routing", "at", "10%", "random"], "pct0")} at random. Compressed model. Missed fish are not caught this way.</div></div>
 <div class="kpi" role="listitem"><div class="k">Compressed model</div>
  <div class="v">{num(ACC, ["size_mb", "fp32_openvino"], "f1", "big")} <small>MB</small> → {num(ACC, ["size_mb", "int8_openvino"], "f1", "big")} <small>MB</small></div>
  <div class="c">and {der("speedup_about", faster("laptop", "model_ms"))} faster for the model alone on one laptop thread, {der("speedup_about", faster("laptop", "whole_ms"))} for the whole step.</div></div>
</div>"""


def harder_clip():
    """The Fish 1 table of the main site: one row per fish, one mark per picture in which it was seen."""
    b = load(BOX); b = b[b.track.notna()]; frames = sorted(load(BOX).frame.unique()); n = len(frames)
    lane = lambda d: '<div class="lane">' + "".join(f'<i style="left:{frames.index(f) / n * 100:.2f}%"></i>' for f in d.frame) + "</div>"
    out, short = [], {"Bigeye tuna": "Bigeye", "Yellowfin tuna": "Yellowfin", "Albacore": "Albacore"}
    flagged = {r["track"] for r in load(EVT)["items_for_review"]}
    # checked against the dataset labels on 29 December 2026: boxes that overlap a label by half or more, frame by frame
    label = {3: "The dataset lists it as albacore", 4: "The dataset has no label for it", 16: "Matches the dataset label"}
    for i, t in enumerate(sorted(b.track.unique())):
        d = b[b.track == t]; names = [k for k in short if (d.label == k).any()]
        what = '<b class="ask">Ask a person</b>' if t in flagged else "<b>Accepted</b>"
        out.append(f"""<div class="frow"><b>Fish {i + 1}</b><div class="fn">{"".join(f"<span>{short[k]}</span>" for k in names)}</div><div class="fl">{"".join(lane(d[d.label == k]) for k in names)}</div><div>{what}<span class="fine">{label[int(t)]}</span></div></div>""")
    assert [("ask" in o) for o in out] == [True, False, False]
    return '<div class="ftab"><div class="frow fh"><span>Fish</span><span>The model’s name</span><span class="ft"><span>Start</span><span>10 seconds</span></span><span>What happens</span></div>' + "".join(out) + "</div>"


def clip_boxes():
    """[name, confidence, x1, y1, x2, y2] for each frame of the approved clip, exactly as event_pipeline.py wrote it."""
    b = load(SHOWBOX); assert list(b.frame) == list(range(len(b))) and b.track.nunique() == 1
    return [[r.label, float(r.confidence), int(r.x1), int(r.y1), int(r.x2), int(r.y2)] for r in b.itertuples()]


def demo():
    clip, boxes = load(CLIP), clip_boxes(); half = len(boxes)
    names, show = [b[0] for b in boxes], load(SHOW)
    k = next(i for i, n in enumerate(names) if n == names[-1]); assert 0 < k <= 4 and len(set(names[:k])) == len(set(names[k:])) == 1 and show["catch_counts"] == {names[-1]: 1}  # so the note under the player is true
    rec = "".join(f"<div><dt>{n}</dt><dd>{num(SHOW, ['catch_counts', n], 'raw')}</dd></div>" for n in show["catch_counts"]) + ("" if show["items_for_review"] else "<div><dt>Nothing to check</dt><dd></dd></div>")
    name, sure, x1, y1, x2, y2 = boxes[clip["still"]]
    ev_text = open(os.path.join(ROOT, EVT), encoding="utf-8").read()
    why = "".join(f"""<p>Fish 1 (track {num(EVT, ["items_for_review", i, "track"], "raw")} in the file) was most often called {html.escape(r["label"].lower())}: mean confidence {num(EVT, ["items_for_review", i, "mean_conf"], "f2")},
 the same name in {num(EVT, ["items_for_review", i, "label_agreement"], "pct0")} of its pictures. The pipeline’s reason: {html.escape("; ".join(r["why"]))}.</p>""" for i, r in enumerate(load(EVT)["items_for_review"]))
    return f"""
<div class="panel">
 <h3>Real footage and what the model found</h3>
 <div class="play">
  <div class="film" id="film"><video id="vid" poster="img/deck.jpg" data-src="img/open/clip.mp4" width="1280" height="750" muted playsinline preload="none" aria-label="Recorded deck footage from a fishing boat with one albacore tuna on the deck. Areas where crew stood are blurred."></video>
   <div class="vbox" id="vbox" style="left:{x1 / 12.8:.2f}%;top:{y1 / 7.5:.2f}%;width:{(x2 - x1) / 12.8:.2f}%;height:{(y2 - y1) / 7.5:.2f}%"><span>{name}</span></div></div>
  <div class="now"><div class="panel-head"><span>Fish found in this picture</span><span id="vframe">Picture {clip["still"] + 1} of {half}</span></div>
   <dl><div><dt id="vname">{name}</dt><dd id="vsure">{sure * 100:.0f}% sure</dd></div></dl>
   <div class="dctl"><button class="btn primary" id="vplay" type="button" hidden>Play</button><input type="range" id="vseek" min="0" max="{half - 1}" value="{clip["still"]}" aria-label="Picture in the clip" hidden></div>
   <div class="panel-head crec"><span>Haul record of this clip</span><span>{num(SHOWSUM, ["event_record_kb"], "f2")} KB</span></div><dl>{rec}</dl></div>
 </div>
 <p class="note">The name changed in the first few pictures. The record uses the whole clip.</p>
 <p class="fine">Recorded footage. An easy example: one fish, in clear view. The haul signal is simulated. The boxes, names and confidence are the event pipeline’s own. The clips and example pictures were made with an earlier compressed copy of the same trained model. The test scores and timings use the current copy. The two give slightly different results. Camera not used in training. Crew areas were blurred by labels, a second detector and by hand, and every picture was checked.
 Fishnet images, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>; people blurred.</p>
</div>
<div class="panel pad">
 <h3>A harder clip: when it isn’t sure</h3>
 <p>This footage isn’t shown, to protect the crew.</p>
 {harder_clip()}
 <div class="grid2"><div>{why}
  <p class="fine">A fish goes to a person when its mean confidence is low or its name keeps changing. The review result at the top of the page is a different test: it ranks single detections in the test pictures.</p></div>
 <div><p>The record of this clip is {num(SUM, ["event_record_kb"], "f2", "calc-rec")} KB. The clip itself is {num(SUM, ["video_size_mb"], "f2", "calc-clip")} MB. The haul signal is simulated: it opens the window from
  {num(EVT, ["haul_window_s", 0], "f1")} s to {num(EVT, ["haul_window_s", 1], "f1")} s, and {num(SUM, ["frames_processed"], "raw")} of {num(SUM, ["frames_total"], "raw")} pictures were processed.</p></div></div>
 <details><summary>Show the raw file</summary><pre class="record" id="dRecord" tabindex="0">{html.escape(ev_text)}</pre></details>
</div>
<script type="application/json" id="clip-data">{json.dumps(boxes)}</script>"""


def species_chart():
    sp = load(SPC)
    out = []
    for c in FISH:
        name = "Other fish" if c == "OTHER" else c
        rows = []
        for side, lab in (("seen", "seen"), ("unseen", "unseen")):
            k = {"row": {"model": "int8", "class": c}}
            r = sp[(sp.model == "int8") & (sp["class"] == c)].iloc[0]
            flag = r[f"{side}_flag"] if isinstance(r[f"{side}_flag"], str) else ""
            if flag.startswith("unusable"):
                rows.append(f'<div class="bar"><span class="bl">{lab}</span><span class="na">not scored: {num(SPC, {"row": {"model": "int8", "class": c}, "col": f"{side}_flag"}, "str")}</span></div>')
                continue
            v, lo, hi = r[f"{side}_ap50"], r[f"{side}_ap50_ci_camera_lo"], r[f"{side}_ap50_ci_camera_hi"]
            rows.append(f"""<div class="bar"><span class="bl">{lab}</span><span class="track"><span class="fill {side}" style="width:{v * 100:.1f}%"></span>
<span class="whisk" style="left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%"></span></span>
<span class="bv">{num(SPC, {**k, "col": f"{side}_ap50"})}<span class="ci"> ({num(SPC, {**k, "col": f"{side}_ap50_ci_camera_lo"})}–{num(SPC, {**k, "col": f"{side}_ap50_ci_camera_hi"})})</span></span></div>""")
        r = sp[(sp.model == "int8") & (sp["class"] == c)].iloc[0]
        unusable = str(r.unseen_flag).startswith("unusable")
        clear = (r.ap50_drop_ci_camera_lo > 0 or r.ap50_drop_ci_camera_hi < 0) and not unusable
        verdict = "not scored on unseen cameras" if unusable else ("clear drop" if clear else "uncertain")
        low = [f"{s}: {r[f'{s}_flag']}" for s in ("seen", "unseen") if isinstance(r[f"{s}_flag"], str) and not r[f"{s}_flag"].startswith("unusable")]
        k = {"row": {"model": "int8", "class": c}}
        sup = f'{num(SPC, {**k, "col": "seen_support"}, "int")} / {num(SPC, {**k, "col": "unseen_support"}, "int")} boxes'
        out.append(f"""<div class="sp"><div class="sph"><b>{name}</b><span class="tagv {'ok' if clear else ('na' if unusable else 'unc')}">{verdict}</span>
<span class="fine">{sup}{' · ' + html.escape('; '.join(low)) if low else ''}</span></div>{''.join(rows)}</div>""")
    return "".join(out)


def error_chart():
    f = load(EB)["models"]["int8"]["fish_rates"]
    names = {"missed": "Missed fish", "wrong_species": "Wrong species", "duplicate": "Second box on one fish",
             "localisation": "Right species, box in wrong place", "class_and_loc": "Wrong species and box in wrong place",
             "background": "Box where there is no fish"}
    mx = max(f[s]["rates"][f"{k}_per_100_labelled_fish"]["ci_camera"][1] for s in ("seen_test", "unseen_test") for k in names)
    out = []
    for k, n in names.items():
        key = f"{k}_per_100_labelled_fish"; base = ["models", "int8", "fish_rates"]
        rows = []
        for s, lab in (("seen_test", "seen"), ("unseen_test", "unseen")):
            r = f[s]["rates"][key]; lo, hi = r["ci_camera"]
            rows.append(f"""<div class="bar"><span class="bl">{lab}</span><span class="track"><span class="fill {lab}" style="width:{r['value'] / mx * 100:.1f}%"></span>
<span class="whisk" style="left:{lo / mx * 100:.1f}%;width:{(hi - lo) / mx * 100:.1f}%"></span></span>
<span class="bv">{num(EB, base + [s, "rates", key, "value"], "f1")}<span class="ci"> ({num(EB, base + [s, "rates", key, "ci_camera", 0], "f1")}–{num(EB, base + [s, "rates", key, "ci_camera", 1], "f1")})</span></span></div>""")
        d = f["difference"][key]
        tag = "confirmed" if d["real_difference"] else "not confirmed"
        out.append(f"""<div class="sp"><div class="sph"><b>{n}</b><span class="tagv {'ok' if d['real_difference'] else 'unc'}">{tag}</span>
<span class="fine">unseen minus seen {num(EB, base + ["difference", key, "unseen_minus_seen"], "sf1")} ({ci(EB, base + ["difference", key, "ci_camera"], "sf1")})</span></div>{''.join(rows)}</div>""")
    real = [k for k in names if f["difference"][f"{k}_per_100_labelled_fish"]["real_difference"]]
    assert real == ["wrong_species", "class_and_loc"], real  # the text names exactly these two
    return "".join(out)


def results():
    v = lambda m, s: num(ACC, ["metrics", f"{m}/{s}", "mAP50"])
    am = [ACC, ["metrics"]]
    m = lambda mdl, s: [ACC, ["metrics", f"{mdl}/{s}", "mAP50"]]
    rt = lambda s, frac: "".join(f'<td class="r">{num(CAL, ["splits", s, "detection_routing", "at", frac, k], "pct1")}</td>' for k in ("caught", "random", "oracle"))
    routing_rows = "".join(f"<tr><td>{fr}</td>{rt('seen_test', fr)}{rt('unseen_test', fr)}</tr>" for fr in ("5%", "10%", "20%"))
    rate = lambda s, k: num(EB, ["models", "int8", "fish_rates", s, "rates", f"{k}_per_100_labelled_fish", "value"], "f1")
    dif = lambda k: (num(EB, ["models", "int8", "fish_rates", "difference", f"{k}_per_100_labelled_fish", "unseen_minus_seen"], "sf1"),
                     ci(EB, ["models", "int8", "fish_rates", "difference", f"{k}_per_100_labelled_fish", "ci_camera"], "sf1"))
    sp = load(SPC); sp8 = sp[sp.model == "int8"].set_index("class")
    fish_clear = [c for c in FISH if sp8.loc[c].ap50_drop_ci_camera_lo > 0 and not str(sp8.loc[c].unseen_flag).startswith("unusable")]
    assert fish_clear == ["Yellowfin tuna"] and sp8.loc["Human"].ap50_drop_ci_camera_lo > 0, fish_clear
    hk = {"row": {"model": "int8", "class": "Human"}}
    return f"""
<div class="panel pad">
 <h3 id="fails">Where it fails</h3>
 <p>Every mistake on a fish was put in one group, at the confidence the counting pipeline uses. Rates are per 100 labelled fish
 ({num(EB, ["models", "int8", "fish_rates", "seen_test", "labelled_fish"], "raw")} seen, {num(EB, ["models", "int8", "fish_rates", "unseen_test", "labelled_fish"], "raw")} unseen), compressed model.</p>
 <p class="finding">Wrong species rises from {rate("seen_test", "wrong_species")} to {rate("unseen_test", "wrong_species")} per 100 labelled
 fish on unseen cameras (difference {dif("wrong_species")[0]}, interval {dif("wrong_species")[1]}).</p>
 <p>Wrong species with the box in the wrong place also rises, from {rate("seen_test", "class_and_loc")} to {rate("unseen_test", "class_and_loc")}
 (difference {dif("class_and_loc")[0]}, interval {dif("class_and_loc")[1]}). These are the only two confirmed differences.
 Missed fish are the largest group ({rate("seen_test", "missed")} seen, {rate("unseen_test", "missed")} unseen per 100 labelled fish),
 with no confirmed difference between seen and unseen cameras.</p>
 <div class="chart">{error_chart()}</div>
 <p class="fine">The groups say what kind of mistake happened, not why. A sample of errors has been tagged with possible
 causes, but the tags have not been checked, so they are not used.</p>
</div>

<div class="panel pad">
 <h3 id="sure">Does it know when it is wrong?</h3>
 <p>Expected calibration error (the average gap between confidence and how often a detection is right; 0 is perfect) falls
 from {num(CAL, ["splits", "seen_test", "ece_before"])} to {num(CAL, ["splits", "seen_test", "ece_after"])} on seen cameras and from
 {num(CAL, ["splits", "unseen_test", "ece_before"])} to {num(CAL, ["splits", "unseen_test", "ece_after"])} on unseen cameras after one rescaling
 factor fitted on validation images (temperature {num(CAL, ["temperature"])}). The rescaling does not change which detections go to review.</p>
 <figure class="plot"><picture><source srcset="img/reliability_tall.png" media="(max-width: 1120px)">
  <img src="img/reliability_wide.png" alt="Reliability: share of detections that are correct against confidence, before and after rescaling, seen and unseen cameras" loading="lazy"></picture>
  <figcaption>Is the confidence honest? Bars after rescaling, line before; the dashed line is perfect. Compressed model. Drawn from results/trust/calibration_routing_int8.json.</figcaption></figure>
 <figure class="plot"><picture><source srcset="img/routing_tall.png" media="(max-width: 1120px)">
  <img src="img/routing_wide.png" alt="Share of wrong-species and false detections caught against share of detections reviewed, least confident first, with random and best-possible lines" loading="lazy"></picture>
  <figcaption>Review by lowest confidence; the dotted line is the best possible, the dashed line random review. Compressed model. Drawn from the saved matches, checked against results/trust/calibration_routing_int8.json.</figcaption></figure>
 <p>Reviewing the least confident 10% of detections catches {num(CAL, ["splits", "seen_test", "detection_routing", "at", "10%", "caught"], "pct1")}
 of wrong-species and false detections on seen cameras (interval {ci(CAL, ["splits", "seen_test", "ci", "camera", "detection/10%/caught"], "pct1")}) and
 {num(CAL, ["splits", "unseen_test", "detection_routing", "at", "10%", "caught"], "pct1")} on unseen cameras
 ({ci(CAL, ["splits", "unseen_test", "ci", "camera", "detection/10%/caught"], "pct1")}).</p>
 <details><summary>Full review table at 5%, 10% and 20%</summary>
 <div class="tw"><table><thead><tr><th rowspan="2">Reviewed</th><th colspan="3">Seen cameras</th><th colspan="3">Unseen cameras</th></tr>
 <tr><th class="r">Caught</th><th class="r">Random</th><th class="r">Best possible</th><th class="r">Caught</th><th class="r">Random</th><th class="r">Best possible</th></tr></thead>
 <tbody>{routing_rows}</tbody></table></div>
 </details>
 <p class="warnbox">This review only covers fish the model detected. It cannot catch a fish the model missed completely.</p>
</div>

<div class="panel pad">
 <h3>Two sets of scores</h3>
 <p>mAP50 is a score from 0 to 1 for how well the model's boxes and species match the labelled fish.
 Scored with the Ultralytics validator on the same test images. The original model is the one usually quoted for HaulSight;
 the compressed model is smaller and faster and is the one the rest of this tab tests.</p>
 <div class="tw"><table><thead><tr><th>Model</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th></tr></thead><tbody>
 <tr><td>Original (FP32, PyTorch)</td><td class="r">{v("fp32_pt", "seen_test")}</td><td class="r">{v("fp32_pt", "unseen_test")}</td></tr>
 <tr><td>Original exported to OpenVINO (FP32)</td><td class="r">{v("fp32_openvino", "seen_test")}</td><td class="r">{v("fp32_openvino", "unseen_test")}</td></tr>
 <tr><td>Compressed (INT8, OpenVINO)</td><td class="r">{v("int8_openvino", "seen_test")}</td><td class="r">{v("int8_openvino", "unseen_test")}</td></tr>
 </tbody></table></div>
 <p>Against the FP32 export, the compressed model loses {der("diff_f3", [m("fp32_openvino", "seen_test"), m("int8_openvino", "seen_test")])} mAP50
 on seen cameras and {der("diff_below_0.0001", [m("fp32_openvino", "unseen_test"), m("int8_openvino", "unseen_test")])} on unseen cameras.
 mAP50 counts a box as right when it overlaps the label by at least half and names the right class. It is not the COCO-style AP
 published by the Fishnet authors, so the two must not be compared.</p>
 <details><summary>How the scores and intervals were worked out</summary>
 <p class="fine">Test set: {num(ACC, ["split_sizes", "seen_test", "images"], "raw")} images from {num(ACC, ["split_sizes", "seen_test", "cameras"], "raw")} cameras
 seen in training and {num(ACC, ["split_sizes", "unseen_test", "images"], "raw")} images from {num(ACC, ["split_sizes", "unseen_test", "cameras"], "raw")} cameras
 that were not. Frames from one camera look alike, so every interval on this tab comes from resampling whole cameras
 ({num(SPC, {**hk, "col": "n_boot"}, "int")} resamples). An interval that includes zero means the difference may be chance.
 Intervals and per-species figures come from the project's own scorer, which gives {num(SPJ, ["models", "int8", "overall", "mAP50", "seen_test", "value"])} and
 {num(SPJ, ["models", "int8", "overall", "mAP50", "unseen_test", "value"])} for the compressed model, against {v("int8_openvino", "seen_test")} and
 {v("int8_openvino", "unseen_test")} from the validator; the two prepare images slightly differently.</p>
 </details>
</div>

<div class="panel pad">
 <h3 id="species">By fish species</h3>
 <p>mAP50 for each fish species, compressed model; the thin band is the camera-level 95% interval. For fish species, only the
 Yellowfin tuna drop is clear. The drop for people is also clear (crew are a class the model detects for blurring). For the
 other fish species the drop is uncertain, and Opah has too few boxes on unseen cameras to score. A species is low support
 when either test set has fewer than {num(SPJ, ["low_support_below"], "raw")} boxes.</p>
 <details><summary>Species details: mAP50 for each fish species, with intervals</summary>
 <div class="chart">{species_chart()}</div>
 </details>
</div>

<div class="panel pad">
 <h3 id="adapting">Adapting to new cameras</h3>
 <p>On a separate set of {num(ADAPT, ["image_counts", "new_cameras_1714"], "raw")} new-camera frames, fine-tuning the original model on 200
 frames from those cameras raised mAP50 from {num(ADAPT, ["scores", "base", "new_cameras_1714", "mAP50"])} to
 {num(ADAPT, ["new_cameras_1714_ft200_mean_mAP50"])} (mean of 3 seeds, range {ci(ADAPT, ["new_cameras_1714_ft200_range"])}), while on the
 seen-camera test set it fell from {num(ADAPT, ["scores", "base", "seen_test_872", "mAP50"])} to {num(ADAPT, ["seen_test_872_ft200_mean_mAP50"])}
 (range {ci(ADAPT, ["seen_test_872_ft200_range"])}). These are FP32 figures on a different image set from the scores above, so they
 cannot be set side by side with them.</p>
</div>

<div class="panel pad unsure">
 <h3>What is uncertain</h3>
 <ul>
  <li>Species drops other than Yellowfin tuna (and people): the intervals include zero.</li>
  <li>Opah on unseen cameras: too few boxes to score. Mahi mahi on unseen cameras: low support.</li>
  <li>Error groups other than wrong species and wrong species with misplaced box: no confirmed difference between seen and unseen cameras.</li>
  <li>All intervals are wide: {num(SPJ, ["models", "int8", "n_cameras", "seen_test"], "raw")} seen and {num(SPJ, ["models", "int8", "n_cameras", "unseen_test"], "raw")} unseen test cameras.</li>
  <li>Why errors happen: the sampled tags are unchecked.</li>
 </ul>
</div>"""


def business():
    ex = '<span class="ex">example value, change this</span>'
    field = lambda i, lab, val, step, unit: f"""<div class="fld"><label for="{i}">{lab}</label>
<div class="inp"><input type="number" id="{i}" value="{val}" min="0" step="{step}" inputmode="decimal"><span class="u">{unit}</span></div>{ex}</div>"""
    return f"""
<div class="panel pad">
 <h3 id="size">Sending every clip, or sending event records</h3>
 <p>The <a href="index.html#calculator">main site’s calculator</a> works per minute of video and leaves the records out. This one compares whole demo clips with their records. An example calculator, not a forecast. Change every input to your own figures. The only measured values are the sizes from
 the harder clip on the Demo tab: a clip of {num(SUM, ["video_size_mb"], "f2")} MB and an event record of {num(SUM, ["event_record_kb"], "f2")} KB
 (1 MB = 1,000 KB). Nothing here is a claimed saving.</p>
 <div class="calc">
  <div class="fields">
   {field("cV", "Vessels", 5, 1, "vessels")}
   {field("cE", "Events per vessel per day", 3, 1, "per day")}
   {field("cP", "Data price per MB", 0.20, 0.01, "£ / MB")}
   {field("cS", "Share of events sent to review", 20, 1, "%")}
   {field("cM", "Minutes per review", 5, 0.5, "min")}
   {field("cR", "Reviewer hourly cost", 22, 0.5, "£ / hour")}
  </div>
  <div class="out" role="status">
   <div class="tw"><table class="ctab"><thead><tr><th>Per day</th><th class="r">Every clip</th><th class="r">Event records</th></tr></thead><tbody>
    <tr><td>Data sent</td><td class="r" id="oAmb"></td><td class="r" id="oBmb"></td></tr>
    <tr><td>Data cost</td><td class="r" id="oAdc"></td><td class="r" id="oBdc"></td></tr>
    <tr><td>Review time</td><td class="r" id="oAh"></td><td class="r" id="oBh"></td></tr>
    <tr><td>Review cost</td><td class="r" id="oArc"></td><td class="r" id="oBrc"></td></tr>
    <tr class="tot"><td>Total per day</td><td class="r" id="oAt"></td><td class="r" id="oBt"></td></tr>
    <tr class="tot"><td>Total per 30 days</td><td class="r" id="oA30"></td><td class="r" id="oB30"></td></tr>
   </tbody></table></div>
   <p class="diff" id="oDiff"></p>
  </div>
 </div>
 <h4>How it is worked out</h4>
 <ul class="plain fine">
  <li><b>Every clip:</b> data = vessels × events × clip size.</li>
  <li><b>Event records:</b> data = vessels × events × record size, plus the clip for each event sent to review, because a person
  needs the video to check it.</li>
  <li><b>Review</b> is the same in both: vessels × events × share sent to review × minutes per review. The calculator does not assume
  that HaulSight shortens review; that has not been measured.</li>
  <li>The share sent to review is your choice. The measured review result (least confident 10% of single detections) is not a
  share of events, so it is not used here.</li>
 </ul>
 <p class="warnbox">An event record does not replace video where video evidence is required.</p>
</div>"""


def compute():
    st = lambda k: num(FIN, ["settings", k], "raw")
    body = "".join(f'<tr><td data-l="Where">{where}</td><td data-l="Model">{model}</td>' + "".join(f'<td class="r" data-l="{name}"><span>{v}' + (f'<br><span class="ci">{r}</span>' if r else "") + "</span></td>" for name, v, r in cells) + "</tr>"
                   for where, model, cells in timing_cells(num, der))
    head = "".join(f'<th class="r">{name}</th>' for _, name, _, _ in TIMED)
    return f"""
<div class="panel pad">
 <h3 id="timing">Time per image</h3>
 <p>Each row is the middle of {st("processes")} runs, each on the same {st("pictures")} pictures at {st("input")} px with one thread. "Model only" is the model by itself. "Whole step" also
 opens (decodes) and resizes the picture and sorts the results. It doesn't include reading the file or drawing boxes. The small grey range is the lowest to the highest run.</p>
 <div class="tw"><table class="tm"><thead><tr><th>Where</th><th>Model</th>{head}</tr></thead><tbody>{body}</tbody></table></div>
 <p>On the laptop the compressed model is {der("speedup_about", faster("laptop", "model_ms"))} faster for the model alone and {der("speedup_about", faster("laptop", "whole_ms"))} for the whole step.
 In Docker it is {der("speedup_about", faster("docker", "model_ms"))} and {der("speedup_about", faster("docker", "whole_ms"))}.</p>
 <p>All tests ran on a laptop, not on a small device or a vessel.</p>
 <p class="fine">All four rows come from one run of one script, in a changing order ({num(FIN, ["machine", "cpu"], "str")}). "Original" is FP32 and "Compressed" is INT8, both run with OpenVINO. The Docker rows limit the
 laptop in software ({num(FIN, ["settings", "docker_limits"], "str")}); the processor is still the laptop's. "Slowest 5%" is the time that the slowest 5% of pictures reach or pass. Peak memory is the whole
 process, measured the same way in all four rows. How many camera streams one computer can handle has not been measured.</p>
</div>"""


def limitations():
    pv = lambda s: num(PRIV, ["models", "int8", s, "not_blurred_at_all", "value"], "pct1")
    return f"""
<div class="panel pad">
 <ul class="lim">
  <li><b>Public data only.</b> Everything uses the public Fishnet images (CC BY-SA 4.0). There is no vessel partner and no private footage.</li>
  <li><b>Sensor data is simulated.</b> The haul signal in the demo is simulated, not recorded.</li>
  <li><b>Emulated limits.</b> The 1 CPU / 1 GB figures limit a laptop in software; they are not measurements on a small device.
  Speed was measured on a laptop. It has not been tested on a small device or on a vessel.</li>
  <li><b>Counting is not validated.</b> No fish counts were checked against a true count.</li>
  <li><b>No sizes.</b> It doesn’t estimate weight or length.</li>
  <li><b>Review cannot catch missed fish.</b> Review by confidence only sees fish the model detected.</li>
  <li id="privacy"><b>Crew privacy.</b> Crew blurring uses this detector: in single test frames about 1 in 5 labelled people would get no blur
  ({pv("seen_test")} seen, {pv("unseen_test")} unseen cameras, INT8); public images were also blurred by labels, a second detector and by hand.
  Do not use the automatic blur without a human check.</li>
  <li><b>Few cameras.</b> {num(SPJ, ["models", "int8", "n_cameras", "seen_test"], "raw")} seen and {num(SPJ, ["models", "int8", "n_cameras", "unseen_test"], "raw")} unseen test cameras, so intervals are wide and several species have few boxes.</li>
  <li><b>Unseen cameras, same dataset.</b> Unseen cameras are cameras left out of training from the same public dataset; other boats, gear or light may do worse.</li>
  <li><b>Not comparable with Fishnet's published numbers.</b> Those are COCO-style AP; this page uses mAP50.</li>
 </ul>
</div>"""


CSS = """
@font-face{font-family:Hanken;font-weight:400 700;font-display:swap;src:url(fonts/hanken-grotesk.woff2) format("woff2")}
:root{color-scheme:light;--ink:#14181a;--soft:#555d61;--rule:#d3d8da;--acc:#0a6b58;--new:#b9501a;--m:clamp(20px,3.2vw,40px)}
*{box-sizing:border-box;min-width:0}html{-webkit-text-size-adjust:100%}
body{margin:0;background:#fff;color:var(--ink);font:400 17px/1.55 Hanken,"Segoe UI",Arial,sans-serif;font-variant-numeric:lining-nums tabular-nums}
.wrap{width:min(1360px,100% - 2*var(--m));margin-inline:auto}
a{color:inherit;text-underline-offset:.2em;text-decoration-thickness:1px}
:focus-visible{outline:3px solid var(--acc);outline-offset:3px}
.skip{position:absolute;left:var(--m);top:-60px;z-index:60;background:var(--ink);color:#fff;padding:12px 16px}.skip:focus{top:8px}
.top{border-bottom:1px solid var(--rule)}.top .wrap{min-height:60px;display:flex;align-items:center;justify-content:space-between;gap:6px 28px;flex-wrap:wrap}
.top a{text-decoration:none;font-size:16px;padding:10px 0;min-height:44px;display:inline-flex;align-items:center}.top .brand{font-weight:700;font-size:19px;letter-spacing:-.02em}.top nav{display:flex;gap:4px 28px;flex-wrap:wrap}
header.intro{padding:clamp(36px,5vw,64px) 0 0}
h1,h2,h3,h4{font-weight:600;letter-spacing:-.015em;text-wrap:balance}
h1{font-size:clamp(34px,4.1vw,52px);font-weight:500;line-height:1.06;letter-spacing:-.03em;margin:0 0 18px;max-width:20ch}
.by{color:var(--soft);font-size:clamp(18px,1.6vw,20px);line-height:1.45;margin:0;max-width:62ch}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:28px 24px;margin:clamp(32px,4vw,52px) 0 36px}
.kpi{border-top:1px solid var(--ink);padding-top:12px}
.kpi .k{font-weight:600}
.kpi .v{font-weight:600;font-size:26px;line-height:1.25;letter-spacing:-.02em;margin:6px 0}.kpi .v small{font-size:15px;font-weight:400;color:var(--soft);letter-spacing:0}
.kpi .c{font-size:15px;color:var(--soft);line-height:1.5}
.n{text-decoration:underline dotted #8b9599;text-decoration-thickness:1px;text-underline-offset:3px;cursor:pointer}
#srcTip{position:absolute;z-index:50;max-width:min(360px,calc(100vw - 24px));background:var(--ink);color:#fff;font-size:15px;line-height:1.4;padding:10px 12px;border-radius:4px;overflow-wrap:anywhere}#srcTip[hidden]{display:none}
.tabs{display:flex;gap:0 28px;flex-wrap:wrap;border-bottom:1px solid var(--ink);margin:0 0 28px}
.tabs button{font:500 17px/1.2 Hanken,"Segoe UI",Arial,sans-serif;color:var(--soft);background:none;border:0;border-bottom:3px solid transparent;padding:12px 0;cursor:pointer;min-height:48px;transition:color .2s,border-color .2s}
.tabs button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--acc)}
[role=tabpanel]{display:none}[role=tabpanel].on{display:block}
.panel{margin:0 0 clamp(36px,4vw,56px)}.panel.pad{border-top:1px solid var(--ink);padding-top:18px}[role=tabpanel]>.panel.pad:first-child{border:0;padding-top:0}
.panel-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 16px;font-weight:600;padding:10px 0;border-bottom:1px solid var(--ink)}
.crec{margin-top:26px}.panel-head span+span{font-weight:400;color:var(--soft)}
h3{font-size:24px;line-height:1.25;margin:0 0 10px}h4{margin:22px 0 6px;font-size:18px}
p{margin:0 0 12px;max-width:78ch;text-wrap:pretty}.fine{font-size:15px;line-height:1.5;color:var(--soft)}
.tag-sim{font-weight:600}
.play{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(0,1fr);gap:24px 48px;margin:18px 0 14px;align-items:start}.film{position:relative;border-radius:4px;overflow:hidden;background:#0d1419}.film video{display:block;width:100%;height:auto;aspect-ratio:1280/750}
.vbox{position:absolute;border:3px solid #5ff0d8;pointer-events:none}.vbox span{position:absolute;left:-3px;bottom:100%;background:#5ff0d8;color:#10151a;font-weight:600;font-size:16px;line-height:1;padding:6px 9px;white-space:nowrap}
.now dl{margin:0}.now dl div{display:flex;justify-content:space-between;gap:16px;padding:14px 0;border-bottom:1px solid var(--rule);font-size:22px;font-weight:600}.now dd{margin:0}
.dctl{display:flex;align-items:center;gap:16px;padding:16px 0}.dctl input{flex:1;height:44px;margin:0;accent-color:var(--acc);cursor:pointer}
.btn{font:500 17px/1.2 Hanken,"Segoe UI",Arial,sans-serif;border:1px solid var(--ink);background:#fff;color:var(--ink);border-radius:6px;padding:12px 20px;min-height:48px;min-width:96px;cursor:pointer;transition:background-color .2s,transform .15s}
.btn.primary{background:var(--ink);color:#fff}.btn:active{transform:scale(.98)}[hidden]{display:none!important}
@media(hover:hover){.top nav a:hover,p a:hover{color:var(--acc)}.btn.primary:hover{background:var(--acc);border-color:var(--acc)}.tabs button:hover,summary:hover{color:var(--acc)}}
.ftab{border-top:1px solid var(--ink);margin:18px 0 24px}.frow{display:grid;grid-template-columns:90px 130px minmax(0,1fr) 250px;gap:8px 24px;align-items:center;padding:16px 0;border-bottom:1px solid var(--rule)}.fh{padding:10px 0;font-size:15px;color:var(--soft)}.ft{display:flex;justify-content:space-between}
.fn span{display:block;line-height:32px}.lane{position:relative;height:32px;border-bottom:1px solid var(--rule)}.lane:last-child{border:0}.lane i{position:absolute;top:6px;bottom:6px;width:1.7%;background:var(--ink)}.frow .fine{display:block}.frow>div>b{color:var(--acc)}.frow>div>b.ask{color:var(--new)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px 48px}
ul.plain{padding-left:20px;margin:0 0 12px;max-width:78ch}ul.plain li{margin:0 0 8px}
.record{font:14px/1.5 Consolas,Menlo,monospace;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);padding:14px 0;overflow:auto;max-height:380px;margin:0;white-space:pre}
.tw{overflow-x:auto;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:16px}th,td{padding:10px 16px 10px 0;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}th:last-child,td:last-child{padding-right:0}
th{font-weight:600;border-color:var(--ink)}.r{text-align:right}
.ci{color:var(--soft);font-size:15px}.na{color:var(--soft)}
.finding{font-weight:600;font-size:20px;line-height:1.4;letter-spacing:-.01em}
.warnbox{font-weight:600;border-top:1px solid var(--ink);padding-top:14px;margin-top:18px}
.chart{display:grid;grid-template-columns:1fr 1fr;gap:0 48px;margin:18px 0}
.sp{padding:14px 0;border-top:1px solid var(--rule)}
.sph{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 14px;margin-bottom:6px}
.tagv{font-size:15px;color:var(--soft)}.tagv.ok{color:var(--ink);font-weight:600}
.bar{display:grid;grid-template-columns:58px 1fr auto;align-items:center;gap:12px;font-size:15px;margin:6px 0}
.bl{color:var(--soft)}.track{position:relative;height:16px;background:#eef1f1}
.fill{position:absolute;left:0;top:0;bottom:0}.fill.seen{background:var(--acc)}.fill.unseen{background:var(--new)}
.whisk{position:absolute;top:7px;height:2px;background:var(--ink)}
.whisk:before,.whisk:after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:var(--ink)}.whisk:before{left:0}.whisk:after{right:0}
.bv{white-space:nowrap}
.plot{margin:20px 0 24px}.plot img{display:block;width:100%;height:auto}
figcaption{font-size:15px;color:var(--soft);margin-top:8px;max-width:78ch}
details{margin:14px 0;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
summary{cursor:pointer;font-weight:600;min-height:56px;display:flex;align-items:center;justify-content:space-between;gap:16px;list-style:none;transition:color .2s}summary::-webkit-details-marker{display:none}summary:after{content:"+";font-size:26px;font-weight:400;line-height:1}details[open]>summary:after{content:"\\2212"}details[open]{padding-bottom:16px}
.calc{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:40px 72px;margin:24px 0 28px;align-items:start}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px 24px}
.fld label{display:block;font-weight:600;font-size:16px;margin-bottom:6px}
.inp{display:flex;align-items:center;border:1px solid var(--ink);border-radius:4px}.inp:focus-within{outline:3px solid var(--acc);outline-offset:2px}
.inp input{flex:1;border:0;background:none;color:inherit;font:500 18px Hanken,"Segoe UI",Arial,sans-serif;padding:9px 12px;min-height:46px;outline:0}
.inp .u{font-size:15px;color:var(--soft);padding-right:12px;white-space:nowrap}
.ex{display:block;font-size:15px;color:var(--soft);margin-top:4px}
tr.tot td{font-weight:600}
.diff{font-size:18px;font-weight:600;margin-top:16px}
ul.lim{margin:0;padding:0;list-style:none}ul.lim li{padding:14px 0;border-bottom:1px solid var(--rule);max-width:none}ul.lim li b{display:block}
.foot{border-top:1px solid var(--rule);margin-top:clamp(48px,6vw,88px);padding:28px 0 48px;font-size:15px;color:var(--soft)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
code{font:inherit;overflow-wrap:anywhere}
@media (max-width:1100px){.calc{grid-template-columns:1fr}.kpis{grid-template-columns:1fr 1fr}}
@media (max-width:900px){.play,.grid2,.chart{grid-template-columns:minmax(0,1fr)}.play{gap:18px}.fh{display:none}.frow{grid-template-columns:100px minmax(0,1fr)}.frow>:first-child{grid-row:1}.frow>:last-child{grid-row:1;grid-column:2}}
@media (max-width:760px){.tm thead{display:none}.tm tr{display:block;padding:12px 0;border-bottom:1px solid var(--rule)}.tm td{display:grid;grid-template-columns:120px 1fr;border:0;padding:4px 0;text-align:left}.tm td:before{content:attr(data-l);color:var(--soft)}}
@media (max-width:520px){.kpis,.fields{grid-template-columns:minmax(0,1fr)}.tabs{gap:0 20px}.bar{grid-template-columns:52px 1fr}.bar .bv,.bar .na{grid-column:2}}
@media (prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important}}
"""

JS = r"""
(function(){"use strict";
var $=function(i){return document.getElementById(i)};
/* tabs */
var tabs=[].slice.call(document.querySelectorAll('[role=tab]'));
function show(id,focus){tabs.forEach(function(t){var on=t.getAttribute('aria-controls')===id;t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1;
 $(t.getAttribute('aria-controls')).classList.toggle('on',on);if(on&&focus)t.focus();});
 if(history.replaceState)history.replaceState(null,'','#'+id.replace('tab-',''));if(id!=='tab-demo'&&going)stop();}
tabs.forEach(function(t,i){t.addEventListener('click',function(){show(t.getAttribute('aria-controls'))});
 t.addEventListener('keydown',function(e){var k=e.key,j=k==='ArrowRight'?i+1:k==='ArrowLeft'?i-1:k==='Home'?0:k==='End'?tabs.length-1:null;
  if(j===null)return;e.preventDefault();j=(j+tabs.length)%tabs.length;show(tabs[j].getAttribute('aria-controls'),true);});});
function fromHash(){var h=location.hash.replace('#','');if(h&&$('tab-'+h))show('tab-'+h);else if(h&&$(h)&&$(h).closest('[role=tabpanel]')){show($(h).closest('[role=tabpanel]').id);if(history.replaceState)history.replaceState(null,'','#'+h);$(h).scrollIntoView();}}window.addEventListener('hashchange',fromHash);
(function(){var tip=document.createElement('div');tip.id='srcTip';tip.hidden=true;tip.setAttribute('role','status');document.body.appendChild(tip);var cur=null;document.addEventListener('click',function(e){var n=e.target.closest&&e.target.closest('.n');if(!n||n===cur){tip.hidden=true;cur=null;return;}tip.textContent='Source: '+n.title;tip.hidden=false;cur=n;var r=n.getBoundingClientRect(),tw=tip.offsetWidth;var x=Math.max(12,Math.min(r.left+scrollX,scrollX+document.documentElement.clientWidth-tw-12));tip.style.left=x+'px';tip.style.top=(r.bottom+scrollY+6)+'px';});document.addEventListener('keydown',function(e){if(e.key==='Escape'){tip.hidden=true;cur=null;}});})();
/* the clip: the model's own box, name and confidence for the picture on screen */
var B=JSON.parse($('clip-data').textContent),V=$('vid'),SL=$('vseek'),PB=$('vplay'),HZ=5,at=+SL.value,going=false,ready=false;
function put(i){at=i;var b=B[i],s=$('vbox').style;s.left=b[2]/12.8+'%';s.top=b[3]/7.5+'%';s.width=(b[4]-b[2])/12.8+'%';s.height=(b[5]-b[3])/7.5+'%';$('vbox').firstChild.textContent=$('vname').textContent=b[0];
 var p=Math.round(b[1]*100)+'% sure';$('vsure').textContent=p;$('vframe').textContent='Picture '+(i+1)+' of '+B.length;SL.value=i;SL.setAttribute('aria-valuetext','Picture '+(i+1)+', '+b[0]+', '+p);}
function pic(t){var n=B.length-1,k=Math.floor(t*HZ+.02)%(2*n);return k>n?2*n-k:k;}
function stop(){going=false;PB.textContent='Play';V.pause();}
function follow(){if(!going)return;if(V.readyState>1&&!V.seeking)put(pic(V.currentTime));requestAnimationFrame(follow);}
function seek(i){V.currentTime=(i+.5)/HZ;}
V.loop=true;V.addEventListener('loadeddata',function(){if(!ready){ready=true;seek(at);PB.hidden=SL.hidden=false;}});
/* loaded whole, so that the slider can reach any picture on any server */
(window.fetch&&location.protocol!=='file:'?fetch(V.dataset.src).then(function(r){if(!r.ok)throw 0;return r.blob()}).then(function(b){return URL.createObjectURL(b)}):Promise.reject()).catch(function(){return V.dataset.src}).then(function(u){V.preload='auto';V.src=u;V.load();});
PB.addEventListener('click',function(){if(going){stop();seek(at);return;}going=true;PB.textContent='Pause';V.play().catch(stop);follow();});
SL.addEventListener('input',function(){var i=+SL.value;stop();put(i);seek(i);});
/* calculator: measured sizes read from the page's sourced numbers (results/event/summary.json) */
var CLIP=parseFloat(document.querySelector('.calc-clip').dataset.v),REC=parseFloat(document.querySelector('.calc-rec').dataset.v)/1000;
function v(i){var x=parseFloat($(i).value);return isFinite(x)&&x>=0?x:0;}
function mb(x){return x.toLocaleString('en-GB',{minimumFractionDigits:2,maximumFractionDigits:2})+' MB';}
function gbp(x){return '£'+x.toLocaleString('en-GB',{minimumFractionDigits:2,maximumFractionDigits:2});}
function hrs(x){return x.toLocaleString('en-GB',{minimumFractionDigits:2,maximumFractionDigits:2})+' h';}
function calc(){var V=v('cV'),E=v('cE'),P=v('cP'),S=Math.min(v('cS'),100)/100,M=v('cM'),R=v('cR'),N=V*E;
 var aMB=N*CLIP,bMB=N*REC+N*S*CLIP,h=N*S*M/60,rc=h*R,aT=aMB*P+rc,bT=bMB*P+rc;
 $('oAmb').textContent=mb(aMB);$('oBmb').textContent=mb(bMB);$('oAdc').textContent=gbp(aMB*P);$('oBdc').textContent=gbp(bMB*P);
 $('oAh').textContent=hrs(h);$('oBh').textContent=hrs(h);$('oArc').textContent=gbp(rc);$('oBrc').textContent=gbp(rc);
 $('oAt').textContent=gbp(aT);$('oBt').textContent=gbp(bT);$('oA30').textContent=gbp(aT*30);$('oB30').textContent=gbp(bT*30);
 var d=aT-bT;$('oDiff').textContent='With these example inputs, sending event records costs '+gbp(Math.abs(d))+' per day '+(d>=0?'less':'more')+
  ' than sending every clip ('+gbp(Math.abs(d*30))+' per 30 days). This is arithmetic on your inputs, not a measured saving.';}
['cV','cE','cP','cS','cM','cR'].forEach(function(i){$(i).addEventListener('input',calc);});calc();fromHash();
})();
"""


def pyplot():
    """matplotlib with the site's font and thin rules"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("regular", "semibold"):
        font_manager.fontManager.addfont(os.path.join(ROOT, "website", "src", "plotfont", f"hanken-site-{f}.ttf"))
    plt.rcParams.update({"font.family": "Hanken Site Regular", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.linewidth": .8, "grid.color": RULE, "grid.linewidth": .8, "legend.frameon": False, "axes.titlelocation": "left", "axes.titlepad": 12, "axes.axisbelow": True})
    return plt


def plots():
    """Reliability and review plots with readable text, in a wide (laptop) and a tall (phone) layout.
    Reliability bins come from calibration_routing_int8.json. The review curve comes from the saved matches
    (results/trust/matches_int8_*.parquet, made by python -m haulsight.trust.calibration) and must give exactly the
    5%, 10% and 20% values stored in the JSON, or nothing is drawn."""
    plt = pyplot()
    from haulsight.trust.metrics import caught_at, routing_curve
    cal = load(CAL); col = {"seen_test": KNOWN, "unseen_test": NEW}
    name = {"seen_test": "Seen cameras", "unseen_test": "Unseen cameras"}
    curves = {}
    for s in ("seen_test", "unseen_test"):
        m = pd.read_parquet(os.path.join(ROOT, f"results/trust/matches_int8_{s}.parquet"))
        k = m[m.kept]; err = (k.outcome != "tp").to_numpy(); score = 1 - k.conf.to_numpy()
        for f in ("5%", "10%", "20%"):
            got = caught_at(score, err, int(f[:-1]) / 100, 0)
            want = cal["splits"][s]["detection_routing"]["at"][f]["caught"]
            assert abs(got - want) < 1e-12, (s, f, got, want)
        assert int(err.sum()) == cal["splits"][s]["detection_routing"]["errors"]
        x, y = routing_curve(score, err, 0); curves[s] = (x, y, len(err), int(err.sum()))
    for layout, (rows, cols, size, fs) in {"wide": (1, 2, (13, 5.4), 14), "tall": (2, 1, (6.4, 15), 21)}.items():
        plt.rcParams.update({"font.size": fs, "axes.titlesize": fs + 1, "axes.labelsize": fs, "xtick.labelsize": fs - 1,
                             "ytick.labelsize": fs - 1, "legend.fontsize": fs - 2})
        under = {"loc": "upper left", "bbox_to_anchor": (-0.05, -0.2), "borderaxespad": 0}  # below the chart, so that it never covers a bar
        # review curve
        fig, axs = plt.subplots(rows, cols, figsize=size)
        for ax, s in zip(axs, ("seen_test", "unseen_test")):
            x, y, n, e = curves[s]; xs = np.linspace(0, 1, 201)
            ax.plot(x * 100, y * 100, color=col[s], lw=2.5, label="Least confident first")
            ax.plot(xs * 100, np.minimum(xs * n / max(e, 1), 1) * 100, ":", color=SOFT, lw=2, label="Best possible")
            ax.plot([0, 100], [0, 100], "--", color=INK, lw=1.2, label="Random review")
            ax.set_title(name[s], color=col[s], fontfamily="Hanken Site SemiBold"); ax.set(xlabel="% of detections reviewed", ylabel="% of errors caught", xlim=(0, 100), ylim=(0, 100))
            ax.grid(); ax.legend(**(under if layout == "tall" else {"loc": "lower right"})); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(DOCS, "img", f"routing_{layout}.png"), dpi=100, metadata={"Software": None}); plt.close(fig)
        # reliability
        fig, axs = plt.subplots(rows, cols, figsize=size)
        for ax, s in zip(axs, ("seen_test", "unseen_test")):
            sp = cal["splits"][s]
            for key, kind in (("reliability_after", "bar"), ("reliability_before", "line")):
                r = [row for row in sp[key] if row[2]]
                mids = [(row[0] + row[1]) / 2 for row in r]; acc = [row[4] for row in r]
                if kind == "bar":
                    ax.bar(mids, acc, width=1 / 15 * 0.9, color=col[s], label="After rescaling")
                else:
                    ax.plot(mids, acc, "o-", color=INK, lw=1.6, ms=5, label="Before rescaling")
            ax.plot([0, 1], [0, 1], "--", color=SOFT, lw=1.2, label="Perfect")
            ax.set_title(f"{name[s]}: ECE {fmt(sp['ece_before'], 'f3')} to {fmt(sp['ece_after'], 'f3')}", color=col[s], fontfamily="Hanken Site SemiBold")
            ax.set(xlabel="Confidence", ylabel="Share correct", xlim=(0, 1), ylim=(0, 1))
            ax.grid(); ax.legend(**(under if layout == "tall" else {"loc": "upper left"})); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(DOCS, "img", f"reliability_{layout}.png"), dpi=100, metadata={"Software": None}); plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def preview():
    """Sharing image, 1200 x 630: the name, what it does, and the approved deck still with its credit."""
    plt = pyplot()
    img = plt.imread(os.path.join(ROOT, "website", "src", "media", "deck.jpg"))
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="white")
    fig.text(0.04, 0.835, "HaulSight", fontsize=26, color=INK, fontfamily="Hanken Site SemiBold")
    fig.text(0.04, 0.70, "Finds and names the fish\nin recorded deck video", fontsize=34, color=INK, va="top", linespacing=1.15)
    fig.text(0.04, 0.32, "It asks a person about\nthe ones it isn’t sure of.", fontsize=20, color=SOFT, va="top", linespacing=1.35)
    fig.text(0.04, 0.07, "Proof of concept. Fishnet images, CC BY-SA 4.0; people blurred.", fontsize=13, color=SOFT)
    ax = fig.add_axes([0.52, 0.19, 0.44, 0.70]); h, w = img.shape[:2]; side = int(h * 0.44 * 1200 / (0.70 * 630))
    x = min(w - side, int(w * 0.36)); ax.imshow(img[:, x:x + side]); ax.axis("off")
    clip = json.load(open(os.path.join(ROOT, "website", "src", "media", "open", "opening.json"))); name, colour, x1, y1, x2, y2 = clip["box"][clip["still"]]  # the model's own box on this frame
    ax.add_patch(plt.Rectangle((x1 - x, y1), x2 - x1, y2 - y1, fill=False, ec=colour, lw=2.5))
    ax.text(x1 - x + 7, y1 - 12, name, fontsize=13, color="#10151a", fontfamily="Hanken Site SemiBold", bbox={"fc": colour, "ec": colour, "pad": 4})
    fig.savefig(os.path.join(DOCS, "img", "preview.png"), dpi=100, facecolor="white", metadata={"Software": None})
    plt.close(fig); plt.rcParams.update(plt.rcParamsDefault)


def build():
    # the four header results must match the figures agreed for the page; the files win if they ever disagree
    expected = {(ACC, ("metrics", "fp32_pt/seen_test", "mAP50"), "f3"): "0.518", (ACC, ("metrics", "fp32_pt/unseen_test", "mAP50"), "f3"): "0.348",
                (EB, ("models", "int8", "fish_rates", "seen_test", "rates", "wrong_species_per_100_labelled_fish", "value"), "f1"): "11.6",
                (EB, ("models", "int8", "fish_rates", "unseen_test", "rates", "wrong_species_per_100_labelled_fish", "value"), "f1"): "21.8",
                (CAL, ("splits", "seen_test", "detection_routing", "at", "10%", "caught"), "pct1"): "28.5%",
                (CAL, ("splits", "unseen_test", "detection_routing", "at", "10%", "caught"), "pct1"): "21.3%",
                (ACC, ("size_mb", "fp32_openvino"), "f1"): "10.0", (ACC, ("size_mb", "int8_openvino"), "f1"): "3.3"}
    for (f, k, ff), want in expected.items():
        got = fmt(lookup(f, list(k)), ff)
        print(("ok      " if got == want else "DIFFERS ") + f"{f} › {' › '.join(k)}: file {got}, brief {want}")

    commit = git("rev-parse", "--short=12", "HEAD")
    tabs = [("demo", "Demo", demo()), ("results", "Results", results()), ("business", "Business case", business()),
            ("compute", "Compute", compute()), ("limits", "Limitations", limitations())]
    nav = "".join(f'<button role="tab" id="t-{i}" aria-controls="tab-{i}" aria-selected="{str(n == 0).lower()}" tabindex="{0 if n == 0 else -1}">{lab}</button>'
                  for n, (i, lab, _) in enumerate(tabs))
    panels = "".join(f'<section role="tabpanel" id="tab-{i}" aria-labelledby="t-{i}" class="{"on" if n == 0 else ""}">{body}</section>'
                     for n, (i, _, body) in enumerate(tabs))
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>{TITLE}</title>
<meta name="description" content="{html.escape(DESCRIPTION)}">
<meta property="og:type" content="website">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{html.escape(DESCRIPTION)}">
<meta property="og:url" content="{SITE}results.html">
<meta property="og:image" content="{SITE}img/preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A recorded deck picture with a box around an albacore tuna">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="data:,">
<style>{CSS}</style>
</head>
<body>
<a class="skip" href="#content">Skip to the results</a>
<div class="top"><div class="wrap"><a class="brand" href="index.html">HaulSight</a><nav aria-label="Site"><a href="index.html">Main site</a><a href="trust_report.html">Trust Report</a><a href="trust_report.pdf">Report PDF</a><a href="{REPO}">GitHub</a></nav></div></div>
<main class="wrap" id="content">
<header class="intro">
 <h1>Every test result, and where it came from</h1>
 <p class="by">The technical detail behind HaulSight, which finds and names fish in fishing-boat camera images. Each underlined number is read from a results file. Tap or hover a number to see which one.</p>
 {kpis()}
</header>
<nav class="tabs" role="tablist" aria-label="Dashboard sections">{nav}</nav>
{panels}
</main>
<footer class="foot"><div class="wrap">
 <p>{AUTHOR}. Data: the Fishnet dataset, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. The boxes, the timeline and the plots
 are derived from it and shared under the same licence. The deck footage on the Demo tab shows Fishnet images with people blurred.</p>
 <p>Built from saved results files at commit <code>{commit}</code> by <code>python -m haulsight.dashboard</code>. Code: AGPL-3.0.</p>
</div></footer>
<script>{JS}</script>
</body>
</html>
"""
    visible = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", page, flags=re.S)
    for b in BANNED:
        hits = re.findall(b, visible + JS, flags=re.I)
        assert not hits, f"banned word on the page: {hits}"
    os.makedirs(os.path.join(DOCS, "img"), exist_ok=True)
    for p in PLOTS:
        shutil.copyfile(os.path.join(ROOT, p), os.path.join(DOCS, "img", os.path.basename(p)))
    for p in REPORT:
        raw = open(os.path.join(ROOT, p), "rb").read()
        open(os.path.join(DOCS, os.path.basename(p)), "wb").write(raw.replace(b'href="../docs/', b'href="') if p.endswith(".html") else raw)
    plots()
    preview()
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    out = os.path.join(DOCS, "results.html")
    open(out, "w", encoding="utf-8", newline="\n").write(page)
    print(out, f"{len(page) / 1e3:.0f} kB,", page.count('class="n'), "sourced numbers")


if __name__ == "__main__":
    build()
