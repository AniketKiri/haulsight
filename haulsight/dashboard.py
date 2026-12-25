"""HaulSight dashboard: one static page (docs/index.html) built from saved results files.

    python -m haulsight.dashboard

Every number on the page is read from a results file by its key path (num) or computed from such numbers (derived).
Each one is written as <span class="n" data-f=... data-k=... data-fmt=...>, so haulsight/dashboard_check.py can re-read
the file and confirm the text. Nothing is typed in by hand. The page needs no server: open docs/index.html directly or
serve the docs/ folder with GitHub Pages.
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
TITLE = "HaulSight dashboard: catch recognition on fishing-boat camera images"
DESCRIPTION = ("Measured results for HaulSight, a small model that finds and names fish in public fishing-boat camera images: "
               "accuracy on seen and unseen cameras, review of uncertain detections, a cost calculator and the limitations.")
FISH = ["Albacore", "Yellowfin tuna", "Bigeye tuna", "Mahi mahi", "Opah", "OTHER"]
BANNED = [r"real[- ]?time", r"\blive\b", r"edge[- ]deployed", r"raspberry", r"succorfish", r"aquawatch", r"jetson"]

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
SUM = "results/event/summary.json"
EVT = "results/event/event.json"
BOX = "results/event/boxes.csv"
PLOTS = []  # plots are redrawn by plots() with larger text
# real camera footage: only files already public on main, made by make_showcase.py (crew blurred by labels, a second detector and by hand)
FOOTAGE = ["results/showcase/clip.gif", "results/showcase/clip_frames.jpg"]
REPORT = ["reports/trust_report.html", "reports/trust_report.pdf"]  # copied as they are into docs/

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
    if op == "diff_f3":
        return f"{vals[0] - vals[1]:.3f}"
    if op == "diff_below_0.0001":
        assert abs(vals[0] - vals[1]) < 0.0001
        return "less than 0.0001"
    if op == "range_f1":
        return f"{min(vals[0]):.1f} to {max(vals[0]):.1f}"
    if op == "range_f2x":
        return f"{min(vals[0]):.2f}× to {max(vals[0]):.2f}×"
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
    lat = lambda m: [BASE, ["latency", m, "median_ms_1_thread"]]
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
  <div class="c">and {der("speedup_about", [lat("fp32_openvino"), lat("int8_openvino")])} faster on one laptop CPU thread (OpenVINO, median of {num(BASE, ["latency", "int8_openvino", "repeats"], "raw")} runs).</div></div>
</div>"""


def demo():
    b = load(BOX)
    rows = [[int(r.frame), float(r.t_seconds), None if pd.isna(r.track) else int(r.track), r.label, float(r.confidence),
             int(r.x1), int(r.y1), int(r.x2), int(r.y2)] for r in b.itertuples()]
    ev_text = open(os.path.join(ROOT, EVT), encoding="utf-8").read()
    data = {"boxes_csv": BOX, "event_json": EVT, "rows": rows, "event": json.loads(ev_text)}
    hw = [EVT, ["haul_window_s"]]
    rev = load(EVT)["items_for_review"]
    rev_html = "".join(
        f"""<li><b>Track {num(EVT, ["items_for_review", i, "track"], "raw")}</b>, most often called {html.escape(r["label"])}:
mean confidence {num(EVT, ["items_for_review", i, "mean_conf"], "f2")}, same species in {num(EVT, ["items_for_review", i, "label_agreement"], "pct0")}
of its frames. Reason: {html.escape("; ".join(r["why"]))}.</li>""" for i, r in enumerate(rev))
    return f"""
<p class="tag-sim">Recorded replay. Sensor data is simulated.</p>
<div class="panel footage">
 <div class="panel-head"><span>Real deck footage, camera not seen in training</span><span>recorded</span></div>
 <picture>
  <source srcset="img/clip_frames.jpg" media="(prefers-reduced-motion: reduce)">
  <img src="img/clip.gif" alt="Recorded deck footage from a fishing boat: the compressed model boxes an Albacore tuna on the deck with its confidence in each frame; areas where crew stood are blurred" width="640" height="402">
 </picture>
 <p class="fine">Real Fishnet frames from a camera that was not used in training. The boxes and confidences were drawn by the
 compressed (INT8) model at the time the clip was made (<code>make_showcase.py</code>). Crew areas were blurred by labels, a second detector
 and by hand, and every frame was checked. Fishnet images, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>; people blurred.
 With reduced motion turned on, three still frames are shown instead.</p>
</div>
<h3 class="dh">The event record, step by step</h3>
<p class="note-priv">The review list and event record below come from a different recorded clip. Its footage is not shown,
for crew privacy: this part shows only the model's boxes on a plain background.</p>
<div class="demo-grid">
 <div class="panel">
  <div class="panel-head"><span>What the model saw, frame by frame</span><span id="dTime">&nbsp;</span></div>
  <div class="stage"><svg id="dSvg" viewBox="0 0 1280 560" role="img" aria-label="Detection boxes for the current frame of the recorded replay"></svg></div>
  <div class="dctl">
   <button class="btn primary" id="dPlay" type="button">Play</button>
   <label class="sr" for="dSlider">Frame</label><input type="range" id="dSlider" min="0" value="0">
   <span class="mono" id="dFrame"></span>
  </div>
  <div class="legend"><span><i class="sw review"></i>sent to human review</span><span><i class="sw fish"></i>fish detection</span><span><i class="sw person"></i>person, blurred in the pipeline</span></div>
  <p class="fine">Boxes as the INT8 model output them. Detections from <code>{BOX}</code>; the simulated haul signal opens the window from {num(EVT, hw[1] + [0], "f1")} s to
  {num(EVT, hw[1] + [1], "f1")} s, and {num(SUM, ["frames_processed"], "raw")} of {num(SUM, ["frames_total"], "raw")} frames were processed. On a narrow screen each box shows only its track number; the list gives the species and confidence.</p>
 </div>
 <div class="side">
  <div class="panel">
   <div class="panel-head"><span>Detections in this frame</span><span>confidence</span></div>
   <ul class="dets" id="dList"></ul>
  </div>
  <div class="panel">
   <div class="panel-head"><span>Species called, per track</span><span>each cell is a frame</span></div>
   <div id="dTracks" class="tracks"></div>
  </div>
 </div>
</div>
<div class="grid2">
 <div class="panel pad">
  <h3>Which items go to a person</h3>
  <ul class="plain">{rev_html}</ul>
  <p class="fine">The replay uses the event pipeline's own rule: a whole track is flagged when its mean confidence is low or its
  species changes between frames. That is a different test from the one behind the review result in the header, which ranks
  single detections in the test images.</p>
 </div>
 <div class="panel pad">
  <h3>The event record</h3>
  <p class="fine">This file is what would be sent instead of the clip: {num(SUM, ["event_record_kb"], "f2", "calc-rec")} KB, against
  {num(SUM, ["video_size_mb"], "f2", "calc-clip")} MB for the clip it summarises. The catch counts in it have not been checked against a true count.</p>
  <pre class="record" id="dRecord">{html.escape(ev_text)}</pre>
 </div>
</div>
<script type="application/json" id="demo-data">{json.dumps(data).replace("</", "<\\/")}</script>"""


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
 <h3>Where it fails</h3>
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
 <h3>Does it know when it is wrong?</h3>
 <p>Expected calibration error (the average gap between confidence and how often a detection is right; 0 is perfect) falls
 from {num(CAL, ["splits", "seen_test", "ece_before"])} to {num(CAL, ["splits", "seen_test", "ece_after"])} on seen cameras and from
 {num(CAL, ["splits", "unseen_test", "ece_before"])} to {num(CAL, ["splits", "unseen_test", "ece_after"])} on unseen cameras after one rescaling
 factor fitted on validation images (temperature {num(CAL, ["temperature"])}). The rescaling does not change which detections go to review.</p>
 <figure class="plot"><picture><source srcset="img/reliability_tall.png" media="(max-width: 700px)">
  <img src="img/reliability_wide.png" alt="Reliability: share of detections that are correct against confidence, before and after rescaling, seen and unseen cameras" loading="lazy"></picture>
  <figcaption>Is the confidence honest? Bars after rescaling, line before; the dashed line is perfect. Compressed model. Drawn from results/trust/calibration_routing_int8.json.</figcaption></figure>
 <figure class="plot"><picture><source srcset="img/routing_tall.png" media="(max-width: 700px)">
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
 <h3>By fish species</h3>
 <p>mAP50 for each fish species, compressed model; the thin band is the camera-level 95% interval. For fish species, only the
 Yellowfin tuna drop is clear. The drop for people is also clear (crew are a class the model detects for blurring). For the
 other fish species the drop is uncertain, and Opah has too few boxes on unseen cameras to score. A species is low support
 when either test set has fewer than {num(SPJ, ["low_support_below"], "raw")} boxes.</p>
 <details><summary>Species details: mAP50 for each fish species, with intervals</summary>
 <div class="chart">{species_chart()}</div>
 </details>
</div>

<div class="panel pad">
 <h3>Adapting to new cameras</h3>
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
 <h3>Sending every clip, or sending event records</h3>
 <p>An example calculator, not a forecast. Change every input to your own figures. The only measured values are the sizes from
 the recorded replay: a clip of {num(SUM, ["video_size_mb"], "f2")} MB and an event record of {num(SUM, ["event_record_kb"], "f2")} KB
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
    lat = lambda m: num(BASE, ["latency", m, "median_ms_1_thread"], "f1")
    rng = lambda m: der("range_f1", [[BASE, ["latency", m, "runs_ms"]]])
    d = load(DOCK)
    return f"""
<div class="panel pad">
 <h3>Time per image</h3>
 <p>All runs at {num(DOCK, ["settings", "input"], "raw")} px on one thread. "Model time" is inference only; the whole step adds decode, resize and the confidence
 filter, but not reading the file or drawing boxes.</p>
 <div class="tw"><table><thead><tr><th>Where</th><th>Model</th><th class="r">Model time, median</th><th class="r">Whole step, median</th><th class="r">Whole step, slowest 5%</th><th class="r">Peak memory</th></tr></thead><tbody>
 <tr><td>Laptop CPU, 1 thread<br><span class="fine">{num(DOCK, ["machine", "cpu"], "str")}</span></td><td>Original (FP32)</td><td class="r">{lat("fp32_openvino")} ms<br><span class="ci">{rng("fp32_openvino")} ms</span></td><td class="r na">not recorded</td><td class="r na">not recorded</td><td class="r na">not reported</td></tr>
 <tr><td>Laptop CPU, 1 thread</td><td>Compressed (INT8)</td><td class="r">{lat("int8_openvino")} ms<br><span class="ci">{rng("int8_openvino")} ms</span></td><td class="r na">not recorded</td><td class="r na">not recorded</td><td class="r na">not reported</td></tr>
 <tr><td>Emulated 1 CPU / 1 GB<br><span class="fine">Docker on the same laptop, no network</span></td><td>Compressed (INT8)</td><td class="r">{num(DOCK, ["median", "model_ms"], "f1")} ms<br><span class="ci">{num(DOCK, ["min_model_ms"], "f1")} to {num(DOCK, ["max_model_ms"], "f1")} ms</span></td><td class="r">{num(DOCK, ["median", "whole_ms"], "f1")} ms</td><td class="r">{num(DOCK, ["median", "p95_ms"], "f1")} ms</td><td class="r">{num(DOCK, ["peak_mb"], "f0")} MB<br><span class="ci">whole process</span></td></tr>
 <tr class="nm"><td>ARM cloud CPU</td><td>Compressed (INT8)</td><td class="r" colspan="4">not measured yet</td></tr>
 </tbody></table></div>
 <p>Laptop rows: median of {num(BASE, ["latency", "int8_openvino", "repeats"], "raw")} runs of {num(BASE, ["latency", "int8_openvino", "images"], "raw")} images; the small grey range is fastest to slowest run. The compressed model is
 {der("speedup_about", [[BASE, ["latency", "fp32_openvino", "median_ms_1_thread"]], [BASE, ["latency", "int8_openvino", "median_ms_1_thread"]]])} faster.
 A separate check with {num(SPD, ["repeats"], "raw")} interleaved repeats gave {num(SPD, ["median_ms", "fp32"], "f1")} and {num(SPD, ["median_ms", "int8"], "f1")} ms
 ({num(SPD, ["speedup_of_medians"], "f2")}×; single pairs {der("range_f2x", [[SPD, ["speedup_per_paired_run"]]])}).</p>
 <p class="fine">The emulated row limits the laptop in software ({num(DOCK, ["settings", "limits"], "str")}); the processor is still the
 laptop's, so it says nothing about speed on a small device. It was measured with a different script from the laptop rows, so the
 two are not a like-for-like comparison. How many camera streams one computer can handle has not been measured.</p>
</div>"""


def limitations():
    pv = lambda s: num(PRIV, ["models", "int8", s, "not_blurred_at_all", "value"], "pct1")
    return f"""
<div class="panel pad">
 <ul class="lim">
  <li><b>Public data only.</b> Everything uses the public Fishnet images (CC BY-SA 4.0). There is no vessel partner and no private footage.</li>
  <li><b>Sensor data is simulated.</b> The haul signal in the replay is simulated, not recorded.</li>
  <li><b>Emulated limits.</b> The 1 CPU / 1 GB figures limit a laptop in software; they are not measurements on a small device.</li>
  <li><b>Counting is not validated.</b> No fish counts were checked against a true count.</li>
  <li><b>Review cannot catch missed fish.</b> Review by confidence only sees fish the model detected.</li>
  <li><b>Crew privacy.</b> Crew blurring uses this detector: in single test frames about 1 in 5 labelled people would get no blur
  ({pv("seen_test")} seen, {pv("unseen_test")} unseen cameras, INT8); public images were also blurred by labels, a second detector and by hand.
  Do not use the automatic blur without a human check.</li>
  <li><b>Few cameras.</b> {num(SPJ, ["models", "int8", "n_cameras", "seen_test"], "raw")} seen and {num(SPJ, ["models", "int8", "n_cameras", "unseen_test"], "raw")} unseen test cameras, so intervals are wide and several species have few boxes.</li>
  <li><b>Unseen cameras, same dataset.</b> Unseen cameras are cameras left out of training from the same public dataset; other boats, gear or light may do worse.</li>
  <li><b>Not comparable with Fishnet's published numbers.</b> Those are COCO-style AP; this page uses mAP50.</li>
 </ul>
</div>"""


CSS = """
:root{--bg:#f6f4ef;--panel:#fff;--panel2:#eef2ef;--line:#d2dcd6;--ink:#1c2f42;--muted:#40576c;--faint:#4a5f73;
--primary:#145c57;--seen:#145c57;--unseen:#a84e39;--amber:#7a5520;--amber-bg:#f3ecdc;--sand-bg:#faf6ec;
--mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Consolas,monospace;--sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
--disp:"Archivo",system-ui,-apple-system,"Segoe UI",sans-serif;--shadow:0 8px 28px rgba(28,47,66,.06)}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;color:var(--ink);font-family:var(--sans);line-height:1.6;font-variant-numeric:lining-nums tabular-nums;
background:radial-gradient(900px 480px at 90% -10%,rgba(219,231,226,.55),transparent 62%),linear-gradient(180deg,#f6f4ef,#eff2ef)}
.wrap{max-width:1180px;margin:0 auto;padding:0 18px}
a{color:var(--primary)}
header{padding:30px 0 10px}
.eyebrow{font:600 13px/1.4 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--primary)}
h1{font:800 clamp(24px,3.6vw,36px)/1.2 var(--disp);margin:8px 0 10px;max-width:880px;letter-spacing:-.01em}
.by{color:var(--faint);font-size:14px;margin:0 0 6px}
.toplinks{font-size:16px;font-weight:600;margin:0 0 18px;color:var(--ink)}.toplinks a{color:var(--primary);display:inline-block;padding:8px 2px;min-height:44px;line-height:28px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:0 0 18px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 14px 12px;box-shadow:var(--shadow)}
.kpi .k{font:600 13px/1.35 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kpi .v{font:800 22px/1.25 var(--disp);margin:6px 0;white-space:nowrap;letter-spacing:-.01em}.kpi .v small{font:500 14px var(--sans);color:var(--faint)}
.kpi .c{font-size:14px;color:var(--muted);line-height:1.45}
.n{text-decoration:underline dotted rgba(28,47,66,.35);text-underline-offset:3px;cursor:pointer}
#srcTip{position:absolute;z-index:50;max-width:min(360px,calc(100vw - 24px));background:var(--ink);color:#fff;font:500 14px/1.4 var(--mono);padding:8px 10px;border-radius:8px;box-shadow:var(--shadow);overflow-wrap:anywhere}#srcTip[hidden]{display:none}
.tabs{display:flex;gap:4px;overflow-x:auto;border-bottom:1px solid var(--line);margin:8px 0 18px;scrollbar-width:none}
.tabs button{font:600 14px var(--sans);color:var(--muted);background:none;border:0;border-bottom:3px solid transparent;padding:12px 14px;cursor:pointer;white-space:nowrap;min-height:44px}
.tabs button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--primary)}
@media(max-width:600px){.tabs{flex-wrap:wrap;overflow-x:visible}.tabs button{padding:10px 10px}}
.tabs button:focus-visible,.btn:focus-visible,input:focus-visible{outline:2px solid var(--primary);outline-offset:2px}
[role=tabpanel]{display:none;padding-bottom:28px}[role=tabpanel].on{display:block}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);margin:0 0 14px;overflow:hidden}
.panel.pad{padding:16px 18px}
.panel-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 8px;font:600 14px var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.04em;padding:10px 14px;border-bottom:1px solid var(--line);background:var(--panel2)}
h3{font:700 18px/1.3 var(--disp);margin:0 0 8px}h4{margin:14px 0 4px;font-size:15px}
body{font-size:16px}p{margin:0 0 10px}.fine{font-size:14px;color:var(--faint)}
.tag-sim{display:inline-block;font:600 14px var(--mono);background:var(--amber-bg);color:var(--amber);border:1px solid #e3d3b0;border-radius:8px;padding:6px 10px;margin:0 0 12px}
.demo-grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:14px}
.footage img{display:block;width:100%;max-width:900px;height:auto;margin:0 auto;background:#1c2f42}
.footage .fine{padding:10px 14px}
.dh{margin:18px 0 4px}
.note-priv{font-size:14px;color:var(--ink);background:var(--panel2);border-left:3px solid var(--faint);padding:8px 12px;border-radius:0 8px 8px 0}
.stage{background:#f4f1ea;border-bottom:1px solid var(--line)}
.stage svg{display:block;width:100%;height:auto}
.dctl{display:flex;align-items:center;gap:10px;padding:10px 14px}.dctl input{flex:1;min-width:0;accent-color:var(--primary)}
.mono{font-family:var(--mono);font-size:14px;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;padding:0 14px 6px;font-size:14px;color:var(--muted)}
.sw{display:inline-block;width:14px;height:10px;margin-right:6px;vertical-align:middle;border:2px solid}
.sw.review{border-color:var(--amber);border-style:dashed}.sw.fish{border-color:var(--primary)}.sw.person{background:#cfcfcf;border-color:#cfcfcf}
.panel .fine{padding:0 14px 10px}.panel.pad .fine{padding:0}
.btn{font:600 14px var(--sans);border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:8px;padding:9px 14px;min-height:44px;cursor:pointer}
.btn.primary{background:var(--primary);border-color:var(--primary);color:#fff}
.dets{list-style:none;margin:0;padding:6px 0;min-height:150px}
.dets li{display:flex;justify-content:space-between;gap:10px;padding:6px 14px;font-size:14px;border-bottom:1px solid #eef1ef}
.dets li .rv{font:600 14px var(--sans);color:var(--amber);background:var(--amber-bg);border-radius:6px;padding:1px 6px;margin-left:6px}
.dets .cf{font-family:var(--mono)}
.tracks{padding:10px 14px;font-size:14px}.trow{display:flex;align-items:center;gap:8px;margin:0 0 6px}
.trow .tl{width:64px;flex:none;color:var(--muted)}.cells{display:flex;flex:1;gap:1px;min-width:0}
.cells i{flex:1;height:16px;border-radius:2px;background:#e8ece9}.cells i.cur{outline:2px solid var(--ink);outline-offset:-1px}
.tkey{display:flex;flex-wrap:wrap;gap:4px 12px;margin-top:8px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
ul.plain{padding-left:22px;margin:0 0 10px}.panel.pad ul.plain.fine{padding-left:22px}ul.plain li{margin:0 0 6px}
.record{font:14px/1.5 var(--mono);background:var(--slate,#1c2f42);color:#e6eef0;border-radius:8px;padding:12px;overflow:auto;max-height:360px;margin:0;white-space:pre}
.tw{overflow-x:auto;margin:0 0 10px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 9px;border-bottom:1px solid #e6ebe8;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--muted);background:var(--panel2)}.r{text-align:right}
.ci{color:var(--faint);font-size:14px}.na{color:var(--faint);font-style:italic}
tr.nm td{background:var(--sand-bg);color:var(--amber);font-weight:600}
.finding{font-weight:600;background:#eef5f3;border-left:3px solid var(--primary);padding:8px 12px;border-radius:0 8px 8px 0}
.warnbox{background:var(--amber-bg);border:1px solid #e3d3b0;border-radius:8px;padding:10px 12px;color:#5b3f17;font-weight:600}
.chart{display:grid;grid-template-columns:1fr 1fr;gap:10px 22px;margin:10px 0}
.sp{padding:8px 0;border-top:1px solid #eef1ef}
.sph{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;margin-bottom:4px}
.tagv{font:600 14px var(--sans);border-radius:6px;padding:1px 7px}.tagv.ok{background:#e2efe9;color:#1e5a45}.tagv.unc{background:#eef0f2;color:#3e4d5c}.tagv.na{background:var(--amber-bg);color:var(--amber)}
.bar{display:grid;grid-template-columns:58px 1fr auto;align-items:center;gap:8px;font-size:14px;margin:4px 0}
.bl{color:var(--muted)}.track{position:relative;height:14px;background:#eef1ef;border-radius:3px}
.fill{position:absolute;left:0;top:0;bottom:0;border-radius:3px}.fill.seen{background:var(--seen)}.fill.unseen{background:var(--unseen)}
.whisk{position:absolute;top:6px;height:2px;background:rgba(28,47,66,.75)}
.whisk:before,.whisk:after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:rgba(28,47,66,.75)}.whisk:before{left:0}.whisk:after{right:0}
.bv{font-family:var(--mono);font-size:14px;white-space:nowrap}
.plot{margin:12px 0 16px}.plot img{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}
figcaption{font-size:14px;color:var(--faint);margin-top:6px}
details{margin:12px 0;border:1px solid var(--line);border-radius:8px;padding:0 12px;background:#fbfcfb}
summary{cursor:pointer;font-weight:600;padding:10px 0;min-height:44px;display:flex;align-items:center;gap:10px;color:var(--primary);list-style:none}summary::-webkit-details-marker{display:none}summary::before{content:'';flex:none;width:8px;height:8px;border-right:2px solid currentColor;border-bottom:2px solid currentColor;transform:rotate(-45deg);transition:transform .15s;margin-left:2px}details[open]>summary::before{transform:rotate(45deg)}@media (prefers-reduced-motion:reduce){summary::before{transition:none}}
details[open]{padding-bottom:10px}summary:focus-visible{outline:2px solid var(--primary);outline-offset:2px}
.unsure{border-left:4px solid #8a9aa8}
.calc{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:40px;margin:16px 0 20px;align-items:start}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 16px}.fld{min-width:0}
.fld label{display:block;font-weight:600;font-size:14px;margin-bottom:4px}
.inp{display:flex;align-items:center;border:1px solid var(--line);border-radius:8px;background:#fff}
.inp input{flex:1;min-width:0;border:0;background:none;font:500 16px var(--mono);padding:9px 10px;min-height:44px;border-radius:8px}
.inp .u{font-size:14px;color:var(--faint);padding-right:10px;white-space:nowrap}
.ex{display:block;font:600 14px var(--sans);color:var(--amber);margin-top:3px}
.ctab td{font-family:var(--mono);font-size:14px}.ctab td:first-child{font-family:var(--sans)}
tr.tot td{font-weight:700;border-top:2px solid var(--line)}
.diff{font-size:14px;color:var(--muted)}
ul.lim{margin:0;padding-left:18px}ul.lim li{margin:0 0 10px}
footer{border-top:1px solid var(--line);padding:18px 0 30px;font-size:14px;color:var(--faint)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
code{font-family:var(--mono);font-size:1em}
@media (max-width:1100px){.calc{grid-template-columns:1fr;gap:24px}}
@media (max-width:900px){.kpis{grid-template-columns:1fr 1fr}.demo-grid,.grid2,.chart{grid-template-columns:1fr}}
@media (max-width:520px){.kpis{grid-template-columns:1fr}.fields{grid-template-columns:minmax(0,1fr)}.kpi .v{font-size:22px;white-space:normal}.wrap{padding:0 14px}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
"""

JS = r"""
(function(){"use strict";
var $=function(i){return document.getElementById(i)};
/* tabs */
var tabs=[].slice.call(document.querySelectorAll('[role=tab]'));
function show(id,focus){tabs.forEach(function(t){var on=t.getAttribute('aria-controls')===id;t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1;
 $(t.getAttribute('aria-controls')).classList.toggle('on',on);if(on&&focus)t.focus();});
 if(history.replaceState)history.replaceState(null,'','#'+id.replace('tab-',''));if(id!=='tab-demo')stop();else window.dispatchEvent(new Event('resize'));}
tabs.forEach(function(t,i){t.addEventListener('click',function(){show(t.getAttribute('aria-controls'))});
 t.addEventListener('keydown',function(e){var k=e.key,j=k==='ArrowRight'?i+1:k==='ArrowLeft'?i-1:k==='Home'?0:k==='End'?tabs.length-1:null;
  if(j===null)return;e.preventDefault();j=(j+tabs.length)%tabs.length;show(tabs[j].getAttribute('aria-controls'),true);});});
function fromHash(){var h=location.hash.replace('#','');if(h&&$('tab-'+h))show('tab-'+h);}fromHash();window.addEventListener('hashchange',fromHash);
(function(){var tip=document.createElement('div');tip.id='srcTip';tip.hidden=true;tip.setAttribute('role','status');document.body.appendChild(tip);var cur=null;document.addEventListener('click',function(e){var n=e.target.closest&&e.target.closest('.n');if(!n||n===cur){tip.hidden=true;cur=null;return;}tip.textContent='Source: '+n.title;tip.hidden=false;cur=n;var r=n.getBoundingClientRect(),tw=tip.offsetWidth;var x=Math.max(12,Math.min(r.left+scrollX,scrollX+document.documentElement.clientWidth-tw-12));tip.style.left=x+'px';tip.style.top=(r.bottom+scrollY+6)+'px';});document.addEventListener('keydown',function(e){if(e.key==='Escape'){tip.hidden=true;cur=null;}});})();
/* demo: rows straight from results/event/boxes.csv, record from results/event/event.json */
var D=JSON.parse($('demo-data').textContent),rows=D.rows,frames=[],byF={};
rows.forEach(function(r){if(!byF[r[0]]){byF[r[0]]=[];frames.push(r[0]);}byF[r[0]].push(r);});
var review={};D.event.items_for_review.forEach(function(it){review[it.track]=it;});
var COL={"Albacore":"#145c57","Yellowfin tuna":"#8a6500","Bigeye tuna":"#7b4fa0","Mahi mahi":"#2f6fa3","Opah":"#a84e39","OTHER":"#555"};
var svg=$('dSvg'),sl=$('dSlider'),idx=0,timer=null,NS='http://www.w3.org/2000/svg';
sl.max=frames.length-1;
function el(n,a,t){var e=document.createElementNS(NS,n);for(var k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;return e;}
function fmt3(x){return String(x);}
var tracks=[];rows.forEach(function(r){if(r[2]!==null&&tracks.indexOf(r[2])<0)tracks.push(r[2]);});tracks.sort(function(a,b){return a-b});
var tw=$('dTracks');tracks.forEach(function(t){var row=document.createElement('div');row.className='trow';
 row.innerHTML='<span class="tl">Track '+t+'</span><span class="cells"></span>';var c=row.querySelector('.cells');
 frames.forEach(function(f){var i=document.createElement('i');var hit=byF[f].filter(function(r){return r[2]===t})[0];
  if(hit){i.style.background=COL[hit[3]]||'#666';i.title=hit[1]+' s: '+hit[3]+' '+hit[4];}c.appendChild(i);});tw.appendChild(row);});
var key=document.createElement('div');key.className='tkey';
Object.keys(COL).forEach(function(s){if(rows.some(function(r){return r[3]===s}))key.innerHTML+='<span><i class="sw" style="background:'+COL[s]+';border-color:'+COL[s]+'"></i>'+s+'</span>';});
key.innerHTML+='<span><i class="sw" style="background:#e8ece9;border-color:#e8ece9"></i>not detected</span>';tw.appendChild(key);
function hit(a,b){return a.x<b.x+b.w&&b.x<a.x+a.w&&a.y<b.y+b.h&&b.y<a.y+a.h;}
function draw(){var f=frames[idx],rs=byF[f];while(svg.firstChild)svg.removeChild(svg.firstChild);
 svg.appendChild(el('rect',{x:0,y:0,width:1280,height:560,fill:'#f4f1ea'}));
 var sc=1280/(svg.getBoundingClientRect().width||1280),FS=Math.max(30,Math.round(14*sc)),SHORT=sc>2,CW=FS*0.6,LH=FS+10,taken=[],people=[],fish=[];
 rs.forEach(function(r){var b={x:r[5],y:r[6],w:r[7]-r[5],h:r[8]-r[6],r:r};(r[3]==='person'?people:fish).push(b);});
 people.forEach(function(b){svg.appendChild(el('rect',{x:b.x,y:b.y,width:b.w,height:b.h,fill:'#cfcfcf',opacity:.85}));});
 fish.forEach(function(b){var rv=review[b.r[2]],c=rv?'#7a5520':(COL[b.r[3]]||'#555');
  svg.appendChild(el('rect',{x:b.x,y:b.y,width:b.w,height:b.h,fill:'none',stroke:c,'stroke-width':6,'stroke-dasharray':rv?'18 10':'none'}));});
 /* fish labels first: try above, below, inside top, inside bottom, then further away; never over a person area or another label */
 fish.forEach(function(b){var r=b.r,rv=review[r[2]],c=rv?'#7a5520':(COL[r[3]]||'#555');
  var lab=SHORT?'#'+r[2]:'#'+r[2]+' '+r[3]+' '+fmt3(r[4])+(rv?', review':''),w=lab.length*CW+16,cands=[];
  [b.y-LH-4,b.y+b.h+4,b.y+4,b.y+b.h-LH-4,b.y-2*LH-8,b.y+b.h+LH+8].forEach(function(yy){[b.x,b.x+b.w-w].forEach(function(xx){cands.push({x:Math.max(0,Math.min(1280-w,xx)),y:Math.max(0,Math.min(560-LH,yy)),w:w,h:LH});});});
  var block=taken.concat(people),pick=null;
  for(var i=0;i<cands.length&&!pick;i++){if(!block.some(function(o){return hit(cands[i],o)}))pick=cands[i];}
  var lead=false;
  if(!pick){var best=null,bd=1e9;for(var gy=0;gy<=560-LH;gy+=10)for(var gx=0;gx<=1280-w;gx+=20){var c2={x:gx,y:gy,w:w,h:LH};
    if(block.some(function(o){return hit(c2,o)})||fish.some(function(o){return hit(c2,o)}))continue;
    var d=Math.hypot(gx+w/2-(b.x+b.w/2),gy+LH/2-(b.y+b.h/2));if(d<bd){bd=d;best=c2;}}
   pick=best;lead=!!best;}
  pick=pick||cands[0];taken.push(pick);
  if(lead){var ly=pick.y>b.y+b.h?pick.y:(pick.y+LH<b.y?pick.y+LH:pick.y+LH/2);
   svg.appendChild(el('line',{x1:Math.max(b.x,Math.min(b.x+b.w,pick.x+pick.w/2)),y1:pick.y>b.y+b.h?b.y+b.h:(pick.y+LH<b.y?b.y:b.y+b.h/2),x2:pick.x+pick.w/2,y2:ly,stroke:c,'stroke-width':3}));}
  svg.appendChild(el('rect',{x:pick.x,y:pick.y,width:pick.w,height:pick.h,rx:6,fill:'#ffffff',stroke:c,'stroke-width':2,opacity:.96}));
  svg.appendChild(el('text',{x:pick.x+8,y:pick.y+FS+2,'font-size':FS,'font-weight':700,fill:c,'font-family':'Arial, sans-serif'},lab));});
 /* person labels last, only where they fit without covering a fish label */
 people.forEach(function(b){var t={x:b.x+8,y:b.y+8,w:6*CW+12,h:LH};if(t.w>b.w-8||taken.some(function(o){return hit(t,o)}))return;taken.push(t);
  svg.appendChild(el('text',{x:t.x+4,y:t.y+FS,'font-size':FS,fill:'#333','font-family':'Arial, sans-serif'},'person'));});
 $('dTime').textContent='t = '+rs[0][1].toFixed(1)+' s';$('dFrame').textContent='frame '+f;sl.value=idx;
 var ul=$('dList');ul.innerHTML='';rs.slice().sort(function(a,b){return(a[3]==='person')-(b[3]==='person')||b[4]-a[4]}).forEach(function(r){
  var li=document.createElement('li'),l=document.createElement('span'),c=document.createElement('span');c.className='cf';
  l.textContent=r[3]==='person'?'Person (blurred)':'Track '+r[2]+': '+r[3];
  if(review[r[2]]){var b=document.createElement('span');b.className='rv';b.textContent='to review';l.appendChild(b);}
  c.textContent=fmt3(r[4]);li.appendChild(l);li.appendChild(c);ul.appendChild(li);});
 [].forEach.call(document.querySelectorAll('.cells'),function(cs){[].forEach.call(cs.children,function(i,k){i.classList.toggle('cur',k===idx)})});}
function stop(){if(timer){clearInterval(timer);timer=null;}$('dPlay').textContent='Play';}
$('dPlay').addEventListener('click',function(){if(timer){stop();return;}if(idx>=frames.length-1)idx=0;
 $('dPlay').textContent='Pause';timer=setInterval(function(){if(idx>=frames.length-1){stop();return;}idx++;draw();},200);});
sl.addEventListener('input',function(){stop();idx=+sl.value;draw();});
 var rsz=null;window.addEventListener('resize',function(){clearTimeout(rsz);rsz=setTimeout(draw,150);});
draw();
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
['cV','cE','cP','cS','cM','cR'].forEach(function(i){$(i).addEventListener('input',calc);});calc();
})();
"""


def plots():
    """Reliability and review plots with readable text, in a wide (laptop) and a tall (phone) layout.
    Reliability bins come from calibration_routing_int8.json. The review curve comes from the saved matches
    (results/trust/matches_int8_*.parquet, made by python -m haulsight.trust.calibration) and must give exactly the
    5%, 10% and 20% values stored in the JSON, or nothing is drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from haulsight.trust.metrics import caught_at, routing_curve
    cal = load(CAL); col = {"seen_test": "#145c57", "unseen_test": "#a84e39"}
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
    for layout, (rows, cols, size, fs) in {"wide": (1, 2, (13, 5.4), 14), "tall": (2, 1, (6.4, 10.5), 17)}.items():
        plt.rcParams.update({"font.size": fs, "axes.titlesize": fs + 1, "axes.labelsize": fs, "xtick.labelsize": fs - 1,
                             "ytick.labelsize": fs - 1, "legend.fontsize": fs - 2})
        # review curve
        fig, axs = plt.subplots(rows, cols, figsize=size)
        for ax, s in zip(axs, ("seen_test", "unseen_test")):
            x, y, n, e = curves[s]; xs = np.linspace(0, 1, 201)
            ax.plot(x * 100, y * 100, color=col[s], lw=2.5, label="Least confident first")
            ax.plot(xs * 100, np.minimum(xs * n / max(e, 1), 1) * 100, ":", color="#555", lw=2, label="Best possible")
            ax.plot([0, 100], [0, 100], "--", color="#1c2f42", lw=1.5, label="Random review")
            ax.set(title=name[s], xlabel="% of detections reviewed", ylabel="% of errors caught", xlim=(0, 100), ylim=(0, 100))
            ax.grid(alpha=.3); ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(DOCS, "img", f"routing_{layout}.png"), dpi=100, metadata={"Software": None}); plt.close(fig)
        # reliability
        fig, axs = plt.subplots(rows, cols, figsize=size)
        for ax, s in zip(axs, ("seen_test", "unseen_test")):
            sp = cal["splits"][s]
            for key, kind in (("reliability_after", "bar"), ("reliability_before", "line")):
                r = [row for row in sp[key] if row[2]]
                mids = [(row[0] + row[1]) / 2 for row in r]; acc = [row[4] for row in r]
                if kind == "bar":
                    ax.bar(mids, acc, width=1 / 15 * 0.9, color=col[s], alpha=.55, label="After rescaling")
                else:
                    ax.plot(mids, acc, "o-", color="#1c2f42", lw=1.8, ms=5, label="Before rescaling")
            ax.plot([0, 1], [0, 1], "--", color="#555", lw=1.5, label="Perfect")
            ax.set(title=f"{name[s]}: ECE {fmt(sp['ece_before'], 'f3')} to {fmt(sp['ece_after'], 'f3')}", xlabel="Confidence",
                   ylabel="Share correct", xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=.3); ax.legend(loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(DOCS, "img", f"reliability_{layout}.png"), dpi=100, metadata={"Software": None}); plt.close(fig)
    plt.rcParams.update(plt.rcParamsDefault)


def preview():
    """Sharing image, 1200 x 630: the saved routing plot and a title. Plots only, no camera images, no numbers typed in."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = plt.imread(os.path.join(DOCS, "img", "routing_wide.png"))
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor="#f6f4ef")
    fig.text(0.04, 0.80, "HaulSight", fontsize=40, fontweight="bold", color="#1c2f42")
    fig.text(0.04, 0.70, "catch recognition on fishing-boat camera images", fontsize=17, color="#40576c")
    fig.text(0.04, 0.50, "Does the model know when it is wrong?\nReviewing the least confident detections first,\nagainst random review.", fontsize=15, color="#1c2f42", va="top", linespacing=1.5)
    fig.text(0.04, 0.10, "Public Fishnet data only (CC BY-SA 4.0) · plot from results/trust", fontsize=12, color="#4a5f73")
    ax = fig.add_axes([0.50, 0.08, 0.47, 0.70]); ax.imshow(img); ax.axis("off")
    fig.savefig(os.path.join(DOCS, "img", "preview.png"), dpi=100, facecolor=fig.get_facecolor(), metadata={"Software": None})
    plt.close(fig)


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
    sp = derive("speedup_about", [[BASE, ["latency", "fp32_openvino", "median_ms_1_thread"]], [BASE, ["latency", "int8_openvino", "median_ms_1_thread"]]])
    print(("ok      " if sp == "about 2.2×" else "DIFFERS ") + f"speed-up: file {sp}, brief about 2.2×")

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
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}img/preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Plot: share of wrong-species and false detections caught when the least confident detections are reviewed, against random review">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="data:,">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
 <div class="eyebrow">HaulSight · catch recognition on fishing-boat camera images</div>
 <h1>HaulSight finds and names fish in fishing-boat camera images, and flags the detections it is least sure of for a person to check.</h1>
 <p class="by">{AUTHOR} · <a href="{REPO}">github.com/AniketKiri/haulsight</a> · public Fishnet data only · every underlined number is read from a results file (tap or hover a number to see which file)</p>
 <p class="toplinks">Trust Report (<a href="trust_report.html">web</a>, <a href="trust_report.pdf">PDF</a>): how good the model is, where it fails and the source of every number</p>
 {kpis()}
</header>
<nav class="tabs" role="tablist" aria-label="Dashboard sections">{nav}</nav>
{panels}
<footer>
 <p>Data: the Fishnet dataset, <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. The replay boxes and the plots
 are derived from it and shared under the same licence. The deck footage on the Demo tab shows Fishnet images with people blurred.</p>
 <p>Built from saved results files at commit <code>{commit}</code> by <code>python -m haulsight.dashboard</code>. Code: AGPL-3.0.</p>
</footer>
</div>
<script>{JS}</script>
</body>
</html>
"""
    visible = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", page, flags=re.S)
    for b in BANNED:
        hits = re.findall(b, visible + JS, flags=re.I)
        assert not hits, f"banned word on the page: {hits}"
    os.makedirs(os.path.join(DOCS, "img"), exist_ok=True)
    for p in PLOTS + FOOTAGE:
        shutil.copyfile(os.path.join(ROOT, p), os.path.join(DOCS, "img", os.path.basename(p)))
    for p in REPORT:
        shutil.copyfile(os.path.join(ROOT, p), os.path.join(DOCS, os.path.basename(p)))
    plots()
    preview()
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    out = os.path.join(DOCS, "index.html")
    open(out, "w", encoding="utf-8", newline="\n").write(page)
    print(out, f"{len(page) / 1e3:.0f} kB,", page.count('class="n'), "sourced numbers")


if __name__ == "__main__":
    build()
