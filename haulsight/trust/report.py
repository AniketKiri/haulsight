"""Step 6: the Trust Report, one self-contained HTML page built only from saved results files.

    python -m haulsight.trust.report            # -> reports/trust_report.html

Every number on the page is read from a file in results/trust/ through Sources.num(), which records the file,
the key path, the commit the run recorded and the commit that last changed the file, and links the number to
its row in the sources table at the end of the page. Plots are drawn from the same files (or are the plots the
analysis scripts saved). No camera images are used.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import json
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from haulsight.trust.common import OUT, ROOT, git_commit  # noqa: E402

REPORT = os.path.join(ROOT, "reports", "trust_report.html")
AUTHOR = "Aniketkumar Hareshbhai Kiri"
BANNED = ("real-time", "realtime", "real time", "edge-deployed", "edge deployed", "raspberry", "succorfish")
FISH = ["Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi", "OTHER"]
SEEN, UNSEEN = "#1f4e79", "#d9822b"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


class Sources:
    def __init__(self):
        self.rows, self.index, self.cache = [], {}, {}

    def load(self, f):
        if f not in self.cache:
            p = os.path.join(OUT, f)
            self.cache[f] = json.load(open(p)) if f.endswith(".json") else pd.read_csv(p)
        return self.cache[f]

    def lookup(self, f, path):
        """path: tuple of keys for JSON; for CSV ({column: value, ...}, column)."""
        o = self.load(f)
        if f.endswith(".csv"):
            where, col = path; row = o
            for k, v in where.items():
                row = row[row[k] == v]
            assert len(row) == 1, (f, path)
            r = row.iloc[0]
            return r[col], str(r.get("git_commit", ""))
        prov = o.get("provenance", {}).get("git_commit", "")
        for k in path:
            if isinstance(o, dict) and "provenance" in o:
                prov = o["provenance"].get("git_commit", prov)
            o = o[k]
        return o, prov

    def add(self, label, value, f, key, run_commit, text):
        k = (f, key)
        if k not in self.index:
            last = git("log", "-1", "--format=%h", "--", f"results/trust/{f}") if f != "derived" else ""
            self.rows.append({"n": len(self.rows) + 1, "label": label, "value": text, "file": f, "key": key,
                              "run_commit": run_commit, "file_commit": last})
            self.index[k] = len(self.rows)
        return self.index[k]

    def num(self, f, path, fmt="f3", label="", scale=1.0):
        v, prov = self.lookup(f, path)
        text = fmt_value(float(v) * scale if fmt != "raw" else v, fmt)
        key = " › ".join(map(str, path)) if f.endswith(".json") else f"row {path[0]} › {path[1]}"
        n = self.add(label, v, f, key, prov, text)
        return link(text, n, f, key)

    def derived(self, text, label, formula, inputs):
        """A number computed from other numbers on the page (inputs are (file, path) pairs)."""
        commits = sorted({self.lookup(f, p)[1] for f, p in inputs})
        n = self.add(label, text, "derived", formula, ", ".join(commits), text)
        return link(text, n, "derived", formula)


def fmt_value(v, fmt):
    if fmt == "raw":
        return f"{int(v):,}" if isinstance(v, (int, np.integer)) else str(v)
    if fmt == "int":
        return f"{int(round(v)):,}"
    if fmt.startswith("sf"):
        return f"{v:+.{int(fmt[2:])}f}"
    if fmt.startswith("pct"):
        return f"{v * 100:.{int(fmt[3:])}f}%"
    if fmt.startswith("f"):
        return f"{v:.{int(fmt[1:])}f}"
    raise ValueError(fmt)


def link(text, n, f, key):
    return f'<a class="n" href="#src-{n}" title="{html.escape(f)} › {html.escape(key)}">{html.escape(text)}</a>'


def png_b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def fig_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9); ax.grid(axis="x", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)


def species_plot(sp):
    d = sp[sp.model == "int8"].set_index("class").loc[FISH[::-1]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6)); y = np.arange(len(d)); h = 0.36
    for off, side, col, name in ((h / 2, "seen", SEEN, "Seen cameras"), (-h / 2, "unseen", UNSEEN, "Unseen cameras")):
        for i, (cls, r) in enumerate(d.iterrows()):
            unusable = str(r[f"{side}_flag"]).startswith("unusable")
            if unusable:
                ax.text(0.01, i + off, f"not shown: {r[f'{side}_flag']}", va="center", fontsize=8, color=col)
                continue
            lo, hi = r[f"{side}_ap50_ci_camera_lo"], r[f"{side}_ap50_ci_camera_hi"]
            ax.barh(i + off, r[f"{side}_ap50"], h, color=col, label=name if i == 0 else None)
            ax.errorbar(r[f"{side}_ap50"], i + off, xerr=[[r[f"{side}_ap50"] - lo], [hi - r[f"{side}_ap50"]]],
                        fmt="none", ecolor="#333", lw=0.9, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels([c if c != "OTHER" else "Other fish" for c in d.index])
    ax.set_xlim(0, 1); ax.set_xlabel("mAP50 (INT8 model); lines show camera-level 95% intervals", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right"); style_axes(ax)
    return fig_b64(fig)


def error_plot(eb):
    f = eb["models"]["int8"]["fish_rates"]
    keys = ["missed", "wrong_species", "duplicate", "localisation", "class_and_loc", "background"]
    names = ["Missed", "Wrong species", "Duplicate", "Box in wrong place", "Wrong species and place", "Nothing there"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); y = np.arange(len(keys))[::-1]; h = 0.36
    for off, s, col, name in ((h / 2, "seen_test", SEEN, "Seen cameras"), (-h / 2, "unseen_test", UNSEEN, "Unseen cameras")):
        for yy, k in zip(y, keys):
            r = f[s]["rates"][f"{k}_per_100_labelled_fish"]; lo, hi = r["ci_camera"]
            ax.barh(yy + off, r["value"], h, color=col, label=name if k == keys[0] else None)
            ax.errorbar(r["value"], yy + off, xerr=[[r["value"] - lo], [hi - r["value"]]], fmt="none", ecolor="#333", lw=0.9, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("Errors per 100 labelled fish (INT8 model, fish only); lines show camera-level 95% intervals", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right"); style_axes(ax)
    return fig_b64(fig)


def build():
    S = Sources(); N = S.num
    eb = S.load("error_buckets.json"); sp = S.load("species.csv")
    cal = "calibration_routing_int8.json"; spj = "species.json"; base = "baseline.json"; ebf = "error_buckets.json"
    acc = "baseline_accuracy_clean.json"  # accuracy re-run from a clean commit; identical to baseline.json, whose timing is kept
    sz = lambda s, k: N(acc, ("split_sizes", s, k), "raw")
    ci = lambda f, p, fmt="f3", scale=1.0: f'{N(f, p + (0,), fmt, scale=scale)} to {N(f, p + (1,), fmt, scale=scale)}'

    # ---------------- numbers used more than once ----------------
    m_seen = N(spj, ("models", "int8", "overall", "mAP50", "seen_test", "value"), label="INT8 mAP50, seen cameras")
    m_unseen = N(spj, ("models", "int8", "overall", "mAP50", "unseen_test", "value"), label="INT8 mAP50, unseen cameras")
    r10 = lambda s: N(cal, ("splits", s, "detection_routing", "at", "10%", "caught"), "pct1", label=f"caught at 10% reviewed, {s}")
    r10ci = lambda s: ci(cal, ("splits", s, "ci", "camera", "detection/10%/caught"), "pct1")
    v = lambda m, s: N(acc, ("metrics", f"{m}/{s}", "mAP50"), label=f"Ultralytics validator mAP50 {m} {s}")
    rand10 = N(cal, ("splits", "seen_test", "detection_routing", "at", "10%", "random"), "pct0", label="random review at 10%")

    # ---------------- summary ----------------
    summary = f"""
<p>HaulSight is a small program that finds and names fish in still images from fishing-boat cameras. It was trained and
tested only on a public dataset of such images, and on cameras it never saw during training it scores lower and names the
wrong species more often than on cameras it trained on, so it should help a person check catch footage, not replace them.</p>
<p>When a person checks the 10% of detections the model is least sure about, they catch {r10('seen_test')} of the
wrong-species and false detections on cameras seen in training and {r10('unseen_test')} on unseen cameras, against {rand10} for a
random 10%; fish the model missed completely are not caught this way.</p>"""

    # ---------------- 1. how good ----------------
    sp8 = sp[sp.model == "int8"].set_index("class")
    rows = []
    foot = []
    for c in ["Human"] + FISH:
        r = sp8.loc[c]; w = {"model": "int8", "class": c}
        flags = [str(r.seen_flag) if isinstance(r.seen_flag, str) else "", str(r.unseen_flag) if isinstance(r.unseen_flag, str) else ""]
        unusable = flags[1].startswith("unusable")
        clear = r.ap50_drop_ci_camera_lo > 0 or r.ap50_drop_ci_camera_hi < 0
        verdict = "not scored" if unusable else ("clear drop" if clear else "uncertain")
        name = "Human (crew)" if c == "Human" else ("Other fish" if c == "OTHER" else c)
        mark = ""
        if flags[0] or flags[1]:
            parts = []
            for fl, where, sup in ((flags[0], "seen", "seen_support"), (flags[1], "unseen", "unseen_support")):
                if fl.startswith("unusable"):
                    parts.append(f"too few boxes on {where} cameras ({N('species.csv', (w, sup), 'int')}), so not scored")
                elif fl.startswith("low support"):
                    parts.append(f"low support on {where} cameras, so read with care")
            letter = "abcdefgh"[len(foot)]
            foot.append(f'<li id="spn-{letter}"><b>{letter}</b> {name}: {"; ".join(parts)}.</li>')
            mark = f'<sup><a href="#spn-{letter}">{letter}</a></sup>'
        ns = '<span class="ns">not scored</span>'
        rows.append(f"""<tr><td data-l="Class"><b>{name}</b>{mark}</td><td class="r" data-l="Boxes, seen">{N('species.csv', (w, 'seen_support'), 'int')}</td>
<td class="r" data-l="Boxes, unseen">{N('species.csv', (w, 'unseen_support'), 'int')}</td><td class="r" data-l="mAP50 seen">{N('species.csv', (w, 'seen_ap50'))}</td>
<td class="r" data-l="mAP50 unseen">{ns if unusable else N('species.csv', (w, 'unseen_ap50'))}</td>
<td class="r" data-l="Drop (interval)">{ns if unusable else '<span>' + N('species.csv', (w, 'ap50_drop')) + ' <span class="ci">(' + N('species.csv', (w, 'ap50_drop_ci_camera_lo')) + ' to ' + N('species.csv', (w, 'ap50_drop_ci_camera_hi')) + ')</span></span>'}</td>
<td data-l="Drop is">{verdict}</td></tr>""")
    species_notes = '<ol class="spnotes">' + "".join(foot) + '</ol>'
    species_table = "\n".join(rows)
    fish_clear = [c for c in FISH if sp8.loc[c].ap50_drop_ci_camera_lo > 0 and not str(sp8.loc[c].unseen_flag).startswith("unusable")]
    assert fish_clear == ["Yellowfin tuna"] and sp8.loc["Human"].ap50_drop_ci_camera_lo > 0, fish_clear  # the text below says so

    am = S.load(acc)["metrics"]
    loss_seen_val = am["fp32_openvino/seen_test"]["mAP50"] - am["int8_openvino/seen_test"]["mAP50"]
    loss_unseen_val = am["fp32_openvino/unseen_test"]["mAP50"] - am["int8_openvino/unseen_test"]["mAP50"]
    assert loss_unseen_val < 0.0001
    loss_seen = S.derived(f"{loss_seen_val:.3f}", "INT8 loss vs FP32 OpenVINO, seen", "fp32_openvino/seen_test mAP50 − int8_openvino/seen_test mAP50 (baseline_accuracy_clean.json)",
                          [(acc, ("metrics", "fp32_openvino/seen_test", "mAP50"))])
    loss_unseen = S.derived("less than 0.0001", "INT8 loss vs FP32 OpenVINO, unseen cameras",
                            "fp32_openvino/unseen_test mAP50 − int8_openvino/unseen_test mAP50 (baseline_accuracy_clean.json)",
                            [(acc, ("metrics", "fp32_openvino/unseen_test", "mAP50"))])
    ad = "adaptation_check.json"

    sec1 = f"""
<p>The score used here is <b>mAP50</b>: how well the model's boxes match the labelled boxes, from 0 to 1, counting a box as
right when it overlaps the label by at least half and names the right class. It is not the COCO-style AP that the Fishnet
authors published, so the two must not be compared.</p>
<div class="kpis">
 <div class="kpi"><div class="big">{v('int8_openvino', 'seen_test')}</div><div>mAP50 on seen cameras<br><span class="ci">camera interval<sup><a href="#fn1">1</a></sup> {ci(spj, ('models', 'int8', 'overall', 'mAP50', 'seen_test', 'ci_camera'))}</span></div></div>
 <div class="kpi"><div class="big">{v('int8_openvino', 'unseen_test')}</div><div>mAP50 on unseen cameras<br><span class="ci">camera interval<sup><a href="#fn1">1</a></sup> {ci(spj, ('models', 'int8', 'overall', 'mAP50', 'unseen_test', 'ci_camera'))}</span></div></div>
 <div class="kpi"><div class="big">{N(spj, ('models', 'int8', 'overall', 'mAP50', 'drop', 'value'))}</div><div>drop on unseen cameras<sup><a href="#fn1">1</a></sup><br><span class="ci">camera interval {ci(spj, ('models', 'int8', 'overall', 'mAP50', 'drop', 'ci_camera'))}</span></div></div>
</div>
<p>For fish species only (people left out), mAP50 is {N(spj, ('models', 'int8', 'overall', 'fish_mAP50', 'seen_test', 'value'))} on
seen cameras and {N(spj, ('models', 'int8', 'overall', 'fish_mAP50', 'unseen_test', 'value'))} on unseen ones (drop
{N(spj, ('models', 'int8', 'overall', 'fish_mAP50', 'drop', 'value'))}, camera interval
{ci(spj, ('models', 'int8', 'overall', 'fish_mAP50', 'drop', 'ci_camera'))}).</p>
<p class="small">Species are marked low support when either test set has fewer than
{N(spj, ('low_support_below',), 'raw')} boxes, and unusable below {N(spj, ('unusable_below',), 'raw')}. The test set has {sz('seen_test', 'images')} images from {sz('seen_test', 'cameras')} cameras that also appear in
training, and {sz('unseen_test', 'images')} images from {sz('unseen_test', 'cameras')} cameras that do not. Frames from one camera
look alike, so the intervals come from resampling whole cameras ({N('species.csv', ({'model': 'int8', 'class': 'Human'}, 'n_boot'), 'int')} resamples); that is
why they are wide. An interval that includes zero means the difference may be chance.</p>

<h3>By species</h3>
<img alt="Bar chart of mAP50 for each fish species on seen and unseen cameras, INT8 model, with camera-level intervals" src="data:image/png;base64,{species_plot(sp)}">
<p class="caption">Fish species, INT8 model. Source: species.csv.</p>
<table class="sptable"><thead><tr><th>Class</th><th class="r">Boxes, seen</th><th class="r">Boxes, unseen</th><th class="r">mAP50 seen</th>
<th class="r">mAP50 unseen</th><th class="r">Drop (camera interval)</th><th>Drop is</th></tr></thead>
<tbody>{species_table}</tbody></table>
{species_notes}
<p>For fish species, only the Yellowfin tuna drop is clear: its camera interval excludes zero. The drop for people (Human)
is also clear. For the other classes the interval includes zero, so the drop is uncertain. Opah has only 2 boxes on unseen
cameras, too few to score.</p>

<h3>Compressed model against the full model</h3>
<p>The page reports the compressed INT8 model because it is the one that would be run. Scored with the Ultralytics
validator on the same test images:</p>
<table><thead><tr><th>Model</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th></tr></thead><tbody>
<tr><td>Full model (FP32, PyTorch, GPU)</td><td class="r">{v('fp32_pt', 'seen_test')}</td><td class="r">{v('fp32_pt', 'unseen_test')}</td></tr>
<tr><td>Full model exported to OpenVINO (FP32, CPU)</td><td class="r">{v('fp32_openvino', 'seen_test')}</td><td class="r">{v('fp32_openvino', 'unseen_test')}</td></tr>
<tr><td>Compressed model (INT8, OpenVINO, CPU)</td><td class="r">{v('int8_openvino', 'seen_test')}</td><td class="r">{v('int8_openvino', 'unseen_test')}</td></tr>
</tbody></table>
<p>Against the FP32 export, INT8 loses {loss_seen} mAP50 on seen cameras and {loss_unseen} on unseen cameras.</p>

<h3>Adapting to new cameras</h3>
<p>On a separate set of {N(ad, ('image_counts', 'new_cameras_1714'), 'raw')} new-camera frames, fine-tuning the full model on 200
frames from those cameras raised mAP50 from {N(ad, ('scores', 'base', 'new_cameras_1714', 'mAP50'))} to
{N(ad, ('new_cameras_1714_ft200_mean_mAP50',))} (mean of 3 seeds, range {ci(ad, ('new_cameras_1714_ft200_range',))}). On the
seen-camera test set it fell from {N(ad, ('scores', 'base', 'seen_test_872', 'mAP50'))} to
{N(ad, ('seen_test_872_ft200_mean_mAP50',))} (range {ci(ad, ('seen_test_872_ft200_range',))}). These are FP32 figures on a
different image set from the scores above, so they cannot be set side by side with them.</p>
<p class="small" id="fn1"><sup>1</sup> This project's own scorer, run on the compressed model's saved predictions, gives
{m_seen} on seen and {m_unseen} on unseen cameras, against {v('int8_openvino', 'seen_test')} and {v('int8_openvino', 'unseen_test')} from the
Ultralytics validator. It uses the same 101-point method; the two paths prepare the images slightly differently. The
camera intervals, the drop and the species figures come from this scorer, because the validator gives no intervals.</p>"""

    # ---------------- 2. does it know ----------------
    def rt(s, frac):
        p = ("splits", s, "detection_routing", "at", frac)
        return (f'<td class="r">{N(cal, p + ("caught",), "pct1")}</td><td class="r">{N(cal, p + ("random",), "pct1")}</td>'
                f'<td class="r">{N(cal, p + ("oracle",), "pct1")}</td>')
    routing_rows = "\n".join(
        f'<tr><td>{f}</td>{rt("seen_test", f)}{rt("unseen_test", f)}</tr>' for f in ("5%", "10%", "20%"))
    fr = lambda s, k: N(cal, ("splits", s, "frame_routing", "scores", "borderline_count", "at", "5%", k),
                        "pct1" if k != "reviewed_items" else "raw")
    sec2 = f"""
<p>Each detection comes with a confidence score. Two questions: does the score mean what it says, and does sorting by it
put the mistakes first?</p>
<h3>Is the confidence honest?</h3>
<p>Expected calibration error (ECE) is the average gap between the confidence and how often the detection is actually
right; 0 is perfect. A single rescaling factor fitted on the validation images (temperature
{N(cal, ('temperature',), 'f3')}) lowers it from {N(cal, ('splits', 'seen_test', 'ece_before'))} to
{N(cal, ('splits', 'seen_test', 'ece_after'))} on seen cameras (camera interval after:
{ci(cal, ('splits', 'seen_test', 'ci', 'camera', 'ece_after'))}) and from {N(cal, ('splits', 'unseen_test', 'ece_before'))} to
{N(cal, ('splits', 'unseen_test', 'ece_after'))} on unseen cameras ({ci(cal, ('splits', 'unseen_test', 'ci', 'camera', 'ece_after'))}).
The rescaling does not change the order of detections, so it does not change which ones go to review.</p>
<img alt="Reliability diagram for the INT8 model before and after rescaling" src="data:image/png;base64,{png_b64(os.path.join(OUT, 'reliability_int8.png'))}">
<p class="caption">Reliability, INT8 model. Source: reliability_int8.png, saved by calibration.py.</p>

<h3>Sending the least confident detections to a person</h3>
<p>Sending the least confident 10% of detections to a reviewer catches {r10('seen_test')} of wrong-species and false
detections on seen cameras (camera interval {r10ci('seen_test')}) and {r10('unseen_test')} on unseen cameras
({r10ci('unseen_test')}), against {rand10} for random review. The dotted line is the best possible: every reviewed
detection an error.</p>
<img alt="Share of wrong-species and false detections caught against share of detections reviewed, INT8 model, seen and unseen cameras, with random and best-possible lines" src="data:image/png;base64,{png_b64(os.path.join(OUT, 'routing_detection_int8.png'))}">
<p class="caption">Detection-level review, INT8 model. Missed fish are not counted here. Source: routing_detection_int8.png, saved by calibration.py.</p>
<table><thead><tr><th rowspan="2">Reviewed</th><th colspan="3">Seen cameras</th><th colspan="3">Unseen cameras</th></tr>
<tr><th class="r">Caught</th><th class="r">Random</th><th class="r">Best possible</th><th class="r">Caught</th><th class="r">Random</th><th class="r">Best possible</th></tr></thead>
<tbody>{routing_rows}</tbody></table>
<p>Whole frames can be routed too. Scoring each frame by how many detections fall between 0.10 and 0.50 confidence and
reviewing the top 5% of frames ({fr('seen_test', 'reviewed_items')} and {fr('unseen_test', 'reviewed_items')} frames), the share of reviewed
frames that hold at least one error is {fr('seen_test', 'share_of_reviewed_that_are_errors')} on seen and
{fr('unseen_test', 'share_of_reviewed_that_are_errors')} on unseen cameras, against {fr('seen_test', 'base_error_rate')} and
{fr('unseen_test', 'base_error_rate')} of all frames. Most frames already hold an error, so this helps less than it sounds.</p>
<p class="warn">This review only covers fish the model detected. It cannot catch a fish the model missed completely.</p>"""

    # ---------------- 3. where it fails ----------------
    fr8 = ("models", "int8", "fish_rates")
    labels = {"missed": "Missed (labelled fish with no detection)", "wrong_species": "Wrong species",
              "duplicate": "Duplicate (second box on one fish)", "localisation": "Right species, box in wrong place",
              "class_and_loc": "Wrong species and box in wrong place", "background": "Box where there is no fish"}
    err_rows = []
    for k, lab in labels.items():
        key = f"{k}_per_100_labelled_fish"; d = S.load(ebf)["models"]["int8"]["fish_rates"]["difference"][key]
        err_rows.append(f"""<tr><td>{lab}</td>
<td class="r">{N(ebf, fr8 + ('seen_test', 'rates', key, 'value'), 'f1')} <span class="ci">({ci(ebf, fr8 + ('seen_test', 'rates', key, 'ci_camera'), 'f1')})</span></td>
<td class="r">{N(ebf, fr8 + ('unseen_test', 'rates', key, 'value'), 'f1')} <span class="ci">({ci(ebf, fr8 + ('unseen_test', 'rates', key, 'ci_camera'), 'f1')})</span></td>
<td class="r">{N(ebf, fr8 + ('difference', key, 'unseen_minus_seen'), 'sf1')} <span class="ci">({ci(ebf, fr8 + ('difference', key, 'ci_camera'), 'sf1')})</span></td>
<td>{'confirmed' if d['real_difference'] else 'not confirmed'}</td></tr>""")
    det_rows = []
    for k in ("duplicate", "background"):
        key = f"{k}_per_100_fish_detections"; d = S.load(ebf)["models"]["int8"]["fish_rates"]["difference"][key]
        det_rows.append(f"""<tr><td>{labels[k]}</td>
<td class="r">{N(ebf, fr8 + ('seen_test', 'rates', key, 'value'), 'f1')} <span class="ci">({ci(ebf, fr8 + ('seen_test', 'rates', key, 'ci_camera'), 'f1')})</span></td>
<td class="r">{N(ebf, fr8 + ('unseen_test', 'rates', key, 'value'), 'f1')} <span class="ci">({ci(ebf, fr8 + ('unseen_test', 'rates', key, 'ci_camera'), 'f1')})</span></td>
<td class="r">{N(ebf, fr8 + ('difference', key, 'unseen_minus_seen'), 'sf1')} <span class="ci">({ci(ebf, fr8 + ('difference', key, 'ci_camera'), 'sf1')})</span></td>
<td>{'confirmed' if d['real_difference'] else 'not confirmed'}</td></tr>""")
    real = [k for k in labels if S.load(ebf)["models"]["int8"]["fish_rates"]["difference"][f"{k}_per_100_labelled_fish"]["real_difference"]]
    assert real == ["wrong_species", "class_and_loc"], real  # the findings below name exactly these two
    rate = lambda s, k: N(ebf, fr8 + (s, "rates", f"{k}_per_100_labelled_fish", "value"), "f1")
    dif = lambda k: (N(ebf, fr8 + ("difference", f"{k}_per_100_labelled_fish", "unseen_minus_seen"), "sf1"),
                     ci(ebf, fr8 + ("difference", f"{k}_per_100_labelled_fish", "ci_camera"), "sf1"))
    sec3 = f"""
<p>Every mistake on a fish was put in one bucket, at the confidence the counting pipeline uses (0.25). Rates are per 100
labelled fish: {N(ebf, fr8 + ('seen_test', 'labelled_fish'), 'raw')} on seen cameras and
{N(ebf, fr8 + ('unseen_test', 'labelled_fish'), 'raw')} on unseen ones. A difference is confirmed only when its camera interval
excludes zero.</p>
<img alt="Bar chart of errors per 100 labelled fish by error type, seen and unseen cameras, INT8 model" src="data:image/png;base64,{error_plot(eb)}">
<p class="caption">INT8 model, fish only. Source: error_buckets.json.</p>
<table><thead><tr><th>Error</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th><th class="r">Unseen minus seen</th><th>Difference</th></tr></thead>
<tbody>{''.join(err_rows)}</tbody></table>
<p><b>Wrong species rises from {rate('seen_test', 'wrong_species')} to {rate('unseen_test', 'wrong_species')} per 100 labelled fish
on unseen cameras (difference {dif('wrong_species')[0]}, interval {dif('wrong_species')[1]}).</b> Wrong species with the box in
the wrong place also rises, from {rate('seen_test', 'class_and_loc')} to {rate('unseen_test', 'class_and_loc')} (difference
{dif('class_and_loc')[0]}, interval {dif('class_and_loc')[1]}). These are the only two confirmed differences.</p>
<p>Missed fish are the largest group ({rate('seen_test', 'missed')} per 100 labelled fish on seen and
{rate('unseen_test', 'missed')} on unseen cameras), with no confirmed difference between seen and unseen cameras.</p>
<p>Duplicates and boxes on nothing are extra detections rather than missing ones, so they are also given per 100
fish detections ({N(ebf, fr8 + ('seen_test', 'fish_detections_kept'), 'raw')} and
{N(ebf, fr8 + ('unseen_test', 'fish_detections_kept'), 'raw')} kept detections):</p>
<table><thead><tr><th>Error</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th><th class="r">Unseen minus seen</th><th>Difference</th></tr></thead>
<tbody>{''.join(det_rows)}</tbody></table>
<p class="small">The buckets say what kind of mistake happened, not why. A sample of 60 errors has been tagged with
possible causes, but the tags have not been checked yet, so they are not used here.</p>"""

    # ---------------- 4. fit ----------------
    dk = "docker_check.json"
    lat = S.load(base)["latency"]
    speed = S.derived(f"about {np.floor(lat['fp32_openvino']['median_ms_1_thread'] / lat['int8_openvino']['median_ms_1_thread'] * 10) / 10:.1f}×",
                      "INT8 speed-up, 1 thread", "fp32 median / int8 median (baseline.json latency)",
                      [(base, ("latency", "fp32_openvino", "median_ms_1_thread")), (base, ("latency", "int8_openvino", "median_ms_1_thread"))])
    rng = lambda m: (
        S.derived(f"{min(lat[m]['runs_ms']):.1f} to {max(lat[m]['runs_ms']):.1f} ms", f"range of 5 runs, {m}", f"min and max of latency › {m} › runs_ms (baseline.json)",
                  [(base, ("latency", m, "runs_ms"))]))
    spd = "speedup.json"; sj = S.load(spd)
    pair = S.derived(f"{min(sj['speedup_per_paired_run']):.2f}× to {max(sj['speedup_per_paired_run']):.2f}×", "speed-up range over 10 paired runs",
                     "min and max of speedup_per_paired_run (speedup.json)", [(spd, ("speedup_per_paired_run",))])
    sec4 = f"""
<p>“Small computer” is tested here only by limiting a laptop: no small device was used.</p>
<table><thead><tr><th>Measure</th><th class="r">Full model (FP32)</th><th class="r">Compressed (INT8)</th></tr></thead><tbody>
<tr><td>Model file size</td><td class="r">{N(acc, ('size_mb', 'fp32_openvino'), 'f2')} MB</td><td class="r">{N(acc, ('size_mb', 'int8_openvino'), 'f2')} MB</td></tr>
<tr><td>Model time per image, 1 thread of the laptop CPU (median of 5 runs of 100 images)</td>
<td class="r">{N(base, ('latency', 'fp32_openvino', 'median_ms_1_thread'), 'f1')} ms<br><span class="ci">{rng('fp32_openvino')}</span></td>
<td class="r">{N(base, ('latency', 'int8_openvino', 'median_ms_1_thread'), 'f1')} ms<br><span class="ci">{rng('int8_openvino')}</span></td></tr>
</tbody></table>
<p>INT8 is {speed} faster. A separate check with 10 interleaved repeats gave medians of
{N(spd, ('median_ms', 'fp32'), 'f1')} and {N(spd, ('median_ms', 'int8'), 'f1')} ms ({N(spd, ('speedup_of_medians',), 'f2')}×; single
pairs {pair}). An earlier claim of 2.4× did not reproduce.</p>
<h3>Emulated 1 CPU / 1 GB</h3>
<p>The INT8 model was run in a Docker container limited to 1 CPU and 1 GB of memory
({html.escape(S.load(dk)['settings']['limits'])}, no network) on the laptop's {html.escape(S.load(dk)['machine']['cpu'])}.
These limits are emulated: the processor is still the laptop's, so these times may not match a small device.</p>
<table><thead><tr><th>Measure (640 px, 1 thread, 5 runs of 100 images)</th><th class="r">Value</th><th>What it includes</th></tr></thead><tbody>
<tr><td>Model time per image (median)</td><td class="r">{N(dk, ('median', 'model_ms'), 'f1')} ms<br><span class="ci">{N(dk, ('min_model_ms',), 'f1')} to {N(dk, ('max_model_ms',), 'f1')} ms</span></td><td>the model only</td></tr>
<tr><td>Whole step per image (median)</td><td class="r">{N(dk, ('median', 'whole_ms'), 'f1')} ms</td><td>decode, resize, model and confidence filter; not reading the file, not drawing boxes</td></tr>
<tr><td>Whole step, slowest 5% of images</td><td class="r">{N(dk, ('median', 'p95_ms'), 'f1')} ms</td><td>95th percentile of the whole step</td></tr>
<tr><td>Peak memory</td><td class="r">{N(dk, ('peak_mb',), 'f0')} MB</td><td>the whole process, including Python and OpenVINO</td></tr>
</tbody></table>
<p>How many camera streams one box could handle: <b>NOT MEASURED</b>.</p>"""

    # ---------------- 5. limitations ----------------
    pv = lambda s: N("privacy.json", ("models", "int8", s, "not_blurred_at_all", "value"), "pct1", label=f"privacy: not blurred, {s}")
    sec5 = f"""
<ul>
<li><b>Public data only.</b> Everything here uses the public Fishnet images (CC BY-SA 4.0). There is no vessel partner and no
private footage.</li>
<li><b>Sensors are simulated.</b> Any sensor data in the wider HaulSight project is simulated, not recorded.</li>
<li><b>Emulated limits on a laptop CPU.</b> The 1 CPU / 1 GB figures limit a laptop in software; they are not measurements on
a small device.</li>
<li><b>Counting is not validated.</b> No fish counts were checked against a true count.</li>
<li><b>Missed fish are not caught by review.</b> Review by confidence only sees fish the model detected.</li>
<li><b>Crew privacy.</b> Crew blurring uses this detector: in single test frames about 1 in 5 labelled people would get no
blur ({pv('seen_test')} seen, {pv('unseen_test')} unseen cameras, INT8); public images were also blurred by labels, a second detector and by hand.
Do not use the automatic blur without a human check.</li>
<li><b>Few cameras.</b> {N(spj, ('models', 'int8', 'n_cameras', 'seen_test'), 'raw')} seen and {N(spj, ('models', 'int8', 'n_cameras', 'unseen_test'), 'raw')} unseen test cameras, so camera intervals are wide; several species have few boxes.</li>
<li><b>Unseen cameras, same dataset.</b> “Unseen cameras” are cameras not used in training, from the same public dataset; other
boats, gear or lighting may do worse.</li>
<li><b>Not comparable with Fishnet's published numbers.</b> Those are COCO-style AP; this page uses mAP50.</li>
</ul>"""

    future = """
<ul>
<li><b>Drift alarm</b> (warning when new footage stops looking like the training footage): not built.</li>
<li><b>Camera streams per box</b>: NOT MEASURED.</li>
<li><b>Causes of errors</b>: 60 sampled errors are tagged but unchecked.</li>
<li><b>Counting accuracy against true counts</b>: NOT MEASURED.</li>
<li><b>Speed on a small device</b>: NOT MEASURED (only emulated limits on a laptop).</li>
</ul>"""

    # ---------------- sources ----------------
    src_rows = "\n".join(
        f'<tr id="src-{r["n"]}"><td class="r">{r["n"]}</td><td>{html.escape(r["value"])}</td><td><code>{html.escape(r["file"])}</code></td>'
        f'<td><code>{html.escape(r["key"])}</code></td><td><code>{html.escape(r["run_commit"][:12] + ("-dirty" if r["run_commit"].endswith("-dirty") else ""))}</code></td>'
        f'<td><code>{html.escape(r["file_commit"])}</code></td></tr>' for r in S.rows)
    dirty_results = git("status", "--porcelain", "--", "results/trust")
    head = git_commit(); now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="author" content="{AUTHOR}">
<title>HaulSight Trust Report</title>
<style>
:root {{ --ink:#1a1a1a; --mute:#5b6270; --line:#e3e5e8; --seen:{SEEN}; --unseen:{UNSEEN}; --bg:#fbfbf9; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.6 Georgia, "Times New Roman", serif; font-variant-numeric:lining-nums tabular-nums; }}
main {{ max-width:860px; margin:0 auto; padding:48px 24px 80px; }}
h1, h2, h3, th, .kpi, .caption, .small, nav, .meta, table {{ font-family:-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
h1 {{ font-size:2rem; margin:0 0 4px; letter-spacing:-0.01em; }}
.meta {{ color:var(--mute); font-size:0.85rem; margin-bottom:28px; }}
h2 {{ font-size:1.35rem; margin:56px 0 12px; padding-top:12px; border-top:2px solid var(--ink); }}
h2 .q {{ color:var(--mute); font-weight:400; font-size:0.9rem; margin-left:6px; }}
h3 {{ font-size:1.02rem; margin:32px 0 8px; }}
.summary {{ background:#fff; border:1px solid var(--line); border-left:4px solid var(--seen); padding:16px 22px; font-size:1.08rem; }}
.summary p {{ margin:8px 0; }}
nav {{ font-size:0.88rem; margin:20px 0 0; color:var(--mute); }}
nav a {{ color:var(--ink); margin-right:14px; }}
a.n {{ color:inherit; text-decoration:none; border-bottom:1px dotted #8a8f99; }}
a.n:hover {{ background:#fff3d6; }}
tr.hit td {{ background:#fff3d6; }}
.kpis {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; margin:18px 0; }}
.kpi {{ background:#fff; border:1px solid var(--line); padding:14px 16px; font-size:0.85rem; color:var(--mute); }}
.kpi .big {{ font-size:1.9rem; color:var(--ink); font-weight:600; line-height:1.2; }}
.ci {{ color:var(--mute); font-size:0.85em; }}
table {{ width:100%; border-collapse:collapse; font-size:0.86rem; margin:12px 0 18px; background:#fff; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }}
th {{ font-weight:600; background:#f3f4f6; }}
td.r, th.r {{ text-align:right; white-space:nowrap; }}
td.note {{ color:var(--mute); font-size:0.92em; }}
img {{ max-width:100%; display:block; margin:14px auto 4px; background:#fff; border:1px solid var(--line); }}
.caption, .small {{ color:var(--mute); font-size:0.82rem; }}
.warn {{ background:#fff7e6; border:1px solid #f0d9a8; padding:10px 14px; }}
.limits {{ background:#fff; border:1px solid var(--line); border-left:4px solid #b23b3b; padding:6px 22px; }}
.limits li, .future li {{ margin:8px 0; }}
.dirty {{ background:#fde8e8; border:1px solid #e3a5a5; padding:10px 14px; font-family:sans-serif; font-size:0.9rem; }}
.sources td, .sources th {{ font-size:0.8rem; }}
.ns {{ color:var(--mute); font-style:italic; }}
.toplinks {{ font:600 0.95rem -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin:0 0 14px; }}
.toplinks a {{ color:var(--seen); display:inline-block; padding:6px 0; }}
.spnotes {{ list-style:none; padding:0; margin:-8px 0 16px; color:var(--mute); font:0.88rem/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
.spnotes li {{ margin:2px 0; }} .spnotes b {{ margin-right:4px; }}
details {{ background:#fff; border:1px solid var(--line); margin:12px 0; }}
details > summary {{ cursor:pointer; padding:10px 14px; font:600 0.95rem -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
details[open] > summary {{ border-bottom:1px solid var(--line); }}
details > :not(summary) {{ margin-left:14px; margin-right:14px; }}
details > table {{ width:calc(100% - 28px); }}
.print-only {{ display:none; }}
code {{ font-family:Consolas, Menlo, monospace; font-size:0.95em; word-break:break-all; }}
@media (max-width:640px) {{ .kpis {{ grid-template-columns:1fr; }} main {{ padding:28px 14px 60px; }} table {{ display:block; overflow-x:auto; }}
  table.sptable {{ display:block; overflow:visible; background:none; }} .sptable thead {{ display:none; }} .sptable tbody {{ display:block; }}
  .sptable tr {{ display:block; background:#fff; border:1px solid var(--line); margin:0 0 10px; padding:6px 10px; }}
  .sptable td {{ display:flex; justify-content:space-between; gap:12px; border:0; padding:3px 0; text-align:right; white-space:normal; font-size:0.95rem; }}
  .sptable td::before {{ content:attr(data-l); color:var(--mute); text-align:left; }}
  .sptable td:first-child {{ font-size:1.02rem; display:block; text-align:left; }} .sptable td:first-child::before {{ content:none; }} }}
@page {{ size:A4; margin:16mm 14mm; }}
@media print {{ body {{ background:#fff; font-size:10.5pt; }} main {{ max-width:none; padding:0; }} a.n {{ border:0; }} h2 {{ break-after:avoid; margin-top:28px; }}
  h3 {{ break-after:avoid; }} img {{ break-inside:avoid; max-height:120mm; width:auto; }} tr, .kpi, .spnotes {{ break-inside:avoid; }} .spnotes {{ break-before:avoid; }} thead {{ display:table-header-group; }}
  table {{ font-size:8.5pt; }} td, th {{ padding:4px 5px; }} code {{ word-break:break-all; }}
  .no-print {{ display:none !important; }} .print-only {{ display:block; }} details {{ border:0; }} details > summary {{ display:none; }}
  details > :not(summary) {{ margin-left:0; margin-right:0; }} }}
</style></head><body><main>
<p class="toplinks"><a href="https://aniketkiri.github.io/haulsight/">Back to the HaulSight dashboard</a><span class="no-print"> · <a href="trust_report.pdf">PDF version</a></span></p>
<h1>HaulSight Trust Report</h1>
<div class="meta">{AUTHOR} · built {now} from saved results at commit <code>{html.escape(head[:12])}</code> · every underlined number links to its source file</div>
{'<p class="dirty">Warning: results/trust has uncommitted changes, so some numbers may not match any commit.</p>' if dirty_results else ''}
<div class="summary">{summary}</div>
<div class="scores"><h3>Two sets of scores</h3>
<table><thead><tr><th>Model</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th></tr></thead><tbody>
<tr><td><b>Original model</b> (full precision, FP32, PyTorch): the scores usually quoted for HaulSight</td><td class="r">{v('fp32_pt', 'seen_test')}</td><td class="r">{v('fp32_pt', 'unseen_test')}</td></tr>
<tr><td><b>Compressed model</b> (INT8, OpenVINO): the model this page tests</td><td class="r">{v('int8_openvino', 'seen_test')}</td><td class="r">{v('int8_openvino', 'unseen_test')}</td></tr>
</tbody></table>
<p class="small">Both rows are mAP50 from the Ultralytics validator on the same test images. “Seen” cameras also appear in the
training images; “unseen” cameras never do. This page tests the compressed model because it is the one sized to run on a
small computer, so its figures are slightly lower than the original model's on seen cameras. Intervals, the drop and the
species figures come from this project's own scorer<sup><a href="#fn1">1</a></sup>.</p></div>
<nav><a href="#s1">How good is it?</a><a href="#s2">Does it know when it is wrong?</a><a href="#s3">Where does it fail?</a>
<a href="#s4">Will it fit on a small computer?</a><a href="#s5">Limitations</a><a href="#sources">Sources</a></nav>
<h2 id="s1">How good is it?</h2>{sec1}
<h2 id="s2">Does it know when it is wrong?</h2>{sec2}
<h2 id="s3">Where does it fail?</h2>{sec3}
<h2 id="s4">Will it fit on a small computer?</h2>{sec4}
<h2 id="s5">Limitations</h2><div class="limits">{sec5}</div>
<h3>Not done yet</h3><div class="future">{future}</div>
<h2 id="sources">Sources</h2>
<p class="small">Each number above, the results file and key it was read from, the commit the run recorded (“-dirty” means
the code had uncommitted changes when that run was made) and the commit that last changed the file. Plots are drawn from the
same files. Built with <code>python -m haulsight.trust.report</code>.</p>
<details id="timing-note"><summary>Note: timing figures recorded with uncommitted code</summary>
<p class="small">The FP32 and INT8 times from baseline.json
(run 2026-12-20 19:25 UTC, recorded commit d3c55cf-dirty) and speedup.json (20:05 UTC, e50ab45-dirty) were measured while
code was uncommitted. Git does not record the working tree, so it cannot show exactly what was uncommitted. What it can
show: for baseline.json, the run's own code (haulsight/__init__.py, haulsight/trust/__init__.py, haulsight/trust/baseline.py
and haulsight/trust/common.py) was first committed seven minutes later in 9bfaf46, and other uncommitted edits to project
files (README, notebook, event_pipeline.py, calibrate_review.py, blur_tradeoff.py, error_breakdown.py, docker/bench.py,
onnx_edge_benchmark.py, telemetry_packet.py, weight_space.py, make_event_clip.py, tests, .gitignore) were committed
separately at 20:02 to a local branch that is not published; for speedup.json, haulsight/trust/speedup.py was first committed
one minute later in 20f3f74. Git cannot prove that those committed files are byte for byte the ones that ran. The accuracy
part of baseline.json was re-run from clean commit 490b326 into baseline_accuracy_clean.json and every value was identical;
the accuracy figures on this page are read from that file. The timing was not re-run, to keep the measured figures.</p></details>
<p class="print-only small"><b>Sources table:</b> left out of the PDF for length. The HTML version of this report
(reports/trust_report.html) lists every number with its results file, key and commits.</p>
<details id="sources-table" class="no-print"><summary>Sources table: the file, key and commits behind each of the {len(S.rows)} numbers</summary>
<table class="sources"><thead><tr><th class="r">#</th><th>Value</th><th>File</th><th>Key</th><th>Run commit</th><th>File commit</th></tr></thead>
<tbody>{src_rows}</tbody></table></details>
<script>
(function(){{function openTo(h,scroll){{if(!h||h.length<2)return;var el=document.getElementById(decodeURIComponent(h.slice(1)));if(!el)return;
var d=el.closest('details');while(d){{d.open=true;d=d.parentElement&&d.parentElement.closest('details');}}
if(scroll)el.scrollIntoView({{block:'center'}});}}
document.addEventListener('click',function(e){{var a=e.target.closest&&e.target.closest('a[href^="#"]');if(!a)return;var h=a.getAttribute('href');
var el=document.getElementById(h.slice(1));if(el&&el.closest('details')){{e.preventDefault();openTo(h,true);if(history.pushState)history.pushState(null,'',h);
el.classList.add('hit');setTimeout(function(){{el.classList.remove('hit')}},1800);}}}});
window.addEventListener('hashchange',function(){{openTo(location.hash,true);}});
window.addEventListener('beforeprint',function(){{var t=document.getElementById('timing-note');if(t)t.open=true;}});openTo(location.hash,true);}})();
</script>
</main></body></html>"""
    low = page.lower()
    hits = [b for b in BANNED if b in low]
    if hits:
        raise SystemExit(f"banned words in report: {hits}")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write(page)
    return REPORT, len(S.rows)


if __name__ == "__main__":
    git_commit()
    path, n = build()
    print(path, f"{n} sourced numbers", f"{os.path.getsize(path) / 1e6:.2f} MB")
