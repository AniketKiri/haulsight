"""Step 6: the Trust Report, one self-contained HTML page built only from saved results files.

    python -m haulsight.trust.report            # -> reports/trust_report.html

Every number on the page is read from a file in results/trust/ through Sources.num(), which records the file,
the key path, the commit the run recorded and the commit that last changed the file, and links the number to
its row in the sources table at the end of the page. The charts are drawn here from the same files. The one photograph
is a still from the approved, blurred deck clip that is already public. The PDF is built by website/report_pdf.py.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd

from haulsight import dashboard as dash
from haulsight.trust.common import OUT, ROOT, git_commit

CSS = """
@font-face{font-family:LM;font-weight:400;src:url(data:font/woff2;base64,@R@) format("woff2")}
@font-face{font-family:LM;font-weight:700;src:url(data:font/woff2;base64,@B@) format("woff2")}
@font-face{font-family:LM;font-style:italic;src:url(data:font/woff2;base64,@I@) format("woff2")}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:#fff;color:#000;font:18px/1.5 LM,"Latin Modern Roman","CMU Serif",Georgia,serif;font-variant-numeric:lining-nums tabular-nums}
main{max-width:800px;margin:0 auto;padding:28px 24px 88px;counter-reset:s}
a{color:inherit;text-underline-offset:.18em;text-decoration-thickness:1px}:focus-visible{outline:2px solid #000;outline-offset:2px}
.toplinks{font-size:17px;margin:0 0 44px;display:flex;flex-wrap:wrap;gap:0 22px}.toplinks a{padding:10px 0;min-height:44px}
h1{font-size:34px;line-height:1.2;font-weight:400;text-align:center;margin:0 0 14px}.author{text-align:center;font-size:20px;margin:0 0 4px}.meta{text-align:center;font-size:16px;margin:0 0 34px}
.summary{margin:0 0 36px;padding:0 44px;font-size:17px}.summary h2:before{content:none}.summary h2{all:unset;counter-increment:none;display:block;text-align:center;font-weight:700;margin-bottom:6px}.summary p{margin:0 0 10px}
h2{font-size:25px;line-height:1.25;margin:52px 0 12px;counter-increment:s;counter-reset:u}h2:before{content:counter(s) "\\2003"}h2.x{counter-increment:none}h2.x:before{content:none}
h3{font-size:20px;line-height:1.3;margin:30px 0 8px;counter-increment:u}h2~h3:before{content:counter(s) "." counter(u) "\\2003"}
p{margin:0 0 12px;text-wrap:pretty}.small,.caption{font-size:16px}.caption{text-align:center;margin:8px 0 26px}.ci{font-size:.93em}.nw{white-space:nowrap}
a.n{text-decoration:underline dotted #777}a.n:hover{text-decoration-style:solid}tr.hit td{font-weight:700}
.toc{list-style:none;padding:0;margin:20px 0 0}.toc a{display:flex;justify-content:space-between;padding:7px 0;text-decoration:none}.toc a:hover{text-decoration:underline}
table{width:100%;border-collapse:collapse;border-top:1.6px solid #000;border-bottom:1.6px solid #000;font-size:16.5px;margin:14px 0 20px}
th,td{padding:5px 14px 5px 0;text-align:left;vertical-align:top}th:last-child,td:last-child{padding-right:0}thead tr:last-child th{border-bottom:1px solid #000;padding-bottom:7px}tbody tr:first-child td{padding-top:8px}tbody tr:last-child td{padding-bottom:8px}th{font-weight:400}
td.r,th.r{text-align:right}td.r{white-space:nowrap}
figure{margin:30px 0 8px}figure img{display:block;width:100%;height:auto}
.key{display:flex;justify-content:center;flex-wrap:wrap;gap:4px 28px;margin:18px 0 8px;font-size:16px}.key i{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}
.rg{display:grid;grid-template-columns:190px 1fr;gap:18px;align-items:center;font-size:16.5px}.rg .t{position:relative;height:34px;border-left:1px solid #000;background:repeating-linear-gradient(90deg,transparent 0 calc(25% - 1px),#ddd calc(25% - 1px) 25%)}
.rg s{position:absolute;height:2px}.rg em{position:absolute;width:10px;height:10px;border-radius:50%;margin:-4px 0 0 -5px}.nos{position:absolute;left:8px;top:14px;font-size:15px;line-height:1}.rg.ax .t{height:24px;border:0;border-top:1px solid #000;background:none;font-size:15px}.rg.ax .t span{position:absolute;transform:translateX(-50%)}.rg.ax .t span:first-child{transform:none}.rg.ax .t span:last-child{transform:translateX(-100%)}.axl{font-size:16px;text-align:center;margin:4px 0 0}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px 24px}.two svg{display:block;width:100%;height:auto;font:14px LM,Georgia,serif}
.warn{font-weight:700}ul{padding-left:26px}li{margin:6px 0}.ns{font-style:italic}.dirty{border:1px solid #000;padding:10px 14px}
.spnotes{list-style:none;padding:0;margin:-8px 0 16px;font-size:16px}.spnotes b{margin-right:6px}
summary{cursor:pointer;padding:10px 0;min-height:44px;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:.18em}
.sources{font-size:15px}.print-only{display:none}code{font:inherit;font-style:italic;overflow-wrap:anywhere}.scroll{overflow-x:auto}
@media(max-width:640px){main{padding:16px 18px 64px}h1{font-size:28px}.summary{padding:0}.two{grid-template-columns:1fr}.two svg{font-size:15px}.rg{grid-template-columns:1fr;gap:2px;padding-top:6px}.rg.ax>span{display:none}
 .sptable,.sptable tbody{display:block}.sptable thead{display:none}.sptable tr{display:block;border-bottom:1px solid #000;padding:8px 0}.sptable tr:last-child{border:0}.sptable tbody td,.sptable tbody tr:first-child td{display:flex;justify-content:space-between;gap:12px;padding:3px 0;text-align:right;white-space:normal}.sptable td:before{content:attr(data-l);text-align:left}.sptable td:first-child{display:block;text-align:left}.sptable td:first-child:before{content:none}}
@page{size:A4;margin:20mm}
@media print{body{font-size:11pt}main{max-width:none;padding:0}a.n,a{text-decoration:none}h2,h3{break-after:avoid}figure,.ranges,.two,tr{break-inside:avoid}.no-print{display:none!important}.print-only{display:block}s,em,.key i{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
"""
REPORT = os.path.join(ROOT, "reports", "trust_report.html")
AUTHOR = "Aniketkumar Hareshbhai Kiri"
BANNED = ("real-time", "realtime", "real time", "edge-deployed", "edge deployed", "raspberry", "succorfish")
FISH = ["Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi", "OTHER"]
SEEN, UNSEEN = dash.KNOWN, dash.NEW  # the two chart colours used on the site
SRC = os.path.join(ROOT, "website", "src")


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
        k = {"row": path[0], "col": path[1]} if f.endswith(".csv") else list(path)
        data = f'data-f="results/trust/{f}" data-k="{html.escape(json.dumps(k))}" data-fmt="{fmt}"'
        return link(text, n, f, key, data)

    def derived(self, op, label, formula, inputs):
        """A number computed from other numbers on the page (inputs are (file, path) pairs); op is one of dashboard.derive()."""
        full = [[f"results/trust/{f}", list(p)] for f, p in inputs]
        text = dash.derive(op, full)
        commits = sorted({self.lookup(f, p)[1] for f, p in inputs})
        n = self.add(label, text, "derived", formula, ", ".join(commits), text)
        return link(text, n, "derived", formula, f'data-f="derived" data-op="{op}" data-in="{html.escape(json.dumps(full))}"')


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


def link(text, n, f, key, data):
    return f'<a class="n" {data} href="#src-{n}" title="{html.escape(f)} › {html.escape(key)}">{html.escape(text)}</a>'


def b64(*path):
    return base64.b64encode(open(os.path.join(SRC, *path), "rb").read()).decode()


KEY = f'<p class="key"><span><i style="background:{SEEN}"></i>Seen cameras</span><span><i style="background:{UNSEEN}"></i>Unseen cameras</span></p>'


def ranges(alt, rows, top, axis):
    """One line per row: a dot for the result and a line for its camera interval, seen above unseen."""
    out = []
    for name, *pair in rows:
        marks = ""
        for i, v in enumerate(pair):
            if v is None:
                marks += f'<span class="nos" style="color:{UNSEEN}">not scored</span>'
                continue
            col, y = (SEEN, UNSEEN)[i], (8, 21)[i]
            marks += (f'<s style="top:{y}px;left:{v[1] / top * 100:.2f}%;width:{(v[2] - v[1]) / top * 100:.2f}%;background:{col}"></s>'
                      f'<em style="top:{y}px;left:{v[0] / top * 100:.2f}%;background:{col}"></em>')
        out.append(f'<div class="rg"><span>{name}</span><div class="t">{marks}</div></div>')
    ticks = "".join(f'<span style="left:{k * 25}%">{top * k / 4:g}</span>' for k in range(5))
    return f'<div class="ranges" role="img" aria-label="{alt}">{KEY}{"".join(out)}<div class="rg ax"><span></span><div class="t">{ticks}</div></div><p class="axl">{axis}</p></div>'


def chart(title, xl, yl, lines):
    """A small line chart. lines: (points as fractions, colour, width, dash, dots)."""
    X, Y = lambda v: 46 + v * 300, lambda v: 250 - v * 220
    s = f'<svg viewBox="0 0 360 300" role="img" aria-label="{html.escape(title)}: {html.escape(yl)} against {html.escape(xl)}">'
    s += f'<text x="46" y="16" font-weight="700">{title}</text>'
    for k in range(5):
        v = k / 4
        s += (f'<path d="M46 {Y(v):.1f}H346" stroke="{"#000" if k == 0 else "#ddd"}" stroke-width=".7"/><text x="40" y="{Y(v) + 4:.1f}" text-anchor="end">{k * 25}</text>'
              f'<text x="{X(v):.1f}" y="267" text-anchor="middle">{k * 25}</text>')
    s += f'<path d="M46 30V250" stroke="#000" stroke-width=".7"/><text x="196" y="288" text-anchor="middle">{xl}</text><text transform="translate(12 140) rotate(-90)" text-anchor="middle">{yl}</text>'
    for pts, col, w, d, dots in lines:
        s += f'<path d="M{"L".join(f"{X(a):.1f} {Y(b):.1f}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="{w}"{f""" stroke-dasharray="{d}" """ if d else ""}/>'
        s += "".join(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="2.6" fill="{col}"/>' for a, b in pts) if dots else ""
    return s + "</svg>"


def reliability_charts(cal):
    bins = lambda s, k: [(b[3], b[4]) for b in cal["splits"][s][f"reliability_{k}"] if b[2] >= 30]
    return KEY + '<div class="two">' + "".join(
        chart(t, "Confidence (%)", "Correct (%)", [([(0, 0), (1, 1)], "#555", 1, "3 3", False), (bins("seen_test", k), SEEN, 1.8, "", True), (bins("unseen_test", k), UNSEEN, 1.8, "", True)])
        for t, k in (("Before rescaling", "before"), ("After rescaling", "after"))) + "</div>"


def review_charts(cal, out):
    parts = []
    for s, t, col in (("seen_test", "Seen cameras", SEEN), ("unseen_test", "Unseen cameras", UNSEEN)):
        r = cal["splits"][s]["detection_routing"]; share = r["errors"] / r["items"]
        curve = [(i / 100, v) for i, v in enumerate(out["splits"][s]["review_curve_caught_at_percent"])]
        for f in ("5%", "10%", "20%"):  # the curve and the table must be the same result
            assert abs(curve[int(f[:-1])][1] - r["at"][f]["caught"]) < 1e-9, (s, f)
        parts.append(chart(t, "Detections reviewed (%)", "Errors caught (%)", [([(0, 0), (1, 1)], "#555", 1, "5 3", False), ([(0, 0), (share, 1), (1, 1)], "#555", 1.2, "1.5 3", False), (curve, col, 2, "", False)]))
    return '<div class="two">' + "".join(parts) + "</div>"


def build():
    S = Sources(); N = S.num
    eb = S.load("error_buckets.json"); sp = S.load("species.csv")
    outf = "fish_outcomes_int8.json"; oj = S.load(outf)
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
    loss_unseen_val = am["fp32_openvino/unseen_test"]["mAP50"] - am["int8_openvino/unseen_test"]["mAP50"]
    assert loss_unseen_val < 0.0001
    loss_seen = S.derived("diff_f3", "INT8 loss vs FP32 OpenVINO, seen", "fp32_openvino/seen_test mAP50 − int8_openvino/seen_test mAP50 (baseline_accuracy_clean.json)",
                          [(acc, ("metrics", "fp32_openvino/seen_test", "mAP50")), (acc, ("metrics", "int8_openvino/seen_test", "mAP50"))])
    loss_unseen = S.derived("diff_below_0.0001", "INT8 loss vs FP32 OpenVINO, unseen cameras",
                            "fp32_openvino/unseen_test mAP50 − int8_openvino/unseen_test mAP50 (baseline_accuracy_clean.json)",
                            [(acc, ("metrics", "fp32_openvino/unseen_test", "mAP50")), (acc, ("metrics", "int8_openvino/unseen_test", "mAP50"))])
    ad = "adaptation_check.json"

    trip = lambda row, side: None if str(row[f"{side}_flag"]).startswith("unusable") else [row[f"{side}_ap50"], row[f"{side}_ap50_ci_camera_lo"], row[f"{side}_ap50_ci_camera_hi"]]
    sp_rows = [("Other fish" if c == "OTHER" else c, trip(sp8.loc[c], "seen"), trip(sp8.loc[c], "unseen")) for c in FISH]
    sec1 = f"""
<p>The score used here is <b>mAP50</b>: how well the model's boxes match the labelled boxes, from 0 to 1, counting a box as
right when it overlaps the label by at least half and names the right class. It is not the COCO-style AP that the Fishnet
authors published, so the two must not be compared.</p>
<table><thead><tr><th>mAP50, compressed model</th><th class="r">Score</th><th class="r">Camera interval<sup><a href="#fn1">1</a></sup></th></tr></thead><tbody>
<tr><td>Seen cameras</td><td class="r">{v('int8_openvino', 'seen_test')}</td><td class="r">{ci(spj, ('models', 'int8', 'overall', 'mAP50', 'seen_test', 'ci_camera'))}</td></tr>
<tr><td>Unseen cameras</td><td class="r">{v('int8_openvino', 'unseen_test')}</td><td class="r">{ci(spj, ('models', 'int8', 'overall', 'mAP50', 'unseen_test', 'ci_camera'))}</td></tr>
<tr><td>Drop on unseen cameras<sup><a href="#fn1">1</a></sup></td><td class="r">{N(spj, ('models', 'int8', 'overall', 'mAP50', 'drop', 'value'))}</td><td class="r">{ci(spj, ('models', 'int8', 'overall', 'mAP50', 'drop', 'ci_camera'))}</td></tr>
</tbody></table>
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
{ranges("Chart of mAP50 for each fish species on seen and unseen cameras, with camera intervals", sp_rows, 1, "mAP50 (INT8 model). The dot is the score and the line is its 95% camera interval.")}
<p class="caption"><b>Figure 2.</b> Score by fish species. Source: species.csv.</p>
<table class="sptable"><thead><tr><th>Class</th><th class="r">Boxes, seen</th><th class="r">Boxes, unseen</th><th class="r">mAP50 seen</th>
<th class="r">mAP50 unseen</th><th class="r">Drop (camera interval)</th><th>Drop is</th></tr></thead>
<tbody>{species_table}</tbody></table>
{species_notes}
<p>For fish species, only the Yellowfin tuna drop is clear: its camera interval excludes zero. The drop for people (Human)
is also clear. For the other classes the interval includes zero, so the drop is uncertain. Opah has only {N('species.csv', ({'model': 'int8', 'class': 'Opah'}, 'unseen_support'), 'int')} boxes on unseen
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
{reliability_charts(S.load(cal))}
<p class="caption"><b>Figure 3.</b> Reliability of the INT8 model, for bins with at least 30 detections. The dashed line is perfect. Source: calibration_routing_int8.json.</p>

<h3>Sending the least confident detections to a person</h3>
<p>Sending the least confident 10% of detections to a reviewer catches {r10('seen_test')} of wrong-species and false
detections on seen cameras (camera interval {r10ci('seen_test')}) and {r10('unseen_test')} on unseen cameras
({r10ci('unseen_test')}), against {rand10} for random review. The dotted line is the best possible: every reviewed
detection an error.</p>
{review_charts(S.load(cal), oj)}
<p class="caption"><b>Figure 4.</b> Detection-level review, INT8 model. The dashed line is random review. Missed fish are not counted here. Source: fish_outcomes_int8.json.</p>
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
    short = ("Missed", "Wrong species", "Duplicate", "Box in wrong place", "Wrong species and place", "Nothing there")
    cell = lambda s, k: [(q := eb["models"]["int8"]["fish_rates"][s]["rates"][f"{k}_per_100_labelled_fish"])["value"], *q["ci_camera"]]
    err_marks = [(n, cell("seen_test", k), cell("unseen_test", k)) for n, k in zip(short, labels)]
    o100 = lambda s, k: N(outf, ("splits", s, "per_100_labelled_fish", k), "int", label=f"of 100 labelled fish: {k}, {s}")
    fcp = N(outf, ("splits", "unseen_test", "fish_called_person"), "raw", label="labelled fish the model called people, unseen_test")
    pcf = N(outf, ("splits", "unseen_test", "person_called_fish"), "raw", label="labelled people the model called a fish, unseen_test")
    sec3 = f"""
<p>Every mistake on a fish was put in one bucket, at the confidence the counting pipeline uses (0.25). Rates are per 100
labelled fish: {N(ebf, fr8 + ('seen_test', 'labelled_fish'), 'raw')} on seen cameras and
{N(ebf, fr8 + ('unseen_test', 'labelled_fish'), 'raw')} on unseen ones. A difference is confirmed only when its camera interval
excludes zero.</p>
{ranges("Chart of errors per 100 labelled fish by error type, on seen and unseen cameras, with camera intervals", err_marks, 60, "Errors per 100 labelled fish (INT8 model). The dot is the rate and the line is its 95% camera interval.")}
<p class="caption"><b>Figure 5.</b> Errors on fish. Source: error_buckets.json.</p>
<table><thead><tr><th>Error</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th><th class="r">Unseen minus seen</th><th>Difference</th></tr></thead>
<tbody>{''.join(err_rows)}</tbody></table>
<p><b>Wrong species rises from {rate('seen_test', 'wrong_species')} to {rate('unseen_test', 'wrong_species')} per 100 labelled fish
on unseen cameras (difference {dif('wrong_species')[0]}, interval {dif('wrong_species')[1]}).</b> Wrong species with the box in
the wrong place also rises, from {rate('seen_test', 'class_and_loc')} to {rate('unseen_test', 'class_and_loc')} (difference
{dif('class_and_loc')[0]}, interval {dif('class_and_loc')[1]}). These are the only two confirmed differences.</p>
<p>Missed fish are the largest group ({rate('seen_test', 'missed')} per 100 labelled fish on seen and
{rate('unseen_test', 'missed')} on unseen cameras), with no confirmed difference between seen and unseen cameras.</p>
<h3>What happened to each labelled fish</h3>
<table><thead><tr><th>Out of every 100 labelled fish</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th></tr></thead><tbody>
<tr><td>Found, with the right species</td><td class="r">{o100('seen_test', 'right_name')}</td><td class="r">{o100('unseen_test', 'right_name')}</td></tr>
<tr><td>Found, but given the wrong name</td><td class="r">{o100('seen_test', 'wrong_name')}</td><td class="r">{o100('unseen_test', 'wrong_name')}</td></tr>
<tr><td>Missed</td><td class="r">{o100('seen_test', 'missed')}</td><td class="r">{o100('unseen_test', 'missed')}</td></tr></tbody></table>
<p>The {rate('unseen_test', 'wrong_species')} wrong-species rate leaves out {fcp} fish that the model called people and counts {pcf} person it
called a fish; the {o100('unseen_test', 'wrong_name')} in this table, also used on the main site, counts every labelled fish once.</p>
<h3>Extra boxes</h3>
<p>Duplicates and boxes on nothing are extra detections rather than missing ones, so they are also given per 100
fish detections ({N(ebf, fr8 + ('seen_test', 'fish_detections_kept'), 'raw')} and
{N(ebf, fr8 + ('unseen_test', 'fish_detections_kept'), 'raw')} kept detections):</p>
<table><thead><tr><th>Error</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th><th class="r">Unseen minus seen</th><th>Difference</th></tr></thead>
<tbody>{''.join(det_rows)}</tbody></table>
<p class="small">The buckets say what kind of mistake happened, not why. A sample of 60 errors has been tagged with
possible causes, but the tags have not been checked yet, so they are not used here.</p>"""

    # ---------------- 4. fit ----------------
    ft = "final_timing.json"
    local = lambda pairs: [(f.rsplit("/", 1)[-1], tuple(k)) for f, k in pairs]
    cell = lambda f, k, how: N(ft, tuple(k), how)
    between = lambda op, pairs: S.derived(op, "lowest to highest of 10 runs, " + " ".join(pairs[0][1][1::2]), "lowest and highest run (final_timing.json)", local(pairs))
    timed = "".join(f"<tr><td>{where}</td><td>{model}</td>" + "".join(f'<td class="r">{v}' + (f'<br><span class="ci">{r}</span>' if r else "") + "</td>" for _, v, r in cells) + "</tr>"
                    for where, model, cells in dash.timing_cells(cell, between))
    speed = lambda w, k, name: S.derived("speedup_about", f"INT8 speed-up, {w}, {name}", "original median / compressed median, rounded down", local(dash.faster(w, k)))
    setting = S.load(ft)
    sec4 = f"""
<p>“Small computer” is tested here only by limiting a laptop: no small device was used.</p>
<p>The model file shrinks from {N(acc, ('size_mb', 'fp32_openvino'), 'f2')} MB (original, FP32) to {N(acc, ('size_mb', 'int8_openvino'), 'f2')} MB (compressed, INT8).</p>
<table><thead><tr><th>Where</th><th>Model</th>{''.join(f'<th class="r">{t[1]}</th>' for t in dash.TIMED)}</tr></thead><tbody>
{timed}
</tbody></table>
<p>Each row is the median of 10 runs of 100 images at 640 px on 1 thread; the small range is the lowest to the highest run. “Model only” is the model by itself. “Whole step” also decodes and
resizes the image and sorts the results; reading the file and drawing boxes are not timed. “Slowest 5%” is the 95th percentile of the whole step. Peak memory is the whole process, measured the same way in every row.</p>
<p>On the laptop INT8 is {speed('laptop', 'model_ms', 'model only')} faster for the model alone and {speed('laptop', 'whole_ms', 'whole step')} for the whole step. In Docker it is
{speed('docker', 'model_ms', 'model only')} and {speed('docker', 'whole_ms', 'whole step')}. An earlier claim of 2.4× did not reproduce.</p>
<p>All tests ran on a laptop, not on a small device or a vessel. The Docker rows were limited to 1 CPU and 1 GB of memory
({html.escape(setting['settings']['docker_limits'])}, no network) on the laptop's {html.escape(setting['machine']['cpu'])}.
These limits are emulated: the processor is still the laptop's, so these times may not match a small device.</p>
<p>How many camera streams one box could handle: <b>NOT MEASURED</b>.</p>"""

    # ---------------- 5. limitations ----------------
    pv = lambda s: N("privacy.json", ("models", "int8", s, "not_blurred_at_all", "value"), "pct1", label=f"privacy: not blurred, {s}")
    sec5 = f"""
<ul>
<li><b>Public data only.</b> Everything here uses the public Fishnet images (CC BY-SA 4.0). There is no vessel partner and no
private footage.</li>
<li><b>Sensors are simulated.</b> Any sensor data in the wider HaulSight project is simulated, not recorded.</li>
<li><b>Emulated limits on a laptop CPU.</b> The 1 CPU / 1 GB figures limit a laptop in software; they are not measurements on
a small device. Speed was measured on a laptop. It has not been tested on a small device or on a vessel.</li>
<li><b>Two compressed copies.</b> The clips and example pictures were made with an earlier compressed copy of the same trained model. The test scores and timings use the current copy. The two give slightly different results.</li>
<li><b>Counting is not validated.</b> No fish counts were checked against a true count.</li>
<li><b>No sizes.</b> It doesn’t estimate weight or length.</li>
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

    css = CSS
    for k, f in (("@R@", "lm-regular"), ("@B@", "lm-bold"), ("@I@", "lm-italic")):
        css = css.replace(k, b64("fonts", f + ".woff2"))
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="author" content="{AUTHOR}">
<title>HaulSight Trust Report</title>
<style>{css}</style></head><body><main>
<nav class="toplinks no-print" aria-label="Site"><a href="../docs/index.html">HaulSight main site</a><a href="../docs/results.html">Technical dashboard</a><a href="trust_report.pdf">This report as a PDF</a></nav>
<h1>HaulSight Trust Report</h1>
<p class="author">{AUTHOR}</p>
<p class="meta">Built {now} from saved results at commit <code>{html.escape(head[:12])}</code>. Every underlined number links to its source file.</p>
{'<p class="dirty">Warning: results/trust has uncommitted changes, so some numbers may not match any commit.</p>' if dirty_results else ''}
<div class="summary"><h2>Summary</h2>{summary}</div>
<figure><img src="data:image/jpeg;base64,{b64("media", "deck.jpg")}" width="1280" height="748" alt="A recorded picture of a fishing-boat deck. A box marks an albacore tuna with the name and confidence the model gave it. Areas where crew stood are blurred."></figure>
<p class="caption"><b>Figure 1.</b> One frame from a camera not seen in training, with the compressed model's box. It is an easy example chosen by hand. Fishnet image, CC BY-SA 4.0; people blurred.</p>
<div class="scores"><h3>Two sets of scores</h3>
<table><thead><tr><th>Model</th><th class="r">Seen cameras</th><th class="r">Unseen cameras</th></tr></thead><tbody>
<tr><td><b>Original model</b> (full precision, FP32, PyTorch): the scores usually quoted for HaulSight</td><td class="r">{v('fp32_pt', 'seen_test')}</td><td class="r">{v('fp32_pt', 'unseen_test')}</td></tr>
<tr><td><b>Compressed model</b> (INT8, OpenVINO): the model this page tests</td><td class="r">{v('int8_openvino', 'seen_test')}</td><td class="r">{v('int8_openvino', 'unseen_test')}</td></tr>
</tbody></table>
<p class="small">Both rows are mAP50 from the Ultralytics validator on the same test images. “Seen” cameras also appear in the
training images; “unseen” cameras never do. This page tests the compressed model because it is the one sized to run on a
small computer, so its figures are slightly lower than the original model's on seen cameras. Intervals, the drop and the
species figures come from this project's own scorer<sup><a href="#fn1">1</a></sup>.</p></div>
<h3 class="no-print">Contents</h3><ol class="toc no-print"><li><a href="#s1">1&emsp;How good is it?</a></li><li><a href="#s2">2&emsp;Does it know when it is wrong?</a></li><li><a href="#s3">3&emsp;Where does it fail?</a></li><li><a href="#s4">4&emsp;Will it fit on a small computer?</a></li><li><a href="#s5">5&emsp;Limitations</a></li><li><a href="#sources">Sources</a></li></ol>
<h2 id="s1">How good is it?</h2>{sec1}
<h2 id="s2">Does it know when it is wrong?</h2>{sec2}
<h2 id="s3">Where does it fail?</h2>{sec3}
<h2 id="s4">Will it fit on a small computer?</h2>{sec4}
<h2 id="s5">Limitations</h2><div class="limits">{sec5}</div>
<h3>Not done yet</h3><div class="future">{future}</div>
<h2 class="x" id="sources">Sources</h2>
<p class="small">Each number above, the results file and key it was read from, the commit the run recorded (“-dirty” means
the code had uncommitted changes when that run was made) and the commit that last changed the file. Charts are drawn from the
same files. Built with <code>python -m haulsight.trust.report</code>.</p>
<p class="small">Every time on this page comes from one run, results/trust/final_timing.json. Earlier timing files (baseline.json, speedup.json and docker_check.json) are kept in the project but are no longer used here.</p>
<p class="print-only small"><b>Sources table:</b> left out of the printed page for length. The HTML version of this report
(reports/trust_report.html) lists every number with its results file, key and commits.</p>
<details id="sources-table" class="no-print"><summary>Sources table: the file, key and commits behind each of the {len(S.rows)} numbers</summary>
<div class="scroll"><table class="sources"><thead><tr><th class="r">#</th><th>Value</th><th>File</th><th>Key</th><th>Run commit</th><th>File commit</th></tr></thead>
<tbody>{src_rows}</tbody></table></div></details>
<script>
(function(){{function openTo(h,scroll){{if(!h||h.length<2)return;var el=document.getElementById(decodeURIComponent(h.slice(1)));if(!el)return;
var d=el.closest('details');while(d){{d.open=true;d=d.parentElement&&d.parentElement.closest('details');}}
if(scroll)el.scrollIntoView({{block:'center'}});}}
document.addEventListener('click',function(e){{var a=e.target.closest&&e.target.closest('a[href^="#"]');if(!a)return;var h=a.getAttribute('href');
var el=document.getElementById(h.slice(1));if(el&&el.closest('details')){{e.preventDefault();openTo(h,true);if(history.pushState)history.pushState(null,'',h);
el.classList.add('hit');setTimeout(function(){{el.classList.remove('hit')}},1800);}}}});
window.addEventListener('hashchange',function(){{openTo(location.hash,true);}});
openTo(location.hash,true);}})();
</script>
</main></body></html>"""
    page = re.sub(r"<table>(.*?)</table>", r'<div class="scroll" tabindex="0" role="region" aria-label="Table"><table>\1</table></div>', page, flags=re.S)  # wide tables scroll on a phone
    low = page.lower()
    hits = [b for b in BANNED if b in low]
    if hits:
        raise SystemExit(f"banned words in report: {hits}")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8", newline="\n").write(page)
    return REPORT, len(S.rows)


def main():
    git_commit()
    path, n = build()
    print(path, f"{n} sourced numbers", f"{os.path.getsize(path) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
