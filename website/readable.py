"""results/readable/: a page for each results file that the website quotes, with a graph and its results as tables.

Written by website/build.py. Every number is read from the results file that the page links to, so nothing here is typed by hand.
"""
import html
import os

from haulsight import dashboard as dash

OUT = os.path.join(dash.ROOT, "results", "readable")
SPLITS = ("seen_test", "unseen_test")
SCRIPT = {dash.FISHOUT: "haulsight/trust/outcomes.py", dash.EB: "haulsight/trust/errors.py", dash.CAL: "haulsight/trust/calibration.py", dash.SPC: "haulsight/trust/species.py",
          dash.FIN: "haulsight/trust/final_timing.py", dash.ADAPT: "haulsight/trust/adaptation_check.py", dash.PRIV: "haulsight/trust/privacy.py", dash.SUM: "event_pipeline.py",
          dash.ACC: "haulsight/trust/baseline.py", dash.SHOWSUM: "event_pipeline.py"}


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|:---|" + "---:|" * (len(head) - 1)] + ["| " + " | ".join(r) + " |" for r in rows])


def graph(marks, title):
    """The card's own graph as a picture that GitHub can show."""
    w, h = 720, 320; x, y = lambda v: 28 + v * (w - 56), lambda v: h - 24 - v * (h - 48); fill = ("#3d5163", "#67c4d1", "#ff8562", "#f6f5f4"); out = []
    for t, k, *m in marks:
        if t == "R":
            out.append(f'<rect x="{x(m[0]):.1f}" y="{y(m[3]):.1f}" width="{x(m[2]) - x(m[0]):.1f}" height="{y(m[1]) - y(m[3]):.1f}" fill="{fill[k]}"/>')
        elif t == "S":
            side = m[2] * (h - 48); out.append(f'<rect x="{x(m[0]):.1f}" y="{y(m[1]) - side:.1f}" width="{side:.1f}" height="{side:.1f}" fill="{fill[k]}"/>')
        elif t == "L":
            out.append(f'<polyline points="{" ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in m[0])}" fill="none" stroke="{fill[k]}" stroke-width="{2.5 if k else 1}"/>')
        elif t == "D":
            out.append(f'<circle cx="{x(m[0]):.1f}" cy="{y(m[1]):.1f}" r="5" fill="{fill[k]}"/>')
        else:
            out.append(f'<text x="{x(m[0]):.1f}" y="{y(m[1]):.1f}" text-anchor="{m[3]}" fill="#a7b4bf">{html.escape(m[2])}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Segoe UI,Arial,sans-serif" font-size="15"><title>{html.escape(title)}</title><rect width="{w}" height="{h}" rx="10" fill="#001222"/>{"".join(out)}</svg>\n'


def tables():
    look, f = dash.lookup, dash.fmt; at = lambda file, how, *k: f(look(file, list(k)), how)
    both = lambda file, how, *k: [at(file, how, "splits", s, *k) for s in SPLITS]; out = {}
    between = lambda file, how, *k: f"{at(file, how, *k, 0)} to {at(file, how, *k, 1)}"

    out[dash.FISHOUT] = [table(["Out of every 100 labelled fish", "Known cameras", "New cameras"], [[n, *both(dash.FISHOUT, "f1", "per_100_labelled_fish", k)] for n, k in (("Found, with the right name", "right_name"), ("Found, but given the wrong name", "wrong_name"), ("Missed", "missed"))]),
                         table(["Counted", "Known cameras", "New cameras"], [["Pictures", *both(dash.FISHOUT, "int", "images")], ["Labelled fish", *both(dash.FISHOUT, "int", "labelled_fish")]] + [[n, *both(dash.FISHOUT, "int", "counts", k)] for n, k in (("Right name", "right_name"), ("Wrong name", "wrong_name"), ("Missed", "missed"))]),
                         "Each labelled fish is counted once. A fish counts as found when the model's box overlaps its label by at least half."]

    r = ["models", "int8", "fish_rates"]; rows = []
    for k, n in (("missed", "Missed fish"), ("wrong_species", "Wrong name"), ("duplicate", "Second box on one fish"), ("localisation", "Right name, box misplaced"), ("class_and_loc", "Wrong name, box misplaced"), ("background", "Box with no fish")):
        key = f"{k}_per_100_labelled_fish"
        rows.append([n] + [f'{at(dash.EB, "f1", *r, s, "rates", key, "value")} ({between(dash.EB, "f1", *r, s, "rates", key, "ci_camera")})' for s in SPLITS] + ["yes" if look(dash.EB, [*r, "difference", key, "real_difference"]) else "no"])
    out[dash.EB] = [table(["Mistakes per 100 labelled fish", "Known cameras", "New cameras", "Confirmed difference"], rows), "The range in brackets is what each result could plausibly be, from resampling whole cameras. \"Confirmed\" means the range of the difference leaves out zero."]

    c = lambda s, *k: at(dash.CAL, "pct1", "splits", s, "detection_routing", "at", *k)
    out[dash.CAL] = [table(["Average gap between how sure it says it is and how often it is right", "Known cameras", "New cameras"], [["Before the correction", *both(dash.CAL, "pct1", "ece_before")], ["After the correction", *both(dash.CAL, "pct1", "ece_after")]]),
                     "**What checking the least sure results first would catch** (wrong names and false alarms)", table(["Share checked", "Known cameras", "New cameras", "At random"], [[k, c("seen_test", k, "caught"), c("unseen_test", k, "caught"), k] for k in ("5%", "10%", "20%")]),
                     "A fish that the model missed completely can't be caught this way."]
    for s, name in zip(SPLITS, ("Known cameras", "New cameras")):
        out[dash.CAL] += [f"**{name}, step by step, after the correction**", table(["How sure it said it was", "How often it was right", "Detections"], [[f"{f(b[0], 'pct0')} to {f(b[1], 'pct0')}", f(b[4], "pct1"), f(b[2], "int")] for b in look(dash.CAL, ["splits", s, "reliability_after"]) if b[2]])]

    rows = []
    for name in dash.FISH:
        v = lambda col: look(dash.SPC, {"row": {"model": "int8", "class": name}, "col": col}); row = ["Other fish" if name == "OTHER" else name]
        for s in ("seen", "unseen"):
            bad = str(v(f"{s}_flag")).startswith("unusable")
            row += ["not scored" if bad else f'{f(v(f"{s}_ap50"), "f3")} ({f(v(f"{s}_ap50_ci_camera_lo"), "f3")} to {f(v(f"{s}_ap50_ci_camera_hi"), "f3")})', f(v(f"{s}_support"), "int")]
        rows.append(row)
    o = lambda s: f'{at(dash.SPJ, "f3", "models", "int8", "overall", "mAP50", s, "value")} ({between(dash.SPJ, "f3", "models", "int8", "overall", "mAP50", s, "ci_camera")})'
    rows.append(["**All classes, people included**", o("seen_test"), "", o("unseen_test"), ""])
    cams = [at(dash.SPJ, "raw", "models", "int8", "n_cameras", s) for s in SPLITS]
    out[dash.SPC] = [table(["Fish", "Known cameras", "Examples", "New cameras", "Examples"], rows), "The score is mAP50, from 0 to 1, where 1 is perfect. The range in brackets is what each score could plausibly be. Scores that rest on few examples are uncertain.", f"The pictures come from {cams[0]} known and {cams[1]} new cameras. The overall score here comes from this project's own scorer, so it differs slightly from [the model scores](model-scores.md)."]

    cells = dash.timing_cells(lambda file, k, how: f(look(file, k), how), dash.derive)
    out[dash.FIN] = [table(["Where", "Model", *(t[1] for t in dash.TIMED)], [[where, model, *(v + (f" ({r})" if r else "") for _, v, r in row)] for where, model, row in cells]),
                     f'The middle of {at(dash.FIN, "raw", "settings", "processes")} runs of {at(dash.FIN, "raw", "settings", "pictures")} pictures each, with the lowest and highest run in brackets. Processor: {at(dash.FIN, "str", "machine", "cpu")}. All tests ran on a laptop, not on a small device or a vessel.']

    a = lambda *k: at(dash.ADAPT, "f3", *k); new, old = "new_cameras_1714", "seen_test_872"
    out[dash.ADAPT] = [table(["Score (mAP50, 0 to 1)", "New cameras", "Cameras it already knew"], [["Before", a("scores", "base", new, "mAP50"), a("scores", "base", old, "mAP50")]] + [[f"After 200 labelled pictures, run {i + 1}", a("scores", f"ft200_seed{i}", new, "mAP50"), a("scores", f"ft200_seed{i}", old, "mAP50")] for i in range(3)] + [["**Average of the three runs**", f'**{a(new + "_ft200_mean_mAP50")}**', f'**{a(old + "_ft200_mean_mAP50")}**']]),
                       f'Scored on {at(dash.ADAPT, "int", "image_counts", new)} pictures from new cameras and {at(dash.ADAPT, "int", "image_counts", old)} from cameras it knew. The full experiment, with 50 and 100 pictures too, is in [adaptation.md](../adaptation.md).']

    p = lambda s, k: f'{at(dash.PRIV, "pct1", "models", "int8", s, k, "value")} ({between(dash.PRIV, "pct1", "models", "int8", s, k, "ci_camera")})'
    out[dash.PRIV] = [table(["Labelled people", "Known cameras", "New cameras"], [["How many were tested", *(at(dash.PRIV, "int", "models", "int8", s, "labelled_people") for s in SPLITS)]] + [[n, *(p(s, k) for s in SPLITS)] for n, k in (("Not blurred at all", "not_blurred_at_all"), ("Less than half blurred", "less_than_half_blurred"), ("Less than 90% blurred", "less_than_90pct_blurred"))]),
                      "This is the automatic blur alone, in single pictures. The range in brackets is what each result could plausibly be. Don't use the automatic blur without a person checking it."]

    q = lambda how, k: at(dash.SUM, how, k); ev = look(dash.EVT, [])
    out[dash.SUM] = [table(["The clip", ""], [["Size of the video", q("f2", "video_size_mb") + " MB"], ["Size of the record", q("f2", "event_record_kb") + " KB"], ["Pictures in the clip", q("int", "frames_total")], ["Pictures processed", q("int", "frames_processed")], ["Simulated haul signal", f'{f(ev["haul_window_s"][0], "f1")} s to {f(ev["haul_window_s"][1], "f1")} s']]),
                     "**What the record asks a person to check**", table(["Fish", "Most often called", "Average confidence", "Same name in", "Why"], [[f"Track {r['track']}", r["label"], f(r["mean_conf"], "f2"), f(r["label_agreement"], "pct0") + " of its pictures", "; ".join(r["why"])] for r in ev["items_for_review"]]),
                     "This clip was made with an earlier compressed copy of the same trained model; the test scores and timings use the current copy. The haul signal is simulated. The whole record is in [event.json](../event/event.json)."]

    m = lambda how, which, s, k: at(dash.ACC, how, "metrics", f"{which}/{s}", k); names = (("fp32_pt", "Original (FP32, PyTorch)"), ("fp32_openvino", "Original, converted (FP32, OpenVINO)"), ("int8_openvino", "Compressed (INT8, OpenVINO)"))
    out[dash.ACC] = [table(["Overall score (mAP50, 0 to 1)", "Known cameras", "New cameras"], [[n, *(m("f3", w, s, "mAP50") for s in SPLITS)] for w, n in names]),
                     "**The stricter score** (mAP50-95, which also asks for tighter boxes)", table(["Model", "Known cameras", "New cameras"], [[n, *(m("f3", w, s, "mAP50-95") for s in SPLITS)] for w, n in names]),
                     table(["File size", ""], [["Original", at(dash.ACC, "f1", "size_mb", "fp32_openvino") + " MB"], ["Compressed", at(dash.ACC, "f1", "size_mb", "int8_openvino") + " MB"]]),
                     table(["Tested on", "Known cameras", "New cameras"], [["Pictures", *(at(dash.ACC, "int", "split_sizes", s, "images") for s in SPLITS)], ["Cameras", *(at(dash.ACC, "int", "split_sizes", s, "cameras") for s in SPLITS)]])]

    z = lambda how, k: at(dash.SHOWSUM, how, k); show = look(dash.SHOW, [])
    out[dash.SHOWSUM] = [table(["The clip", ""], [["Size of the record", z("f2", "event_record_kb") + " KB"], ["Pictures in the clip", z("int", "frames_total")], ["Pictures processed", z("int", "frames_processed")]] + [[f"{n} counted", f(v, "int")] for n, v in show["catch_counts"].items()] + [["Fish for a person to check", str(len(show["items_for_review"]))]]),
                         "This clip was made with an earlier compressed copy of the same trained model; the test scores and timings use the current copy. The haul signal is simulated. The whole record is in [event.json](../event_showcase/event.json)."]
    return out


def more():
    """Two results that the dashboard quotes and that have no card in the drawer."""
    look, f = dash.lookup, dash.fmt; v = lambda w, s: look(dash.ACC, ["metrics", f"{w}/{s}", "mAP50"]); bars = [["L", 0, [[0.2, 0.14], [1, 0.14]]]]
    for i, (w, n) in enumerate((("fp32_pt", "Original"), ("int8_openvino", "Compressed"))):
        for j, s in enumerate(SPLITS):
            x = 0.24 + i * 0.4 + j * 0.15; bars += [["R", j + 1, x, 0.14, x + 0.13, 0.14 + v(w, s) / 0.6 * 0.8], ["T", 0, x + 0.065, 0.16 + v(w, s) / 0.6 * 0.8, f(v(w, s), "f3"), "middle"]]
        bars.append(["T", 0, 0.38 + i * 0.4, 0.02, n, "middle"])
    show = look(dash.SHOW, []); (fish, n), = show["catch_counts"].items(); assert n == 1 and not show["items_for_review"]
    return [{"file": dash.ACC, "page": "results.html#scores", "title": "Overall scores of the model", "marks": bars,
             "fact": f'The original model scores {f(v("fp32_pt", SPLITS[0]), "f3")} out of 1 on cameras it knows and {f(v("fp32_pt", SPLITS[1]), "f3")} on new ones. Compressed, it scores {f(v("int8_openvino", SPLITS[0]), "f3")} and {f(v("int8_openvino", SPLITS[1]), "f3")}.'},
            {"file": dash.SHOWSUM, "page": "results.html#demo", "title": "The easy clip in the demo", "marks": None, "fact": f"One {fish.lower()} in clear view. The model counted it once and had nothing for a person to check."}]


def pages(cards, site):
    """{file name: text} for the pages, their graphs and a list of them."""
    made, body, lines = {}, tables(), []
    for c in [*cards, *more()]:
        name = dash.READABLE[c["file"]]; where = site + c["page"]; raw = "../" + c["file"].split("/", 1)[1]; script = SCRIPT[c["file"]]; assert os.path.exists(os.path.join(dash.ROOT, script)), script
        if c["marks"]:
            made[name + ".svg"] = graph(c["marks"], c["title"])
        made[name + ".md"] = "\n\n".join([f'# {c["title"]}', c["fact"], f'![{c["title"]}]({name}.svg)' if c["marks"] else "", "Teal is cameras the model knows, or the compressed model. Coral is new cameras." if any(m[1] == 2 for m in c["marks"] or []) else "", *body[c["file"]],
                                          f'---\n\n**On the website:** [read it with the other results]({where})  \n**Raw file:** [{os.path.basename(raw)}]({raw})  \n**Made by:** [{script}](../../{script})  \n[All the results](README.md)']).replace("\n\n\n\n\n\n", "\n\n").replace("\n\n\n\n", "\n\n") + "\n"
        lines.append(f'| [{c["title"]}]({name}.md) | {c["fact"]} | [{os.path.basename(raw)}]({raw}) |')
    made["README.md"] = "# Results you can read\n\nThe results that the website and the dashboard quote, with their tables. `python website/build.py` writes these pages from the raw files.\n\n| Result | In short | Raw file |\n|:---|:---|:---|\n" + "\n".join(lines) + "\n"
    return made
