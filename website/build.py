"""Builds the public site into docs/ from the results files. No number is typed in by hand.

    python website/build.py            # docs/index.html and its fonts and footage
    python website/build.py --all      # the reports (web and PDF) and docs/results.html as well (needs pdflatex)

website/src/index.html holds the wording. [[file>key>key|format]] is filled in from a results file and written as
<span class="n" data-f data-k data-fmt>, so tests/test_site.py can read the file again and check it.
"""
import csv
import html
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DOCS = os.path.join(ROOT, "website", "src"), os.path.join(ROOT, "docs")
sys.path.insert(0, ROOT)
from haulsight import dashboard as dash  # noqa: E402

OUTCOMES = "results/trust/fish_outcomes_int8.json"
SHOW = dash.SHOW  # event_pipeline.py on the clip in the picture, frames 3 to 23, exactly as it came out
FILES = {"acc": dash.ACC, "base": dash.BASE, "cal": dash.CAL, "eb": dash.EB, "spj": dash.SPJ, "priv": dash.PRIV, "adapt": dash.ADAPT,
         "dock": dash.DOCK, "spd": dash.SPD, "fin": dash.FIN, "show": SHOW, "sum": dash.SUM, "evt": dash.EVT, "out": OUTCOMES}
TOKEN = re.compile(r"\[\[([^\]|]+)\|(\w+)(\|plain)?\]\]")
SPLITS = ("seen_test", "unseen_test")


def source(path):
    """'acc>size_mb>int8_openvino' -> (results file, key)"""
    a, *k = path.split(">")
    if a == "time":  # the published laptop timing, one place to change
        return dash.TIME[k[0]]
    if a == "sp":
        return dash.SPC, {"row": {"model": "int8", "class": k[0]}, "col": k[1]}
    return FILES[a], [int(x) if x.isdigit() else x for x in k]


def value(path, f):
    return dash.fmt(dash.lookup(*source(path)), f)


def span(path, f):
    file, key = source(path)
    return f'<span class="n" data-f="{file}" data-k="{html.escape(json.dumps(key))}" data-fmt="{f}">{html.escape(value(path, f))}</span>'


def derived(op, inputs):
    return f'<span class="n" data-f="derived" data-op="{op}" data-in="{html.escape(json.dumps(inputs))}">{html.escape(dash.derive(op, inputs))}</span>'


def data():
    """The numbers the charts, the fish timeline and the calculator use."""
    look = dash.lookup
    rows = list(csv.DictReader(open(os.path.join(ROOT, dash.BOX), encoding="utf-8")))
    frames, letter = sorted({int(r["frame"]) for r in rows}), {"Albacore": "A", "Yellowfin tuna": "Y", "Bigeye tuna": "B"}
    tracks = sorted({int(float(r["track"])) for r in rows if r["track"]})
    strips = ["".join({int(r["frame"]): letter[r["label"]] for r in rows if r["track"] and int(float(r["track"])) == t}.get(f, ".") for f in frames) for t in tracks]
    assert set(strips[0]) == {"A", "B", "Y", "."} and all(set(s) == {"A", "."} for s in strips[1:]), "the text on the page says so"
    hundred = [[round(look(OUTCOMES, ["splits", s, "per_100_labelled_fish", k])) for k in ("right_name", "wrong_name", "missed")] for s in SPLITS]
    assert all(sum(h) == 100 for h in hundred), hundred
    rates = look(dash.EB, ["models", "int8", "fish_rates"])
    tri = lambda s, k: [round(x, 4) for x in (rates[s]["rates"][k]["value"], *rates[s]["rates"][k]["ci_camera"])]
    errors = []
    for k, n in (("missed", "Missed fish"), ("wrong_species", "Wrong name"), ("duplicate", "Second box on one fish"), ("localisation", "Right name, box misplaced"),
                 ("class_and_loc", "Wrong name, box misplaced"), ("background", "Box with no fish")):
        k += "_per_100_labelled_fish"
        errors.append({"n": n, "a": tri("seen_test", k), "b": tri("unseen_test", k), "t": "Confirmed rise" if rates["difference"][k]["real_difference"] else ""})
    assert [e["n"] for e in errors if e["t"]] == ["Wrong name", "Wrong name, box misplaced"]
    species, low = [], look(dash.SPJ, ["low_support_below"])
    for r in csv.DictReader(open(os.path.join(ROOT, dash.SPC), encoding="utf-8")):
        if r["model"] != "int8" or r["class"] == "Human":
            continue
        g = lambda p: [round(float(r[f"{p}_ap50" + x]), 3) for x in ("", "_ci_camera_lo", "_ci_camera_hi")]
        unusable = r["unseen_flag"].startswith("unusable"); few = min(int(r["seen_support"]), int(r["unseen_support"])) < low
        species.append({"n": "Other fish" if r["class"] == "OTHER" else r["class"], "a": g("seen"), "b": None if unusable else g("unseen"),
                        "t": "Clear drop" if not unusable and float(r["ap50_drop_ci_camera_lo"]) > 0 else "Few examples" if few else ""})
    assert [s["n"] for s in species if s["t"] == "Clear drop"] == ["Yellowfin tuna"]
    rule = []  # the pipeline's review rule applied to what it had seen of each fish so far: "." under 3 frames, "P" ask a person, "a" accept
    for t in tracks:
        seen, now, out = [], ".", {}
        for r in (r for r in rows if r["track"] and int(float(r["track"])) == t):
            seen.append((r["label"], float(r["confidence"]))); names = [n for n, _ in seen]; k = len(seen)
            now = "." if k < 3 else "P" if sum(c for _, c in seen) / k < 0.5 or max(map(names.count, names)) / k < 0.7 else "a"; out[int(r["frame"])] = now
        now, line = ".", ""
        for f in frames:
            now = out.get(f, now); line += now
        rule.append(line)
    assert [x[-1] for x in rule] == ["P", "a", "a"], "the text on the page says so"
    return {"strips": strips, "rule": rule, "clip": look(dash.SUM, ["video_size_mb"]), "rec": look(dash.SUM, ["event_record_kb"]), "hundred": hundred, "errors": errors, "species": species,
            "reliability": [[[round(b[3], 3), round(b[4], 3)] for b in look(dash.CAL, ["splits", s, "reliability_after"]) if b[2] >= 30] for s in SPLITS],
            "curve": [[round(x, 4) for x in look(OUTCOMES, ["splits", s, "review_curve_caught_at_percent"])] for s in SPLITS]}


EXAMPLES, SHORT = "results/showcase/examples.json", lambda n: "Other species" if n == "OTHER" else n.replace(" tuna", "")


def tags(e):
    """Where each word goes: a few pixels above or below its box, at a place that keeps it clear of the other boxes and words at the smallest size shown (335 px wide)."""
    x, y, w, h = e["crop"]; done, out = [], []; boxes = [((f["box"][0] - x) / w * 100, (f["box"][1] - y) / h * 100, (f["box"][2] - x) / w * 100, (f["box"][3] - y) / h * 100) for f in e["found"]]
    boxes = [(max(a, 0), max(b, 0), min(c, 100), min(d, 100)) for a, b, c, d in boxes]; hit = lambda p, q: max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    for f, (a, b, c, d) in zip(e["found"], boxes):
        wide, high = (7.6 * len(f"{f['result']} · {SHORT(f['said'] or f['label'])}" + (" 00%" if f["said"] else "")) + 18) / 3.35, 12.5; best = None
        for up, side in ((False, 0), (True, 0), (False, 1), (True, 1)):       # above the box, below it, then one line further away
            t = d + 1 + side * (high + 1) if up else b - high - 1 - side * (high + 1)
            for k in range(0, 21):
                left = min(max(a + (c - a - wide) * k / 20 if c - a > wide else a - (wide - c + a) * k / 20, 0), 100 - wide); r = (left, t, left + wide, t + high)
                cost = sum(hit(r, q) for q in done) * 6 + sum(hit(r, q) for q in boxes) + (1e4 if t < 0 or t + high > 100 else 0) + side * 40 + k * .2
                if best is None or cost < best[0]: best = (cost, r, f"top:calc({d:.2f}% + {4 + side * 30}px)" if up else f"bottom:calc({100 - b:.2f}% + {4 + side * 30}px)")
        done.append(best[1]); r = best[1]; out.append(f"{'left' if r[0] + r[2] <= 100 else 'right'}:{(r[0] if r[0] + r[2] <= 100 else 100 - r[2]):.1f}%;{best[2]}")
    return boxes, out


def photos():
    """The example pictures: files from website/example_pictures.py; every box, name and percentage from examples.json."""
    head = {"right": "Right", "wrong": "Wrong name", "missed": "Missed"}; out = {}
    for name, e in dash.load(EXAMPLES).items():
        boxes, at = tags(e); marks = ""
        for i, (f, b, t) in enumerate(zip(e["found"], boxes, at)):
            sure = f' <span class="n" data-f="{EXAMPLES}" data-k="{html.escape(json.dumps([name, "found", i, "confidence"]))}" data-fmt="pct0">{dash.fmt(f["confidence"], "pct0")}</span>' if f["said"] else ""
            marks += f'<i class="bx {f["result"]}" style="left:{b[0]:.2f}%;top:{b[1]:.2f}%;width:{b[2] - b[0]:.2f}%;height:{b[3] - b[1]:.2f}%"></i><b class="{f["result"]}" style="{t}">{f["result"].capitalize()} · {SHORT(f["said"] or f["label"])}{sure}</b>'
        title = head[name.split("-")[1]] if e["group"] != "more" else f'Camera <span class="n" data-f="{EXAMPLES}" data-k="{html.escape(json.dumps([name, "camera"]))}" data-fmt="raw">{e["camera"]}</span>'
        w, h = e["crop"][2:]
        out.setdefault(e["group"], {})[name] = (f'<figure class="ph"><button type="button" class="pic1" aria-label="Open this picture larger: {html.escape(e["line"])}"><img src="img/photos/{name}.webp" width="{w}" height="{h}" loading="lazy" decoding="async" alt="Ship’s deck from above. {html.escape(e["line"])}">{marks}</button>'
                                               f'<figcaption><b>{title}</b>{html.escape(e["line"])}</figcaption></figure>')
    strip = lambda g, tag, order: f'<div class="strip" id="ph-{g}" role="group" aria-label="{tag}"{" hidden" if g != "known" else ""}>{"".join(out[g][n] for n in order)}</div>'
    three = lambda g: [f"{g}-{k}" for k in ("right", "wrong", "missed")]
    return strip("known", "Pictures from cameras it knows", three("known")) + strip("new", "Pictures from new cameras", three("new")), strip("more", "More real pictures, all from new cameras", list(out["more"]))


def timing():
    """Every timing, one row per run condition."""
    td = lambda lab, x: f'<td data-l="{lab}"><span>{x}</span></td>'
    num = lambda f, k, how: f'<span class="n" data-f="{f}" data-k="{html.escape(json.dumps(k))}" data-fmt="{how}">{html.escape(dash.fmt(dash.lookup(f, k), how))}</span>'
    body = "".join("<tr>" + td("Where", where) + td("Model", model) + "".join(td(k, v + (f"<small>{r}</small>" if r else "")) for k, v, r in cells) + "</tr>"
                   for where, model, cells in dash.timing_cells(num, derived))
    head = "".join(f"<th>{h}</th>" for h in ("Where", "Model", *(t[1] for t in dash.TIMED)))
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="Timings"><table class="tm"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
            "<p>All tests ran on a laptop, not on a small device or a vessel.</p>"
            f'<p class="sm">Intel Core i9-12900H. Each row is the middle of {span("fin>settings>processes", "raw")} runs of {span("fin>settings>pictures", "raw")} pictures, with the lowest and highest run below it. '
            "The Docker rows hold the same laptop to 1 processor and 1 GB of memory. The whole step also opens and resizes the picture and sorts the results.</p>")


def index():
    """the text of docs/index.html"""
    read = lambda f: open(os.path.join(SRC, f), encoding="utf-8").read()
    counts, flagged = dash.lookup(SHOW, ["catch_counts"]), len(dash.lookup(SHOW, ["items_for_review"]))
    record = "".join(f"<div><dt>{n}</dt><dd>{span(f'show>catch_counts>{n}', 'raw')}</dd></div>" for n in sorted(counts))
    check = (f'<div class="chk"><dt>{derived("count", [[SHOW, ["items_for_review"]]])} fish to check</dt><dd>A person decides</dd></div>' if flagged else '<div class="chk none"><dt>Nothing to check</dt><dd></dd></div>')
    page = read("index.html").replace("<!--RECORD-->", record).replace("<!--CHECK-->", check)
    first, more = photos(); page = page.replace("<!--PHOTOS-->", first).replace("<!--MORE-->", more)
    name, _, x1, y1, x2, y2 = dash.clip_boxes()[dash.load(dash.CLIP)["still"]]
    page = page.replace("<!--SPOT-->", f'<i class="spot" style="left:{x1 / 12.8:.2f}%;top:{y1 / 7.5:.2f}%;width:{(x2 - x1) / 12.8:.2f}%;height:{(y2 - y1) / 7.5:.2f}%"><b>{name}</b></i>')
    clip = [[dash.SUM, ["frames_total"]]]; rate = [[dash.SUM, ["video_size_mb"]], *clip]
    page = page.replace("<!--SECONDS-->", derived("clip_seconds", clip)).replace("<!--MBMIN-->", derived("mb_per_minute", rate)).replace("<!--MBMIN-PLAIN-->", dash.derive("mb_per_minute", rate))
    page = page.replace("<!--SPEEDUP-->", "about " + derived("speedup_f1", dash.faster("laptop", "model_ms"))).replace("<!--SPEEDUP-WHOLE-->", "about " + derived("speedup_f1", dash.faster("laptop", "whole_ms"))).replace("<!--TIMING-->", timing())
    page = TOKEN.sub(lambda m: value(m[1], m[2]) if m[3] else span(m[1], m[2]), page)
    page = page.replace("/*CSS*/", read("site.css")).replace("/*DATA*/", json.dumps(data(), separators=(",", ":"))).replace("/*JS*/", read("site.js").replace("/*OPENING*/", read("opening.js").replace("/*MAP*/", read("media/open/opening.json"))))
    assert not TOKEN.search(page) and "<!--" not in page
    return page


def site():
    page = index()
    os.makedirs(os.path.join(DOCS, "fonts"), exist_ok=True); os.makedirs(os.path.join(DOCS, "img"), exist_ok=True)
    for d, into in (("fonts", "fonts"), ("media", "img")):
        for f in os.listdir(os.path.join(SRC, d)):
            if f.startswith(("lm-", "GFL-")) or os.path.isdir(os.path.join(SRC, d, f)):  # the first two are only used inside the report
                continue
            shutil.copyfile(os.path.join(SRC, d, f), os.path.join(DOCS, into, f))
    shutil.copytree(os.path.join(SRC, "media", "open"), os.path.join(DOCS, "img", "open"), dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.json"))
    shutil.copytree(os.path.join(SRC, "media", "photos"), os.path.join(DOCS, "img", "photos"), dirs_exist_ok=True)
    open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8", newline="\n").write(page)
    print("docs/index.html", f"{len(page) / 1e3:.0f} kB,", page.count('class="n"'), "sourced numbers")


if __name__ == "__main__":
    if "--all" in sys.argv:
        from haulsight.trust import report
        from website import report_pdf
        report.main(); report_pdf.build(); dash.build()
    site()
