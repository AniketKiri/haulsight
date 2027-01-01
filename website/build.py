"""Builds the public site into docs/ from the results files. No number is typed in by hand.

    python website/build.py            # docs/index.html, its fonts and footage, and results/readable/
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
    strip = lambda g, tag, order: f'<div class="strip" id="ph-{g}" role="group" aria-label="{tag}"{" hidden" if g == "new" else ""}>{"".join(out[g][n] for n in order)}</div>'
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


# where each card's result can be read in plain words
PAGE = {OUTCOMES: "#accuracy", dash.EB: "results.html#fails", dash.CAL: "results.html#sure", dash.SPC: "results.html#species", dash.FIN: "results.html#timing",
        dash.ADAPT: "results.html#adapting", dash.PRIV: "results.html#privacy", dash.SUM: "results.html#size"}


def cards():
    """The eight cards of the drawer: a results file each, the place on the site where that result is explained, a small graph of it and one sentence. Every number is read from that file.
    A graph is a list of marks in a box from 0 to 1, y upwards: R a filled bar, L a line, D a dot, T a word (left off the small cards).
    Colours: 0 quiet, 1 known cameras or the current model, 2 new cameras, 3 plain ink."""
    look, f, d = dash.lookup, dash.fmt, data()
    R, L, D = (lambda k, *b: ["R", k, *[round(x, 4) for x in b]]), (lambda k, p: ["L", k, [[round(x, 4), round(y, 4)] for x, y in p]]), (lambda k, x, y: ["D", k, round(x, 4), round(y, 4)])
    T = lambda x, y, s, at="start": ["T", 0, x, y, s, at]
    out = []; add = lambda file, title, fact, marks: out.append({"file": file, "page": PAGE[file], "read": dash.READABLE[file], "title": title, "fact": fact, "marks": marks})

    a, b = d["hundred"]; m = [L(0, [(0, .14), (1, .14)])]
    for i, name in enumerate(("Right name", "Wrong name", "Missed")):
        x = .04 + i * .34; m += [R(1, x, .14, x + .11, .14 + a[i] / 50 * .84), R(2, x + .13, .14, x + .24, .14 + b[i] / 50 * .84), T(x + .12, .02, name, "middle")]
    add(OUTCOMES, "Found, misnamed and missed fish", f"Of every 100 labelled fish on cameras it knows, {a[0]} got the right name, {a[1]} got the wrong name and {a[2]} were missed. On new cameras it was {b[0]}, {b[1]} and {b[2]}.", m)

    m = [L(0, [(.38, 0), (.38, 1)])]
    for i, (e, name) in enumerate(zip(d["errors"], ("Missed", "Wrong name", "Second box", "Box misplaced", "Name and box", "No fish there"))):
        y = 1 - i / 6; m += [T(0, y - .11, name), R(1, .38, y - .07, .38 + e["a"][0] / 45 * .62, y - .015), R(2, .38, y - .135, .38 + e["b"][0] / 45 * .62, y - .08)]
    top = max(d["errors"], key=lambda e: e["a"][0]); assert top["n"] == "Missed fish"
    add(dash.EB, "Kinds of mistake", f"Missed fish is the most common mistake: {top['a'][0]:.1f} in every 100 labelled fish on known cameras and {top['b'][0]:.1f} on new ones.", m)

    m = [L(0, [(.1, .14), (1, .14)]), L(0, [(.1, .14), (.1, 1)]), L(0, [(.1, .14), (1, 1)]), T(.55, .02, "How sure it says it is", "middle"), T(.13, .93, "How often it is right")]
    for k, line in enumerate(d["reliability"], 1):
        p = [(.1 + x * .9, .14 + y * .86) for x, y in line]; m += [L(k, p)] + [D(k, *q) for q in p]
    gap = [f(look(dash.CAL, ["splits", s, "ece_after"]), "pct1") for s in SPLITS]
    add(dash.CAL, "Is it honest about being unsure?", f"After one correction, the average gap between how sure it says it is and how often it is right is {gap[0]} on known cameras and {gap[1]} on new ones.", m)

    m = [L(0, [(.38, 0), (.38, 1)])]; sp = d["species"]
    for i, e in enumerate(sp):
        y = 1 - (i + .5) / len(sp); m.append(T(0, y - .03, e["n"].replace(" tuna", "")))
        for k, v, dy in ((1, e["a"], .035), (2, e["b"], -.035)):
            if v:
                m += [L(k, [(.38 + v[1] * .62, y + dy), (.38 + v[2] * .62, y + dy)]), D(k, .38 + v[0] * .62, y + dy)]
    hi, lo = max(sp, key=lambda e: e["a"][0]), min(sp, key=lambda e: e["a"][0]); few = lambda e: " (few examples)" if e["t"] == "Few examples" else ""
    add(dash.SPC, "Scores for each fish", f"On cameras it knows, {hi['n'][0].lower() + hi['n'][1:]}{few(hi)} scores highest at {hi['a'][0]:.3f} out of 1, and {lo['n'][0].lower() + lo['n'][1:]}{few(lo)} lowest at {lo['a'][0]:.3f}. The lines show the range each score could fall in.", m)

    ms = [look(*dash.TIME[k]) for k in ("fp32", "int8")]; m = []
    for i, (name, v) in enumerate(zip(("Original", "Compressed"), ms)):
        y = .84 - i * .46; m += [T(0, y - .05, name), R(3 if i == 0 else 1, .3, y - .14, .3 + v / ms[0] * .5, y + .12), T(1, y - .05, f(v, "f1") + " ms", "end")]
    add(dash.FIN, "Timings", f"The model takes {f(ms[0], 'f1')} ms to check one picture before compressing and {f(ms[1], 'f1')} ms after, on a laptop with one processor thread.", m)

    s = [[look(dash.ADAPT, ["scores", "base", k, "mAP50"]), look(dash.ADAPT, [k + "_ft200_mean_mAP50"])] for k in ("seen_test_872", "new_cameras_1714")]
    y = lambda v: .14 + (v - .2) / .4 * .86; m = [L(0, [(.2, .14), (.2, 1)]), L(0, [(.8, .14), (.8, 1)]), T(.2, .02, "Before", "middle"), T(.8, .02, "After 200 pictures", "middle")]
    for k, v in enumerate(s, 1):
        m += [L(k, [(.2, y(v[0])), (.8, y(v[1]))]), D(k, .2, y(v[0])), D(k, .8, y(v[1])), T(.16, y(v[0]) - .03, f(v[0], "f3"), "end")]
    add(dash.ADAPT, "Learning new cameras", f"200 labelled pictures raised its score on new cameras from {f(s[1][0], 'f3')} to {f(s[1][1], 'f3')}. On cameras it already knew, the score fell from {f(s[0][0], 'f3')} to {f(s[0][1], 'f3')}.", m)

    miss = [look(dash.PRIV, ["models", "int8", s, "not_blurred_at_all", "value"]) for s in SPLITS]; n = round(miss[1] * 100)
    m = [R(2 if i < n else 0, (i // 5) / 20 + .006, .2 + (4 - i % 5) * .16 + .02, (i // 5) / 20 + .042, .2 + (4 - i % 5) * .16 + .14) for i in range(100)] + [T(0, .04, "Not blurred, per 100 on new cameras")]
    add(dash.PRIV, "Blurring people", f"The automatic blur missed {f(miss[0], 'pct1')} of labelled people on known cameras and {f(miss[1], 'pct1')} on new ones, so a person must check it.", m)

    mb, kb = look(dash.SUM, ["video_size_mb"]), look(dash.SUM, ["event_record_kb"]); k = (kb / 1000 / mb) ** .5
    m = [["S", 0, .02, .2, .66], ["S", 1, .02, .2, round(.66 * k, 4)], T(1, .76, f"Video {f(mb, 'f2')} MB", "end"), T(1, .2, f"Record {f(kb, 'f2')} KB", "end")]
    add(dash.SUM, "The clip with Fish 1", f"The clip is {f(mb, 'f2')} MB. The record HaulSight wrote about it is {f(kb, 'f2')} KB. The squares are drawn to scale.", m)
    return out


def figure():
    """docs/figure.js: the two line drawings. The engine and its licence are Hairline's, unchanged; files.js is its Riffle figure with our files, and deck.js is ours."""
    read = lambda f: open(os.path.join(SRC, "figure", f), encoding="utf-8").read()
    return ("/* The drawing engine below is Hairline.\n" + read("LICENSE").strip() + "\n*/\n(() => {\n" + read("kernel.js") + "\n" + read("mount.js").replace("/*CARDS*/", json.dumps(cards(), ensure_ascii=False, separators=(",", ":"))) + "".join("\n{\n" + read(f) + "\n}" for f in ("files.js", "deck.js")) + "\n})();\n")


def site():
    page = index()
    from website import readable
    os.makedirs(readable.OUT, exist_ok=True)
    for name, text in readable.pages(cards(), dash.SITE).items():
        open(os.path.join(readable.OUT, name), "w", encoding="utf-8", newline="\n").write(text)
    open(os.path.join(DOCS, "figure.js"), "w", encoding="utf-8", newline="\n").write(figure())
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
