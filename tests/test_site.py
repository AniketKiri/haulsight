"""Checks the website, the web report and the PDF source against the results files, and checks every link.

    python -m unittest tests.test_site

Nothing here uses the code that builds the pages to look a number up: the files are read and the numbers are formatted again
below. The one exception is test_index_is_up_to_date, which rebuilds the main page and compares it with the saved one.
"""
import csv
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import unquote, urldefrag

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "results/trust/"
FINAL = T + "final_timing.json"
OUTCOMES, ERRORS, CAL, SPECIES = T + "fish_outcomes_int8.json", T + "error_buckets.json", T + "calibration_routing_int8.json", T + "species.csv"
SPLITS = ("seen_test", "unseen_test")
PAGES = {"docs/index.html": 50, "docs/results.html": 200, "docs/trust_report.html": 200, "reports/trust_report.html": 200}  # page: at least this many sourced numbers
KINDS = ["missed", "wrong_species", "duplicate", "localisation", "class_and_loc", "background"]
FISH = ["Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi", "OTHER"]
SITE, CODE = "https://aniketkiri.github.io/haulsight/", "https://github.com/AniketKiri/haulsight/blob/main/"
BANNED = [r"real[- ]?time", r"\blive\b", r"\bdeployed\b", r"succorfish", r"aquawatch", r"raspberry", r"jetson", r"\barm\b", r"next test", r"not measured yet"]
VOID = {"img", "br", "meta", "link", "input", "source", "hr"}

# digits in the wording that are not test results, each with the reason it is allowed
WORDING = {
    "Names": ["CC BY-SA 4.0", "AGPL-3.0", "mAP50", "FP32", "INT8", "INT 8", "YOLO26n", "i9-12900H", "Fish 1", "Fish 2", "Fish 3"],
    "Units and definitions": ["per 100 labelled fish", "Per 100 labelled fish", "per 100 fish", "Per 100 fish", "100 labelled fish", "every 100 fish", "every 100 on", "/ 100 fish", "from 0 to 1", "0 to 1", "0 is perfect", "where 1 is perfect",
                              "1 MB = 1,000 KB", "95% camera interval", "95%", "slowest 5%", "Slowest 5%", "95th percentile", "101-point", "10 seconds", "÷", "× 60 =", "5 a second"],
    "Settings of the runs (each is checked in test_settings_named_in_words)": ["1 thread", "1 processor", "1 CPU", "1 GB", "200 labelled pictures", "200 pictures", "200 frames", "3 runs", "3 seeds", "100 images",
                                                                              "(0.25)", "least 30 detections", "0.10 and 0.50", "top 5% of frames", "10 runs", "640 px"],
    "Review shares used as row labels": ["5%", "10%", "20%"],
    "Place and confidence in the clip (checked in test_clip_on_the_dashboard)": ["Picture 8 of 21", "69% sure"],
    "Approved privacy wording (checked in test_one_in_five)": ["1 in 5"],
    "Explanations with a round example": ["80%", "10 times slower"],
    "Calculator period": ["30 days"],
    "Notes on earlier work": ["60 errors", "60 sampled errors", "claim of 2.4×"],
}


def raw_bytes(p):
    with open(os.path.join(ROOT, p), "rb") as f:
        return f.read()


def read(p):
    return raw_bytes(p).decode("utf-8").replace("\r\n", "\n")


_files = {}


def load(f):
    if f not in _files:
        _files[f] = list(csv.DictReader(read(f).splitlines())) if f.endswith(".csv") else json.loads(read(f))
    return _files[f]


def look(f, key):
    o = load(f)
    if f.endswith(".csv"):
        rows = [r for r in o if all(r[c] == str(v) for c, v in key["row"].items())]
        assert len(rows) == 1, (f, key)
        return rows[0][key["col"]]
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
    if f.startswith("sf"):
        return f"{v:+.{f[2:]}f}"
    if f.startswith("pct"):
        return f"{100 * v:.{f[3:]}f}%"
    return f"{v:.{f[1:]}f}"


def work_out(op, values):
    a = values[0]
    down = lambda: f"{math.floor(a / values[1] * 10) / 10:.1f}"  # a speed-up is never rounded up
    if op == "diff_below_0.0001":
        return "less than 0.0001" if abs(a - values[1]) < 0.0001 else "NOT below 0.0001"
    if op == "clip_seconds":  # the clip was joined at 5 pictures a second (test_demo_clip_speed)
        return f"{a / 5:.1f}"
    if op == "mb_per_minute":
        return f"{a / (values[1] / 5) * 60:.1f}"
    return {"speedup_f1": down, "speedup_about": lambda: f"about {down()}×", "count": lambda: str(len(a)), "diff_f3": lambda: f"{a - values[1]:.3f}",
            "range_f1": lambda: f"{min(a):.1f} to {max(a):.1f}", "range_f2x": lambda: f"{min(a):.2f}× to {max(a):.2f}×",
            "between_f1": lambda: f"{a:.1f} to {values[1]:.1f}", "between_f0": lambda: f"{a:.0f} to {values[1]:.0f}"}[op]()


class Page(HTMLParser):
    """Collects sourced numbers, the other visible text, links and ids."""

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.numbers, self.text, self.links, self.ids, self.stack = [], [], [], set(), []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs); cls = (a.get("class") or "").split()
        if a.get("id"):
            self.ids.add(a["id"])
        self.links += [a[k] for k in ("href", "src", "poster") if a.get(k)] + ([a["srcset"]] if a.get("srcset") else [])
        # chart scales, and the lists of files, commits and dates at the end of the report, hold no results of their own
        hidden = tag in ("script", "style", "svg", "pre", "title", "sup") or a.get("id") == "sources-table" or "ax" in cls or {"meta", "foot", "toc"} & set(cls)
        if tag not in VOID:
            self.stack.append((tag, "n" in cls, hidden))
        if "n" in cls:
            self.numbers.append([a, ""])

    def handle_endtag(self, tag):
        while self.stack and self.stack.pop()[0] != tag:
            pass

    def handle_data(self, d):
        if any(n for _, n, _ in self.stack):
            self.numbers[-1][1] += d
        elif not any(h for _, _, h in self.stack):
            self.text.append(d)


def page(p):
    if ("page", p) not in _files:
        _files["page", p] = Page(read(p))
    return _files["page", p]


class Numbers(unittest.TestCase):
    def test_every_sourced_number(self):
        for p, least in PAGES.items():
            nums = page(p).numbers
            self.assertGreaterEqual(len(nums), least, p)
            for a, shown in nums:
                with self.subTest(page=p, number=shown, source=a.get("data-k") or a.get("data-in")):
                    if a["data-f"] == "derived":
                        want = work_out(a["data-op"], [look(f, k) for f, k in json.loads(a["data-in"])])
                    else:
                        want = show(look(a["data-f"], json.loads(a["data-k"])), a["data-fmt"])
                    self.assertEqual(shown.strip(), want)

    def test_no_number_without_a_source(self):
        allowed = sorted((w for ws in WORDING.values() for w in ws), key=len, reverse=True)
        for p in PAGES:
            text = "".join(page(p).text)
            text = re.sub(r"--\S+=\w+|results/\S+|\w+\.(?:json|csv|py)|Figure \d\.|12th Gen", " ", re.sub(r"\s+", " ", text))  # container flags, file names, figure numbers, the processor's name
            for w in allowed:
                text = text.replace(w, " ")
            left = [text[max(0, m.start() - 40):m.end() + 25] for m in re.finditer(r"\d[\d.,]*", text)]
            self.assertEqual(left, [], p)

    def test_settings_named_in_words(self):
        run = load(FINAL); s = run["settings"]
        self.assertEqual((s["processes"], s["pictures"], s["warmup"], s["input"], s["threads"]), (10, 100, 10, 640, 1))
        self.assertIn("--cpus=1", s["docker_limits"]); self.assertIn("--memory=1g", s["docker_limits"]); self.assertIn("12900H", run["machine"]["cpu"])
        self.assertEqual(load(CAL)["operating_conf"], 0.25)

    def test_final_timing(self):
        """Every published time, speed-up and memory figure is the one in final_timing.json, and that file's own summary follows from its 40 runs."""
        run = load(FINAL); keys = ("model_ms", "whole_ms", "p95_ms", "peak_mb"); rows, plain = [], []
        for s, where in (("laptop_fp32", "Laptop, 1 thread"), ("laptop_int8", "Laptop, 1 thread"), ("docker_fp32", "Docker, 1 CPU and 1 GB"), ("docker_int8", "Docker, 1 CPU and 1 GB")):
            d = run["setups"][s]; self.assertEqual(len(d["runs"]), 10); cells, cells2 = [], []
            self.assertTrue(all(r["on_mains"] and not r["slept"] and r["pictures"] == 100 and r["threads"] == 1 for r in d["runs"]))
            for k in keys:
                v = [r[k] for r in d["runs"]]; f = "{:.0f}" if k == "peak_mb" else "{:.1f}"; wide = max(v) > 1.25 * min(v)
                self.assertEqual((d["median"][k], d["lowest"][k], d["highest"][k], d["range_over_25_percent"][k]), (statistics.median(v), min(v), max(v), wide))
                span = f"{f.format(min(v))} to {f.format(max(v))}" if wide or k in keys[:2] else ""; unit = "MB" if k == "peak_mb" else "ms"
                cells.append(f"{f.format(statistics.median(v))} {unit}" + (f" {span} {unit}" if span else "")); cells2.append(f.format(statistics.median(v)) + (f" ({span})" if span else ""))
            model = "Original" if "fp32" in s else "Compressed"
            rows.append([where, model, *cells]); plain.append(f"| {where} | {model} ({'FP32' if 'fp32' in s else 'INT8'}) | {' | '.join(cells2)} |")
        self.assertEqual(sorted(tuple(r[k] for k in ("round", "place")) for d in run["setups"].values() for r in d["runs"]), [(i, j) for i in range(1, 11) for j in range(1, 5)])
        self.assertTrue(all(a != b for a, b in zip(run["settings"]["order"], run["settings"]["order"][1:])))  # the order changes every round
        for p in PAGES:  # the four complete rows, and nothing else, on every page
            table = next(t for t in re.findall(r"<table.*?</table>", read(p), re.S) if "Whole step" in t)
            got = [[" ".join(html.unescape(re.sub(r"<[^>]+>", " ", c)).split()) for c in re.findall(r"<td.*?</td>", r, re.S)] for r in re.findall(r"<tr>.*?</tr>", table, re.S)]
            self.assertEqual([r for r in got if r], rows, p)
            text = " ".join("".join(page(p).text).split()); self.assertIn("ll tests ran on a laptop, not on a small device or a vessel", text)
            self.assertNotRegex(read(p).lower(), "not recorded(?!.)|not reported|different script|like-for-like")
        for p in ("README.md", "RESULTS.md"):
            for row in plain:
                self.assertIn(row, read(p))
        down = lambda w, k: f"{math.floor(run['setups'][w + '_fp32']['median'][k] / run['setups'][w + '_int8']['median'][k] * 10) / 10:.1f}"
        for p, want in (("README.md", 1), ("RESULTS.md", 1), ("report/haulsight_report.tex", 1)):
            t = read(p)
            self.assertIn(f"about {down('laptop', 'model_ms')} times faster on the laptop and {down('docker', 'model_ms')} times in Docker; for the whole step it is about {down('laptop', 'whole_ms')} and {down('docker', 'whole_ms')} times", t)
        t = read("report/haulsight_report.tex")
        for r in rows:
            for c in r[2:]:
                for n in re.findall(r"[\d.]+ to [\d.]+|^[\d.]+", c):
                    self.assertIn(n, t)
        for p in [*PAGES, "README.md", "RESULTS.md", "report/haulsight_report.tex", "reports/trust_report.tex", "HaulSight.ipynb"]:  # nothing left from the older timing runs
            text = "".join(page(p).text) + " ".join(n for _, n in page(p).numbers) if p in PAGES else read(p)
            self.assertNotRegex(text, r"\b(69\.3|31\.4|28\.8|35\.1|50\.4)(~|\\,| )?ms|\b206(~|\\,| )MB|27\.2 to 36\.5|67\.0 to 79\.1", p)

    def test_one_in_five(self):
        for s in SPLITS:
            self.assertEqual(round(1 / look(T + "privacy.json", ["models", "int8", s, "not_blurred_at_all", "value"])), 6 if s == "seen_test" else 5)
            self.assertAlmostEqual(look(T + "privacy.json", ["models", "int8", s, "not_blurred_at_all", "value"]), 0.2, delta=0.025)


class MainPage(unittest.TestCase):
    """The numbers that the charts, the timeline and the calculator on docs/index.html are drawn from."""

    @classmethod
    def setUpClass(cls):
        cls.raw = read("docs/index.html")
        cls.data = json.loads(re.search(r"const DATA=(\{.*?\});</script>", cls.raw, re.S)[1])

    def near(self, got, want, places=3):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, float(w), places=places)

    def test_index_is_up_to_date(self):
        import sys
        sys.path.insert(0, ROOT)
        from website import build
        self.assertEqual(build.index(), self.raw, "run: python website/build.py")

    def test_closing_drawing_is_up_to_date(self):
        """docs/figure.js is what build.py makes, keeps the engine's licence, and the page works without it."""
        from website import build
        js = read("docs/figure.js"); self.assertEqual(js, build.figure())
        self.assertIn("Copyright (c) 2026 Lucas Marques", js)
        self.assertIn('id="fig" hidden', read("docs/index.html"))

    def test_readable_results(self):
        """results/readable/ is what build.py makes from the results files, and every link in it leads to a file that is there."""
        from website import build, readable
        made = readable.pages(build.cards(), build.dash.SITE); self.assertEqual(sorted(os.listdir(readable.OUT)), sorted(made)); self.assertEqual(len(made), 20)
        quoted = {f for p in ("docs/results.html",) for f in re.findall(r"results/[\w/]+\.(?:json|csv)", html.unescape(" ".join(re.findall(r'data-(?:f|in)="([^"]*)"', read(p)))))}
        self.assertEqual(sorted(f for f in quoted if build.dash.READABLE.get(f, "") + ".md" not in made), [])  # no number leads to raw code
        for p in ("README.md", "RESULTS.md", "docs/index.html", "results/error_breakdown.md"):
            self.assertEqual(re.findall(r'(?:\]\(|href=")[^")]*results/[^")]*\.json', read(p)), [], p)
        for name, text in made.items():
            self.assertEqual(read("results/readable/" + name), text, name)
            for to in re.findall(r"\]\(([^)]+)\)", text) if name.endswith(".md") else []:
                self.assertTrue(to.startswith(build.dash.SITE) or os.path.exists(os.path.join(readable.OUT, to)), to)
            for b in BANNED:
                self.assertEqual(re.findall(b, text, flags=re.I), [], name)

    def test_cards_in_the_drawer(self):
        """Every number in a card's sentence is in the file that the card opens (read again here), and the file exists."""
        cards = json.loads(re.search(r"const CARDS = (\[.*?\]), SVG", read("docs/figure.js"), re.S)[1])
        P = T + "privacy.json"; A = T + "adaptation_check.json"; S = "results/event/summary.json"; rates = lambda s, k: look(ERRORS, ["models", "int8", "fish_rates", s, "rates", k + "_per_100_labelled_fish", "value"])
        fish = [r for r in load(SPECIES) if r["model"] == "int8" and r["class"] != "Human"]; ap = sorted(float(r["seen_ap50"]) for r in fish)
        want = {OUTCOMES: ["100"] + [f"{look(OUTCOMES, ['splits', s, 'per_100_labelled_fish', k]):.0f}" for s in SPLITS for k in ("right_name", "wrong_name", "missed")],
                ERRORS: [f"{rates(SPLITS[0], 'missed'):.1f}", "100", f"{rates(SPLITS[1], 'missed'):.1f}"],
                CAL: [f"{100 * look(CAL, ['splits', s, 'ece_after']):.1f}" for s in SPLITS],
                SPECIES: [f"{ap[-1]:.3f}", "1", f"{ap[0]:.3f}"],
                FINAL: [f"{look(FINAL, ['setups', s, 'median', 'model_ms']):.1f}" for s in ("laptop_fp32", "laptop_int8")],
                A: ["200"] + [f"{v:.3f}" for k in ("new_cameras_1714", "seen_test_872") for v in (look(A, ["scores", "base", k, "mAP50"]), look(A, [k + "_ft200_mean_mAP50"]))],
                P: [f"{100 * look(P, ['models', 'int8', s, 'not_blurred_at_all', 'value']):.1f}" for s in SPLITS],
                S: [f"{look(S, ['video_size_mb']):.2f}", f"{look(S, ['event_record_kb']):.2f}"]}
        self.assertEqual([c["file"] for c in cards], list(want))
        for c in cards:
            with self.subTest(card=c["title"]):
                self.assertTrue(os.path.exists(os.path.join(ROOT, c["file"])))
                where, anchor = urldefrag(c["page"]); self.assertIn(anchor, page("docs/" + (where or "index.html")).ids)
                self.assertEqual(re.findall(r"\d+(?:\.\d+)?", c["fact"]), want[c["file"]])

    def test_fish_timeline(self):
        rows = load("results/event/boxes.csv")
        frames = sorted({int(r["frame"]) for r in rows})
        for t, strip in zip(sorted({int(float(r["track"])) for r in rows if r["track"]}), self.data["strips"], strict=True):
            named = {int(r["frame"]): r["label"][0] for r in rows if r["track"] and int(float(r["track"])) == t}
            self.assertEqual("".join(named.get(f, ".") for f in frames), strip)
        event = load("results/event/event.json")
        self.assertEqual(len(event["items_for_review"]), 1)
        self.assertEqual(sum(event["catch_counts"].values()), 3)
        self.assertEqual(event["haul_window_s"][1] - event["haul_window_s"][0], 10)  # "ten seconds"
        flagged = {r["track"] for r in event["items_for_review"]}
        for t, line in zip(sorted({int(float(r["track"])) for r in rows if r["track"]}), self.data["rule"], strict=True):
            mine = {int(r["frame"]): r for r in rows if r["track"] and int(float(r["track"])) == t}; seen, now = [], "."
            for f, shown in zip(frames, line, strict=True):
                if f in mine:
                    seen.append(mine[f])
                    if len(seen) >= 3:
                        most = max(sum(r["label"] == s["label"] for r in seen) for s in seen)
                        now = "P" if sum(float(r["confidence"]) for r in seen) / len(seen) < 0.5 or most / len(seen) < 0.7 else "a"
                self.assertEqual(shown, now)
            self.assertEqual(line[-1] == "P", t in flagged)  # what the page says at the end is what the pipeline wrote

    def test_demo_clip_speed(self):
        """Five pictures a second, so 68 pictures are 13.6 seconds. The page says it isn't normal video speed."""
        self.assertEqual({round(int(r["frame"]) / float(r["t_seconds"]), 3) for r in load("results/event/boxes.csv") if int(r["frame"])}, {5.0})
        s = load("results/event/summary.json"); per_minute = f"{s['video_size_mb'] / (s['frames_total'] / 5) * 60:.1f}"
        self.assertIn(f'step="0.1" inputmode="decimal" value="{per_minute}"', self.raw)
        self.assertIn("That clip isn’t normal video", self.raw)

    def test_picture_and_record_are_the_same_clip(self):
        """The record under the picture is what event_pipeline.py wrote for frames 3 to 23, which are the frames in the picture."""
        e = load("results/event_showcase/event.json"); s = load("results/event_showcase/summary.json"); rows = load("results/event_showcase/boxes.csv")
        self.assertEqual(e["source_video"], "clip_seq5046.mp4")
        self.assertEqual(s["frames_processed"], len(json.loads(read("website/src/media/open/opening.json"))["box"]) // 2 + 1)
        self.assertEqual(len({r["track"] for r in rows if r["track"]}), sum(e["catch_counts"].values()))
        rec = re.search(r'<dl class="rec">(.*?)</dl>', self.raw, re.S)[1]; text = re.sub(r"<[^>]+>", " ", rec)
        self.assertEqual(text.split(), ["Haul", "record"] + [w for n, c in sorted(e["catch_counts"].items()) for w in (*n.split(), str(c))] + (["Nothing", "to", "check"] if not e["items_for_review"] else [str(len(e["items_for_review"])), "fish", "to", "check", "A", "person", "decides"]))
        self.assertNotIn("two different clips", self.raw)

    def test_no_claim_that_every_fish_is_labelled(self):
        """The dataset labels two of the three fish in the harder clip. No page, report, chart script or notebook may say all three."""
        for p in [*PAGES, "README.md", "RESULTS.md", "CREDITS.md", "website/README.md", "HaulSight.ipynb", "make_replay.py", "report/haulsight_report.tex", "reports/trust_report.tex", "haulsight/dashboard.py", "website/src/index.html"]:
            self.assertNotRegex(read(p), r"(?i)all three (fish )?(are|were|as)[^.]{0,40}albacore|labels all the fish|all three as albacore", p)

    def test_calculator_sizes(self):
        s = load("results/event/summary.json")
        self.assertEqual((self.data["clip"], self.data["rec"]), (s["video_size_mb"], s["event_record_kb"]))

    def test_hundred_fish(self):
        for i, s in enumerate(SPLITS):
            o = load(OUTCOMES)["splits"][s]; c = o["counts"]
            self.assertEqual(sum(c.values()), o["labelled_fish"])
            self.assertEqual(self.data["hundred"][i], [round(100 * c[k] / o["labelled_fish"]) for k in ("right_name", "wrong_name", "missed")])
            self.assertEqual(sum(self.data["hundred"][i]), 100)
        self.assertEqual(self.data["hundred"], [[48, 12, 40], [34, 23, 43]])  # the agreed figures

    def test_why_21_8_and_23_differ(self):
        o = load(OUTCOMES)["splits"]["unseen_test"]; r = load(ERRORS)["models"]["int8"]["fish_rates"]["unseen_test"]
        by_detection = r["rates"]["wrong_species_per_100_labelled_fish"]["value"] / 100 * r["labelled_fish"]
        self.assertAlmostEqual(by_detection + o["fish_called_person"] - o["person_called_fish"], o["counts"]["wrong_name"], places=6)

    def test_clip_on_the_dashboard(self):
        raw, m = read("docs/results.html"), json.loads(read("website/src/media/open/opening.json"))
        rows = load("results/event_showcase/boxes.csv"); e = load("results/event_showcase/event.json"); box = lambda r: [int(r[k]) for k in ("x1", "y1", "x2", "y2")]
        want = [[r["label"], float(r["confidence"]), *box(r)] for r in rows]; self.assertEqual(len(want), 21)
        self.assertEqual(json.loads(re.search(r'id="clip-data">(.*?)</script>', raw, re.S)[1]), want)
        there = [[f"{r['label'].replace(' tuna', '')} {float(r['confidence']):.2f}", *box(r)] for r in rows]
        self.assertEqual([[b[0], *b[2:]] for b in m["box"]], there + there[19:0:-1])  # the opening and the monitor: forwards, then backwards
        s = rows[m["still"]]; x1, y1, x2, y2 = box(s); style = f"left:{x1 / 12.8:.2f}%;top:{y1 / 7.5:.2f}%;width:{(x2 - x1) / 12.8:.2f}%;height:{(y2 - y1) / 7.5:.2f}%"
        self.assertIn(f'style="{style}"><b>{s["label"]}</b>', read("docs/index.html")); self.assertIn(style, raw)
        self.assertIn(f"Picture {m['still'] + 1} of 21", raw); self.assertIn(f"{round(100 * float(s['confidence']))}% sure", raw)
        names = [r["label"] for r in rows]; k = names.index(names[-1])
        self.assertTrue(0 < k <= 4 and len(set(names[:k])) == 1 and set(names[k:]) == {names[-1]} and e["catch_counts"] == {names[-1]: 1})  # the sentence below is true
        self.assertIn("The name changed in the first few pictures. The record uses the whole clip.", raw); self.assertIn("The haul signal is simulated.", raw)
        for old in ("What the model saw", "Detections in this frame", "person, blurred", "dSvg", "dTracks", "clip.gif"):
            self.assertNotIn(old, raw); self.assertNotIn(old, read("haulsight/dashboard.py"))

    def test_error_and_species_charts(self):
        rates = load(ERRORS)["models"]["int8"]["fish_rates"]
        for k, e in zip(KINDS, self.data["errors"], strict=True):
            for s, key in zip(SPLITS, "ab"):
                q = rates[s]["rates"][k + "_per_100_labelled_fish"]
                self.near(e[key], [q["value"], *q["ci_camera"]])
            lo, hi = rates["difference"][k + "_per_100_labelled_fish"]["ci_camera"]
            self.assertEqual(bool(e["t"]), lo > 0 or hi < 0)
        rows = {("Other fish" if r["class"] == "OTHER" else r["class"]): r for r in load(SPECIES) if r["model"] == "int8" and r["class"] != "Human"}
        self.assertEqual(set(rows), {e["n"] for e in self.data["species"]})
        for e in self.data["species"]:
            r = rows[e["n"]]
            self.near(e["a"], [r["seen_ap50"], r["seen_ap50_ci_camera_lo"], r["seen_ap50_ci_camera_hi"]])
            if e["b"]:
                self.near(e["b"], [r["unseen_ap50"], r["unseen_ap50_ci_camera_lo"], r["unseen_ap50_ci_camera_hi"]])
            else:
                self.assertTrue(r["unseen_flag"].startswith("unusable"))

    def test_line_charts(self):
        for i, s in enumerate(SPLITS):
            cal, curve = load(CAL)["splits"][s], self.data["curve"][i]
            self.near(curve, load(OUTCOMES)["splits"][s]["review_curve_caught_at_percent"])
            for share in ("5%", "10%", "20%"):
                self.assertAlmostEqual(curve[int(share[:-1])], cal["detection_routing"]["at"][share]["caught"], places=3)
            want = [b[3:5] for b in cal["reliability_after"] if b[2] >= 30]
            self.assertEqual(len(want), len(self.data["reliability"][i]))
            for g, w in zip(self.data["reliability"][i], want):
                self.near(g, w)

    def test_speed_bars_use_the_numbers_beside_them(self):
        bars = re.findall(r'data-ms="([\d.]+)"></u></i><b><span[^>]*>([\d.]+)<', self.raw)
        self.assertEqual(len(bars), 2)
        self.assertTrue(all(a == b for a, b in bars))


class Reports(unittest.TestCase):
    def test_web_report_charts(self):
        raw = read("reports/trust_report.html")
        dots = [float(x) for x in re.findall(r'<em style="top:\d+px;left:([\d.]+)%', raw)]
        lines = [(float(a), float(a) + float(b)) for a, b in re.findall(r'<s style="top:\d+px;left:([\d.]+)%;width:([\d.]+)%', raw)]
        want = []
        for c in FISH:
            r = next(r for r in load(SPECIES) if r["model"] == "int8" and r["class"] == c)
            want += [[100 * float(r[f"{s}_ap50" + x]) for x in ("", "_ci_camera_lo", "_ci_camera_hi")] for s in ("seen", "unseen") if not r[f"{s}_flag"].startswith("unusable")]
        for k in KINDS:
            for s in SPLITS:
                q = load(ERRORS)["models"]["int8"]["fish_rates"][s]["rates"][k + "_per_100_labelled_fish"]
                want.append([x / 60 * 100 for x in (q["value"], *q["ci_camera"])])
        self.assertEqual((len(dots), len(lines)), (len(want), len(want)))
        for d, (lo, hi), w in zip(dots, lines, want):
            self.assertAlmostEqual(d, w[0], delta=0.011); self.assertAlmostEqual(lo, w[1], delta=0.011); self.assertAlmostEqual(hi, w[2], delta=0.021)
        curves = [p for p in re.findall(r'<path d="M([^"]+)" fill="none"', raw) if p.count("L") == 100]
        self.assertEqual(len(curves), 2)
        for path, s in zip(curves, SPLITS):
            for i, (pt, v) in enumerate(zip(path.split("L"), load(OUTCOMES)["splits"][s]["review_curve_caught_at_percent"], strict=True)):
                x, y = map(float, pt.split())
                self.assertAlmostEqual((x - 46) / 300, i / 100, places=3); self.assertAlmostEqual((250 - y) / 220, v, delta=0.0003)

    def test_pdf_source(self):
        """The LaTeX behind the PDF is the wording in website/src with each number read from its results file."""
        files = {"acc": "baseline_accuracy_clean.json", "base": "baseline.json", "cal": "calibration_routing_int8.json", "eb": "error_buckets.json", "spj": "species.json", "priv": "privacy.json",
                 "adapt": "adaptation_check.json", "fin": "final_timing.json", "out": "fish_outcomes_int8.json"}
        times = {"fp32": "fp32_openvino", "int8": "int8_openvino"}

        def number(path, f):
            a, *k = path.split(">")
            if a == "time":
                v = show(look(FINAL, ["setups", "laptop_" + k[0], "median", "model_ms"]), f)
            elif a == "fast":
                v = work_out(f, [look(FINAL, ["setups", f"{k[0]}_{m}", "median", k[1]]) for m in ("fp32", "int8")])
            elif a == "loss":
                v = work_out(f.replace("00001", "0.0001"), [look(T + files["acc"], ["metrics", f"{m}/{k[0]}", "mAP50"]) for m in times.values()])
            elif a == "sp":
                v = show(look(SPECIES, {"row": {"model": "int8", "class": k[0]}, "col": k[1]}), f)
            else:
                v = show(look(T + files[a], [int(x) if x.isdigit() else x for x in k]), f)
            return v.replace("%", r"\%")

        src, blocks, rx = read("website/src/trust_report.tex"), [], ""
        for part in re.split(r"(\[\[[^\]]+\]\]|%%\w+%%)", src):
            if part.startswith("[["):
                rx += re.escape(number(*part[2:-2].split("|")))
            elif part.startswith("%%"):
                blocks.append(part.strip("%")); rx += "(.*?)"
            else:
                rx += re.escape(part)
        m = re.fullmatch(rx, read("reports/trust_report.tex"), re.S)
        self.assertIsNotNone(m, "reports/trust_report.tex does not match its source and the results files. Run: python website/report_pdf.py")
        got = dict(zip(blocks, m.groups()))
        digits = lambda s: re.findall(r"[+-]?\d[\d.,]*\d|[+-]?\d", s.replace("$-$", "-"))
        want = []
        for c in FISH:
            r = next(r for r in load(SPECIES) if r["model"] == "int8" and r["class"] == c)
            want += [r["seen_support"], r["unseen_support"]] + [show(r[f"{s}_ap50" + x], "f3") for s in ("seen", "unseen") if not r[f"{s}_flag"].startswith("unusable") for x in ("", "_ci_camera_lo", "_ci_camera_hi")]
        self.assertEqual([x.rstrip(",") for x in digits(got["SPECIES"])], want)
        want, rates = [], load(ERRORS)["models"]["int8"]["fish_rates"]
        for k in KINDS:
            k += "_per_100_labelled_fish"
            for s in SPLITS:
                want += [show(x, "f1") for x in (rates[s]["rates"][k]["value"], *rates[s]["rates"][k]["ci_camera"])]
            want += [show(x, "sf1") for x in (rates["difference"][k]["unseen_minus_seen"], *rates["difference"][k]["ci_camera"])]
        self.assertEqual(digits(got["ERRORS"]), want)
        for s, n in zip(SPLITS, ("SEEN", "UNSEEN")):
            pts = lambda b: [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]+)\)", got[b])]
            for (x, y), v in zip(pts("CURVE_" + n), load(OUTCOMES)["splits"][s]["review_curve_caught_at_percent"], strict=True):
                self.assertAlmostEqual(y, 100 * v, delta=0.0051)
            for (x, y), b in zip(pts("REL_" + n), [b for b in load(CAL)["splits"][s]["reliability_after"] if b[2] >= 30], strict=True):
                self.assertAlmostEqual(x, 100 * b[3], delta=0.051); self.assertAlmostEqual(y, 100 * b[4], delta=0.051)
        typed = re.sub(r"\[\[.*?\]\]|%%\w+%%", "", src[src.index(r"\begin{abstract}"):src.index(r"\begin{thebibliography}")])
        typed = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}|\\includegraphics\[.*?\]", " ", typed, flags=re.S)  # chart settings
        typed = re.sub(r"\\(begin|end|multicolumn|cmidrule|setlength|ref|cite)\b[^\n]*?(?=\s|\\|$)|\d+pt", " ", typed, flags=re.S)
        for w in ("mAP50", "INT8", "FP32", "i9-12900H", "YOLO26n", "CC BY-SA 4.0", "100 labelled fish", "every 100", "in 100", r"10\%", r"95\%", r"slowest 5\%", "least 30", "200 labelled", "2.5 million", "8,000 images",
                  "8-bit", "of 0.25", "1 CPU", r"1\,GB", "Laptop, 1 thread", r"25\%", r"Slowest 5\%", "95th percentile"):
            typed = typed.replace(w, " ")
        self.assertEqual([typed[max(0, m.start() - 40):m.end() + 20] for m in re.finditer(r"\d", typed)], [])

    @unittest.skipUnless(shutil.which("pdftotext"), "pdftotext is not installed")
    def test_pdf_shows_the_same_numbers(self):
        text = subprocess.run(["pdftotext", os.path.join(ROOT, "reports", "trust_report.pdf"), "-"], capture_output=True).stdout.decode("utf-8", "replace")
        tex = read("reports/trust_report.tex"); body = tex[tex.index(r"\begin{abstract}"):tex.index(r"\begin{thebibliography}")]
        body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", body, flags=re.S)
        body = re.sub(r"\\begin\{tabular\}\{[^}]*\}|\\includegraphics\[.*?\]|\\setlength\S*|\\cmidrule\S*|\\multicolumn\{\d\}", " ", body).replace(r"\,", " ")
        numbers = lambda s: set(re.findall(r"\d+(?:[.,]\d+)+|\d{2,}", s))
        self.assertGreater(len(numbers(body)), 120)
        self.assertEqual(numbers(body) - numbers(text), set())

    def test_copies_in_docs(self):
        raw = raw_bytes
        self.assertEqual(raw("docs/trust_report.pdf"), raw("reports/trust_report.pdf"))
        self.assertEqual(raw("docs/trust_report.html"), raw("reports/trust_report.html").replace(b'href="../docs/', b'href="'))
        for f in ("deck.jpg",):
            self.assertEqual(raw("docs/img/" + f), raw("website/src/media/" + f))

    def test_readme_and_results_tables(self):
        for doc in ("README.md", "RESULTS.md"):
            for s, name in zip(SPLITS, ("seen in training", "never seen")):
                o = load(OUTCOMES)["splits"][s]; c = o["counts"]; n = o["labelled_fish"]
                row = [[x.strip() for x in line.strip("| \n").split("|")] for line in read(doc).splitlines() if line.startswith(f"| {name} ")]
                self.assertEqual(len(row), 1, doc)
                found = c["right_name"] + c["wrong_name"]
                self.assertEqual(row[0][1:], [str(o["images"]), str(n)] + [f"{100 * x:.1f}%" for x in (found / n, c["right_name"] / found, c["right_name"] / n, o["fish_detections_without_label"] / o["fish_detections"])], doc)


class Opening(unittest.TestCase):
    """The pictures and footage of the scroll-driven opening."""
    SRC, OUT = "website/src/media/open/", "docs/img/open/"

    @classmethod
    def setUpClass(cls):
        cls.map = json.loads(read(cls.SRC + "opening.json"))
        cls.files = {f: os.path.getsize(os.path.join(ROOT, cls.OUT, f)) for f in os.listdir(os.path.join(ROOT, cls.OUT))}
        n, m = len(cls.map["boat"]), len(cls.map["hole"])
        cls.desktop = [f"v{i:02d}.webp" for i in range(n)] + [f"l{i:02d}.webp" for i in range(m)] + ["side.webp", "bridge.webp", "bridge_soft.webp", "bridge_dark.webp", "glass_dark.webp", "glass_light.webp", "clip.mp4"]
        cls.phone = [f"p{i:02d}.webp" for i in range(0, n, 2)] + [f"m{i:02d}.webp" for i in range(0, m, 2)] + ["clip_small.mp4"]

    def test_only_the_pictures_it_uses_are_published(self):
        self.assertEqual(sorted(self.files), sorted(self.desktop + self.phone))
        for f in self.files:
            self.assertEqual(raw_bytes(self.OUT + f), raw_bytes(self.SRC + f), f)

    def test_sizes(self):
        for first in ("v00.webp", "p00.webp"):
            self.assertLess(self.files[first], 200_000)
        self.assertLess(sum(self.files[f] for f in self.desktop), 9_000_000)
        self.assertLess(sum(self.files[f] for f in self.phone), 2_500_000)

    def test_boxes_are_the_models(self):
        """One fish in each of the 40 pictures of the loop (frames 3 to 23, then back), named and scored by the model above its 0.25 cut-off."""
        box = self.map["box"]
        self.assertEqual(len(box), 40)
        self.assertEqual(box[21:], box[1:20][::-1])
        for name, _, x1, y1, x2, y2 in box:
            species, sure = name.rsplit(" ", 1)
            self.assertIn(species, ("Albacore", "Yellowfin")); self.assertTrue(0.25 <= float(sure) <= 1); self.assertTrue(0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 750)

    def test_credits(self):
        text = read("CREDITS.md")
        for s in ("None of it, including the Fishnet footage and pictures, is covered by this repository's code licence", "Hanken Grotesk", "SIL Open Font License 1.1", "Latin Modern", "GUST Font License", "CC BY 4.0", "CC BY-SA 4.0", "Pexels licence"):
            self.assertIn(s, text)
        for s in ("pexels.com/video/drone-footage-of-a-fishing-vessel-on-the-sea-at-sunset-15774455", "Domènico Riccèlli", "pexels.com/video/a-close-up-shot-of-a-camera-iris-5245970", "Hemanth K M", "88784", "45847",
                  "Olivier Dugornay, Ifremer, CC BY 4.0", "29 December 2026", "trimmed", "keeps its own licence"):
            self.assertIn(s, text)
        self.assertIn(CODE + "CREDITS.md", page("docs/index.html").links)
        self.assertIn("Vessel and bridge shown are stock images. HaulSight has not been fitted to a vessel.", read("docs/index.html"))

    def test_answer_is_shown_without_motion_and_held_back_with_it(self):
        raw = read("docs/index.html"); body = raw[:raw.index("<script>const DATA")]
        self.assertIn("<strong data-now>Not sure</strong>", body)          # no script or reduced motion: the result at once
        self.assertNotIn("Watching", body)
        self.assertIn("k<0?'Watching'", raw); self.assertIn("const blank=()=>{pos.k=-1;draw(-1)}", raw)


class CompressedCopy(unittest.TestCase):
    """The trained model was compressed (INT8) more than once, and the copies give slightly different predictions. Figures from different copies must not be mixed."""
    COPY = "f55a4f2a56"  # start of the sha256 of the compressed weights behind the published INT8 figures
    # Published, but the file does not record a fingerprint. Two of them give a folder name instead, which is that of another copy (sha256 b1e1b1cd26...).
    NOT_RECORDED = {"results/event/event.json": "best_int8_openvino_model", "results/event_showcase/event.json": "best_int8_openvino_model",
                    **dict.fromkeys(["results/event/summary.json", "results/event/boxes.csv", "results/event_showcase/summary.json", "results/event_showcase/boxes.csv", "results/showcase/examples.json",
                                     "results/benchmark.csv", "results/benchmark.md", "results/per_class.md", "results/edge_benchmark.csv", "results/edge_benchmark.md", "results/edge_benchmark_repeats.csv",
                                     "results/emulated_edge_limits.csv", "results/emulated_edge_limits.md", "results/blur_tradeoff.md", "results/error_breakdown.csv", "results/error_breakdown.md"])}
    ELSEWHERE = {"results/trust/species.csv": "results/trust/species.json"}  # the same run's other file records it

    @staticmethod
    def record(path):
        """(fingerprints of compressed copies, fingerprints of any model, model names) that a results file records."""
        int8, every, names = set(), set(), set()
        if path.endswith(".csv"):
            for r in load(path):
                if r.get("model_sha256"):
                    every.add(r["model_sha256"]); int8 |= {r["model_sha256"]} if r.get("model") == "int8" else set()
        elif path.endswith(".json"):
            def walk(o):
                for k, v in (o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else ()):
                    if k == "model_sha256" and isinstance(v, dict):
                        every.update(v.values()); int8.update(h for n, h in v.items() if n.startswith("int8"))
                    elif k == "model" and isinstance(v, str) and "openvino" in v:
                        names.add(v)
                    walk(v)
            walk(load(path))
        return int8, every, names

    def published(self):
        """Every results file that a page quotes, and every other one that holds INT8 figures."""
        cited = {f for p in PAGES for f in re.findall(r"results/[\w/]+\.(?:json|csv)", html.unescape(" ".join(re.findall(r'data-(?:f|in)="([^"]*)"', read(p)))))}
        files = {os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, "/") for d, _, fs in os.walk(os.path.join(ROOT, "results")) for f in fs if f.endswith((".json", ".csv", ".md"))
                 and not d.endswith("readable")}  # those pages are copied from the files checked here (test_readable_results)
        self.assertLessEqual(cited, files)
        return cited | {f for f in files if "int8" in read(f).lower()} | set(self.NOT_RECORDED)

    def test_one_compressed_copy(self):
        copies = {}
        for f in sorted(self.published()):
            int8, every, names = self.record(f)
            for h in int8:
                copies.setdefault(h, []).append(f)
            if f in self.NOT_RECORDED:
                self.assertFalse(every, f"{f} now records its model: take it off the list")
                self.assertEqual(names, {self.NOT_RECORDED[f]} - {None}, f)
            else:
                self.assertFalse(names, f"{f} names a model folder but is not on the list")
                self.assertTrue(every or f in self.ELSEWHERE and self.record(self.ELSEWHERE[f])[0], f"{f} is published and does not record which copy it used")
        self.assertEqual(len(copies), 1, f"published figures come from different compressed copies: {copies}")
        self.assertTrue(next(iter(copies)).startswith(self.COPY), copies); self.assertGreater(len(next(iter(copies.values()))), 8)

    def test_pages_say_which_copy(self):
        """Each page says that the clips and pictures come from another copy than the scores and timings, in the source as well, so a rebuild keeps it."""
        line = "The clips and example pictures were made with an earlier compressed copy of the same trained model. The test scores and timings use the current copy. The two give slightly different results."
        for p in [*PAGES, "reports/trust_report.tex", "website/src/index.html", "website/src/trust_report.tex", "haulsight/dashboard.py", "haulsight/trust/report.py"]:
            self.assertEqual(read(p).count(line), 1, p)
        self.assertEqual(read("README.md").count(line.replace("and timings", "and final timings")), 1)  # its older tables don't record which copy they used
        how = read("docs/index.html").split("<summary>How the tests were done</summary>")[1].split("</details>")[0]; self.assertIn(line, how)

    def test_correction_says_which_part_changed(self):
        line = "The trained model did not change, but the new figures use a different compressed copy of it, which gives slightly different predictions."
        for p in ("README.md", "RESULTS.md", "HaulSight.ipynb", "error_breakdown.py", "results/error_breakdown.md"):
            self.assertEqual(read(p).count(line), 1, p); self.assertNotIn("predictions did not change", read(p), p)


class Pictures(unittest.TestCase):
    """The example pictures in the accuracy section."""
    @classmethod
    def setUpClass(cls):
        cls.said, raw = load("results/showcase/examples.json"), read("docs/index.html")
        cls.sets = {g: s for g, s in re.findall(r'<div class="strip" id="ph-(\w+)".*?>(<figure.*?</figure>)</div>', raw, re.S)}

    def test_names_labels_and_percentages(self):
        """Every box on the page is one line of examples.json, in place, with its word, name and confidence. A wrong name is never left out."""
        short = lambda n: "Other species" if n == "OTHER" else n.replace(" tuna", "")
        want = {"known": ["known-right", "known-wrong", "known-missed"], "new": ["new-right", "new-wrong", "new-missed"], "more": ["camera-7", "camera-26", "camera-27", "camera-63"]}
        self.assertEqual({g: re.findall(r"photos/([\w-]+)\.webp", s) for g, s in self.sets.items()}, want); self.assertEqual(sorted(self.said), sorted(sum(want.values(), [])))
        for g, s in self.sets.items():
            for name, fig in zip(want[g], re.findall(r"<figure.*?</figure>", s, re.S)):
                e = self.said[name]; x, y, w, h = e["crop"]; self.assertEqual((e["group"], w * 10), (g, h * 16)); lab = lambda t: html.unescape(re.sub(r"<[^>]+>", "", t))
                self.assertEqual([lab(t) for t in re.findall(r'<b class="\w+" style="[^"]*">(.*?)</b>', fig)],
                                 [f"{f['result'].capitalize()} · {short(f['said'] or f['label'])}" + (f" {100 * f['confidence']:.0f}%" if f["said"] else "") for f in e["found"]])
                for f, (kind, *at) in zip(e["found"], re.findall(r'<i class="bx (\w+)" style="left:([\d.]+)%;top:([\d.]+)%;width:([\d.]+)%;height:([\d.]+)%', fig), strict=True):
                    b = f["box"]; a, c = max(b[0] - x, 0), min(b[2] - x, w); d, k = max(b[1] - y, 0), min(b[3] - y, h); self.assertEqual(kind, f["result"])
                    for got, v in zip(map(float, at), (a / w, d / h, (c - a) / w, (k - d) / h)):
                        self.assertAlmostEqual(got, 100 * v, delta=0.0051)
                    self.assertEqual(f["result"], "missed" if not f["said"] else "extra" if not f["label"] else "right" if f["said"] == f["label"] else "wrong")
                line = lab(re.search(r"</b>([^<]*)</figcaption>", fig)[1]); self.assertEqual(line, e["line"])  # the line names what was said and labelled, and nothing else
                names = lambda v: {short(n).lower() for n in v if n and n != "OTHER"}; found = {n for n in ("albacore", "yellowfin", "bigeye", "mahi mahi", "opah") if n in line}
                self.assertEqual(found, names([f["said"] for f in e["found"]] + [f["label"] for f in e["found"] if f["result"] != "right"]), name)
                if g != "more":
                    self.assertIn(name.split("-")[1], [f["result"] for f in e["found"]])

    def test_same_as_the_public_sheets(self):
        """The ten frames, hand-marked blur areas and order are those of make_showcase.py; none is a frame of the clip."""
        src = read("make_showcase.py"); ids = re.findall(r'\("([0-9a-f-]{36})", "Camera', src)
        self.assertEqual([e["image"] for e in self.said.values()], ids); self.assertEqual(len(set(ids)), 10)
        self.assertIn("full = m.blur(im, people, by_hand)", read("website/example_pictures.py"))
        self.assertTrue(all(e["camera_in_training"] == (e["group"] == "known") for e in self.said.values()))

    def test_files(self):
        """Loaded only when needed, one shape, under 150 kB each, and nothing extra published."""
        d = os.path.join(ROOT, "docs/img/photos"); self.assertEqual(sorted(os.listdir(d)), sorted(n + ".webp" for n in self.said))
        self.assertTrue(all(os.path.getsize(os.path.join(d, f)) < 150_000 for f in os.listdir(d)))
        for s in self.sets.values():
            self.assertEqual(s.count("<img"), s.count('loading="lazy"'))
        raw = read("docs/index.html"); self.assertEqual(raw.count("Examples chosen by hand. The numbers above show how often each happens."), 1)
        self.assertIn("Cropped, boxes added, people blurred.", raw)


class Wording(unittest.TestCase):
    NEXT = "Next come live camera feeds and a small on-board device."  # the only place "live" may be used: something still to come

    def text(self, p):
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", read(p), flags=re.S))).replace("’", "'")

    def test_words_we_never_use(self):
        self.assertEqual(self.text("docs/index.html").count(self.NEXT), 1)
        for p in PAGES:
            text = re.sub(r"base64,[\w+/=]+|<style.*?</style>|aria-live", " ", read(p), flags=re.S).replace(self.NEXT, "")
            for b in BANNED:
                self.assertEqual(re.findall(b, text, flags=re.I), [], p)

    def test_limits_are_stated(self):
        text = self.text("docs/index.html")
        for s in ("This is arithmetic on your inputs, not a measured saving", "that signal is simulated", "Not yet tested on a vessel", "people still need to check some of the video", "They haven't been checked against a true count",
                  "It doesn't estimate weight or length", "it has only run on a laptop, with a simulated haul signal", "misses about 1 in 5 people in single pictures, so a person must check it", "The dataset has no label for it",
                  "A record doesn't replace video where video evidence is required", "the size for a long haul isn't known", "examples and not quotes", "sending all video over a paid data link", "CC BY-SA 4.0", "independent proof of concept"):
            self.assertIn(s, text)
        for p in ("docs/trust_report.html", "docs/results.html"):
            text = self.text(p)
            for s in ("It doesn't estimate weight or length", "It has not been tested on a small device or on a vessel", "from the same public dataset", "checked against a true count", "test cameras, so"):
                self.assertIn(s, text, p)
        tex = read("website/src/trust_report.tex")
        for s in ("It doesn't estimate weight or length", "same public dataset", "few cameras", "true count"):
            self.assertIn(s, tex)

    def test_who_made_it(self):
        text = self.text("docs/index.html")
        for s in ("An independent proof of concept by Aniket Kiri. Not yet tested on a vessel.", "MSc in Data Science (with Specialisation in Artificial Intelligence), Newcastle University. HaulSight is my own project and isn't connected to the university.",
                  "Email me about HaulSight", "Code and results", "It knows albacore, yellowfin, bigeye, mahi mahi, opah", "HaulSight asked a person about Fish 1", "How much less video would you send?", "YOLO26n", "OpenVINO", "INT8"):
            self.assertIn(s, text)
        self.assertEqual(page("docs/index.html").links.count("https://www.linkedin.com/in/aniket-kiri-b2860a177"), 2)

    def test_claims_for_engineers(self):
        ci = read(".github/workflows/ci.yml")
        for s in ("push:", "pull_request:", "branches: [main]", "unittest discover -s tests"):
            self.assertIn(s, ci)
        self.assertIn("FROM python", read("docker/Dockerfile")); self.assertIn("event_pipeline", read("tests/test_haulsight.py"))

    def test_nothing_waits_for_an_animation(self):
        """Motion starts from finished content: the script never hides text or charts first."""
        js = read("website/src/site.js")
        self.assertEqual(re.findall(r"gsap\.set\([^)]*(?:opacity|autoAlpha|scaleX|clipPath)[^)]*\)|autoAlpha|pin:true", js), [])


class Links(unittest.TestCase):
    def targets(self):
        for p in PAGES:
            for u in page(p).links:
                yield p, u
            for u in re.findall(r"url\(([^)]+)\)", read(p)):
                yield p, u
        for p in ("README.md", "website/README.md"):
            for u in re.findall(r"\]\(([^)\s]+)\)", read(p)):
                yield p, u

    def test_pages_files_and_anchors_exist(self):
        seen = 0
        for p, u in self.targets():
            if u.startswith(("data:", "mailto:")):
                continue
            if u.startswith(SITE):  # our own site: check the file that will be served
                p, u = "docs/index.html", u[len(SITE):] or "index.html"
            elif u.startswith(CODE):
                p, u = "README.md", u[len(CODE):]
            elif u.startswith("http"):
                continue
            seen += 1
            path, anchor = urldefrag(u)
            full = os.path.normpath(os.path.join(ROOT, os.path.dirname(p), unquote(path))) if path else os.path.join(ROOT, p)
            with self.subTest(page=p, link=u):
                self.assertTrue(os.path.exists(full), full)
                if anchor and full.endswith(".html"):
                    self.assertIn(anchor, page(os.path.relpath(full, ROOT).replace(os.sep, "/")).ids)
        self.assertGreater(seen, 100)

    def test_outside_links_answer(self):
        urls = sorted({html.unescape(u) for _, u in self.targets() if u.startswith("http") and not u.startswith((SITE, CODE))})

        def ask(u):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (link check)"})
                return u, urllib.request.urlopen(req, timeout=10).status
            except urllib.error.HTTPError as e:
                return u, e.code
            except Exception:
                return u, None  # no network, or the site did not answer

        with ThreadPoolExecutor(8) as pool:
            got = dict(pool.map(ask, urls))
        self.assertEqual([u for u, c in got.items() if c in (404, 410)], [])
        silent = [f"{u} ({c})" for u, c in got.items() if c != 200]
        if silent:
            self.skipTest("could not confirm: " + ", ".join(silent))


if __name__ == "__main__":
    unittest.main()
