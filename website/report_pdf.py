"""Builds the PDF Trust Report from website/src/trust_report.tex.

    python website/report_pdf.py       # -> reports/trust_report.tex and reports/trust_report.pdf (needs pdflatex)

The .tex in website/src holds the wording. [[file>key>key|format]] is filled in from a results file, and %%NAME%% by a table
or curve made here. The filled-in .tex is kept beside the PDF, so tests/test_site.py can check it without LaTeX.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from haulsight import dashboard as dash  # noqa: E402
from website import build as site  # noqa: E402

OUT = os.path.join(dash.ROOT, "reports")
FISH = ["Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi", "OTHER"]
ERRORS = [("missed", "Missed"), ("wrong_species", "Wrong species"), ("duplicate", "Duplicate box"), ("localisation", "Right species, box misplaced"),
          ("class_and_loc", "Wrong species, box misplaced"), ("background", "Box with no fish")]


def tex(s):
    """LaTeX form of a formatted value"""
    return re.sub(r"^-", "$-$", s).replace("%", "\\%").replace("×", "$\\times$")


def value(path, f):
    if path.startswith("fast>"):  # how many times faster the compressed model is
        return tex(dash.derive(f, dash.faster(*path.split(">")[1:])))
    if path.startswith("loss>"):  # what compression costs, against the full-precision export
        f = f.replace("00001", "0.0001")
        return tex(dash.derive(f, [[dash.ACC, ["metrics", f"{m}/{path[5:]}", "mAP50"]] for m in ("fp32_openvino", "int8_openvino")]))
    return tex(site.value(path, f))


def species():
    rows = []
    for c in FISH:
        g = lambda k, f="f3": value(f"sp>{c}>{k}", f)
        side = lambda s: f"{g(s + '_ap50')} & [{g(s + '_ap50_ci_camera_lo')}, {g(s + '_ap50_ci_camera_hi')}]"
        scored = not str(dash.lookup(*site.source(f"sp>{c}>unseen_flag"))).startswith("unusable")
        rows.append(f"{'Other fish' if c == 'OTHER' else c} & {g('seen_support', 'int')} & {g('unseen_support', 'int')} & {side('seen')} & {side('unseen') if scored else '-- & not scored'}")
    return " \\\\\n".join(rows) + r" \\"


def errors():
    rows = []
    for k, name in ERRORS:
        key = k + "_per_100_labelled_fish"; base = "eb>models>int8>fish_rates"
        v = lambda s: f"{value(f'{base}>{s}>rates>{key}>value', 'f1')} & [{value(f'{base}>{s}>rates>{key}>ci_camera>0', 'f1')}, {value(f'{base}>{s}>rates>{key}>ci_camera>1', 'f1')}]"
        d = f"{base}>difference>{key}"
        star = "$^*$" if dash.lookup(*site.source(d + ">real_difference")) else ""
        rows.append(f"{name} & {v('seen_test')} & {v('unseen_test')} & {value(d + '>unseen_minus_seen', 'sf1')} & [{value(d + '>ci_camera>0', 'sf1')}, {value(d + '>ci_camera>1', 'sf1')}]{star}")
    return " \\\\\n".join(rows) + r" \\"


def points(kind, s):
    if kind == "reliability":  # bins with at least 30 detections
        pts = [(b[3] * 100, b[4] * 100) for b in dash.lookup(dash.CAL, ["splits", s, "reliability_after"]) if b[2] >= 30]
    else:
        pts = [(i, v * 100) for i, v in enumerate(dash.lookup(site.OUTCOMES, ["splits", s, "review_curve_caught_at_percent"]))]
    return " ".join(f"({a:g},{b:.2f})" if kind == "curve" else f"({a:.1f},{b:.1f})" for a, b in pts)


def fill():
    t = open(os.path.join(site.SRC, "trust_report.tex"), encoding="utf-8").read()
    parts = {"SPECIES": species(), "ERRORS": errors(), "KNOWN": dash.KNOWN[1:].upper(), "NEW": dash.NEW[1:].upper()}
    for s, n in (("seen_test", "SEEN"), ("unseen_test", "UNSEEN")):
        parts["REL_" + n], parts["CURVE_" + n] = points("reliability", s), points("curve", s)
    for k, v in parts.items():
        t = t.replace(f"%%{k}%%", v)
    t = site.TOKEN.sub(lambda m: value(m[1], m[2]), t)
    assert "%%" not in t and not site.TOKEN.search(t)
    return t


def build():
    filled = fill(); name = "trust_report"
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write(filled)
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, name + ".tex"), "w", encoding="utf-8").write(filled)
        shutil.copyfile(os.path.join(site.SRC, "media", "deck.jpg"), os.path.join(d, "deck.jpg"))
        for _ in range(2):  # twice, for the references
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name + ".tex"], cwd=d, capture_output=True, text=True, errors="replace")
            if r.returncode:
                raise SystemExit(r.stdout[-3000:])
        log = open(os.path.join(d, name + ".log"), errors="replace").read()
        for w in re.findall(r"(?:Overfull|LaTeX Warning).*", log):
            print("  latex:", w)
        shutil.copyfile(os.path.join(d, name + ".pdf"), os.path.join(OUT, name + ".pdf"))
    print("reports/trust_report.pdf", f"{os.path.getsize(os.path.join(OUT, name + '.pdf')) / 1e3:.0f} kB")


if __name__ == "__main__":
    build()
