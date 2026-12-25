"""Draw the event from its box log alone: an animated replay and a track timeline, with no camera pixels.

Both pictures are safe to publish, because they contain only boxes that the model predicted.

Example:
    python make_replay.py --event results/event --size 1280 750
Outputs: replay.gif and timeline.png in the event folder (--only timeline redraws just timeline.png)
"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from label_layout import overlap, place

ap = argparse.ArgumentParser()
ap.add_argument("--event", default="results/event")
ap.add_argument("--size", nargs=2, type=int, default=(1280, 750), metavar=("W", "H"))
ap.add_argument("--fps", type=float, default=5)
ap.add_argument("--only", choices=["both", "timeline"], default="both", help="timeline: redraw timeline.png and leave replay.gif alone")
a = ap.parse_args()
W, H = a.size
COLOURS = {"Albacore": "#145c57", "Yellowfin tuna": "#d9a02b", "Bigeye tuna": "#7c5295", "Opah": "#7b5ea7", "Mahi mahi": "#3a7ca5", "OTHER": "#777777"}  # same as the timeline
TEXT_COLOURS = {"Yellowfin tuna": "#7a5a00"}   # darker gold for label text, so it reads on the light background
df = pd.read_csv(f"{a.event}/boxes.csv"); event = json.load(open(f"{a.event}/event.json"))
fish = df[df.label != "person"].copy(); fish["track"] = fish.track.astype(int)
flagged = {r["track"] for r in event["items_for_review"]}
counted = [t for t, n in fish.track.value_counts().sort_index().items() if n >= 3]   # same rule as the pipeline
number = {t: k + 1 for k, t in enumerate(counted)}
start, end = event["haul_window_s"] if isinstance(event["haul_window_s"], list) else (df.t_seconds.min(), df.t_seconds.max())

# Timeline: one row per counted fish, a strip per frame in the colour of the species named, and the review decision.
# Names, counts and confidences are read from boxes.csv and event.json. The dataset sentence restates the README.
TL_COLOURS = {k: COLOURS[k] for k in ("Albacore", "Yellowfin tuna", "Bigeye tuna")}
INK, MUTE, EMPTY = "#1c2f42", "#4a5f73", "#eceff0"
DATASET_NOTE = "All three fish are labelled albacore in the dataset."   # README: Fishnet labels all the fish in this sequence as albacore
assert len(counted) == 3, "DATASET_NOTE says three fish; check it against the README before changing it"
assert "int8" in event.get("model", ""), "the footer says compressed model"
review = {r["track"]: r for r in event["items_for_review"]}
plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(11, 5.4), facecolor="white"); ax = fig.add_axes([.085, .2, .565, .53])
n_rows = len(counted)
for t in counted:
    g = fish[fish.track == t]; y = n_rows - number[t]
    ax.barh(y, end - start + 1 / a.fps, left=start, height=.5, color=EMPTY, zorder=1)
    for r in g.itertuples(): ax.barh(y, 1 / a.fps, left=r.t_seconds, height=.5, color=TL_COLOURS.get(r.label, COLOURS.get(r.label, "#777777")), zorder=2)
    ax.text(start - .2, y, f"Fish {number[t]}", ha="right", va="center", fontsize=14, weight="bold", color=INK)
    names, mc = g.label.unique(), g.confidence.mean()
    if t in review: assert abs(mc - review[t]["mean_conf"]) < .005, (t, mc, review[t]["mean_conf"])
    what = f"{len(names)} different names" if len(names) > 1 else f"{names[0]} every time"
    sent = t in flagged
    ax.text(end + .55, y + .13, "Sent to a person" if sent else "Accepted", fontsize=13.5, weight="bold", va="center", color="#a84e39" if sent else "#145c57", clip_on=False)
    ax.text(end + .55, y - .17, f"{what}, average confidence {mc:.2f}", fontsize=10.5, va="center", color=MUTE, clip_on=False)
ax.set(xlim=(start, end + 1 / a.fps), ylim=(-.5, n_rows - .5), yticks=[]); ax.set_xticks(range(int(start), int(end) + 1, 2))
ax.tick_params(length=0, labelsize=11, labelcolor=MUTE); ax.set_xlabel("Seconds into the clip", fontsize=11.5, color=MUTE)
for side in ax.spines.values(): side.set_visible(False)
changed = [t for t in counted if t in flagged and fish[fish.track == t].label.nunique() > 1]
title = (f"The model kept changing its mind about Fish {number[changed[0]]}, so it asked for a person" if len(changed) == 1 and len(flagged & set(counted)) == 1
         else "Species guess for each tracked fish, and which ones went to a person")
fig.text(.03, .925, title, fontsize=17, weight="bold", color=INK)
fig.text(.03, .865, "Each coloured strip is the species the model named in that moment. " + DATASET_NOTE, fontsize=11.5, color=MUTE)
present = set(fish[fish.track.isin(counted)].label)
x = .085
for l, c in [*[(l, c) for l, c in TL_COLOURS.items() if l in present], *[(l, COLOURS.get(l, "#777777")) for l in sorted(present - set(TL_COLOURS))], ("Fish not detected", EMPTY)]:
    fig.add_artist(plt.Rectangle((x, .79), .018, .026, color=c, transform=fig.transFigure)); fig.text(x + .024, .803, l, fontsize=11, va="center", color=INK); x += .04 + len(l) * .0092
fig.text(.03, .035, f"One demonstration clip, compressed model. The haul window ({start:g} to {end:g} s) is simulated. Source: {a.event}/boxes.csv", fontsize=9.5, color=MUTE)
fig.savefig(f"{a.event}/timeline.png", dpi=150); plt.close(fig)
plt.rcParams.update(matplotlib.rcParamsDefault); matplotlib.use("Agg")
if a.only == "timeline":
    print(f"{a.event}/timeline.png"); raise SystemExit

fig, ax = plt.subplots(figsize=(6.4, 6.4 * H / W + 0.5))
frames = sorted(df.frame.unique())
def draw(f):
    ax.clear(); ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[]); ax.set_facecolor("#f4f1ea")
    d = df[df.frame == f]; ax.set_title(f"What the model sees, {d.t_seconds.iloc[0]:.1f} s (boxes only, grey = blurred person)", fontsize=10)
    d = d[(d.label == "person") | d.track.isin([str(t) for t in number] + list(number))]
    rects = {r.Index: (r.x1, r.y1, r.x2, r.y2) for r in d.itertuples()}; taken, renderer = [], fig.canvas.get_renderer()
    for r in sorted(d.itertuples(), key=lambda r: r.label == "person"):            # fish labels get the first choice of space
        person, (x1, y1, x2, y2) = r.label == "person", rects[r.Index]
        c = "#555b61" if person else COLOURS.get(r.label, "#777777")
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, **(dict(fc="#9aa0a6", alpha=0.45, lw=0) if person else dict(fill=False, ec=c, lw=2.5))))
        t = ax.text(0, 0, "person" if person else f"Fish {number[int(r.track)]}: {r.label} {r.confidence:.2f}", fontsize=8, color=c if person else TEXT_COLOURS.get(r.label, c), weight="normal" if person else "bold", va="top")
        e = t.get_window_extent(renderer); inv = ax.transData.inverted(); (u1, v1), (u2, v2) = inv.transform((e.x0, e.y0)), inv.transform((e.x1, e.y1))
        size = (abs(u2 - u1) + 8, abs(v2 - v1) + 6)
        if person:                                                                 # inside its own box, clear of everything else
            others = [q for k, q in rects.items() if k != r.Index and not (d.label[k] == "person")] + taken
            spots = [((x1 + x2 - size[0]) / 2, y1 + f * (y2 - y1 - size[1])) for f in (0.5, 0.2, 0.8, 0.0, 1.0)]
            spots = [(x, y, x + size[0], y + size[1]) for x, y in spots if x >= 0 and x + size[0] <= W and size[0] <= x2 - x1 and size[1] <= y2 - y1]
            at = next((q for q in spots if not any(overlap(q, o) for o in others)), None)
            if at: taken.append(at)
        else: at = place(size, (x1, y1, x2, y2), taken, list(rects.values()), (W, H), gap=6)   # avoid fish boxes and person areas
        if at: t.set_position((at[0] + 4, at[1] + 3))
        else: t.remove()
        if at and not person:                                                      # a label placed away from its box gets a thin leader line
            cx, cy = min(max((at[0] + at[2]) / 2, x1), x2), min(max((at[1] + at[3]) / 2, y1), y2)   # nearest point on the box
            lx, ly = min(max(cx, at[0]), at[2]), min(max(cy, at[1]), at[3])                          # nearest point on the label
            if ((lx - cx) ** 2 + (ly - cy) ** 2) ** .5 > 14: ax.plot([cx, lx], [cy, ly], color=c, lw=1, zorder=1)
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92)
FuncAnimation(fig, draw, frames=frames).save(f"{a.event}/replay.gif", writer=PillowWriter(fps=a.fps), dpi=90)
print(f"{a.event}/replay.gif: {len(frames)} frames, {os.path.getsize(a.event + '/replay.gif') / 1e6:.1f} MB; {a.event}/timeline.png")
