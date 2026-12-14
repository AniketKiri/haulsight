"""Draw the event from its box log alone: an animated replay and a track timeline, with no camera pixels.

Both pictures are safe to publish, because they contain only boxes that the model predicted.

Example:
    python make_replay.py --event results/event --size 1280 750
Outputs: replay.gif and timeline.png in the event folder
"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ap = argparse.ArgumentParser()
ap.add_argument("--event", default="results/event")
ap.add_argument("--size", nargs=2, type=int, default=(1280, 750), metavar=("W", "H"))
ap.add_argument("--fps", type=float, default=5)
a = ap.parse_args()
W, H = a.size
COLOURS = {"Albacore": "#2a9d8f", "Yellowfin tuna": "#e9a820", "Bigeye tuna": "#d1495b", "Opah": "#7b5ea7", "Mahi mahi": "#3a7ca5", "OTHER": "#777777"}
df = pd.read_csv(f"{a.event}/boxes.csv"); event = json.load(open(f"{a.event}/event.json"))
fish = df[df.label != "person"].copy(); fish["track"] = fish.track.astype(int)
flagged = {r["track"] for r in event["items_for_review"]}
counted = [t for t, n in fish.track.value_counts().sort_index().items() if n >= 3]   # same rule as the pipeline
number = {t: k + 1 for k, t in enumerate(counted)}
start, end = event["haul_window_s"] if isinstance(event["haul_window_s"], list) else (df.t_seconds.min(), df.t_seconds.max())

fig, ax = plt.subplots(figsize=(8, 2.2 + 0.4 * len(counted)))
for t in counted:
    d = fish[fish.track == t]; y = len(counted) - number[t]
    for r in d.itertuples(): ax.barh(y, 1 / a.fps, left=r.t_seconds, height=0.55, color=COLOURS.get(r.label, "#777777"))
    ax.text(end + 0.5, y, "sent to a human" if t in flagged else "accepted", va="center", fontsize=9, color="#b3261e" if t in flagged else "#2e6b34")
ax.axvspan(start, end + 1 / a.fps, color="#000000", alpha=0.05, zorder=0)
ax.set_yticks(range(len(counted))); ax.set_yticklabels([f"Fish {number[t]}" for t in reversed(counted)])
ax.set_xlim(0, end + 3.2); ax.set_xlabel("clip time (s); grey = simulated haul window"); ax.set_title("Species guess for each tracked fish, frame by frame")
shown = [l for l in COLOURS if l in set(fish[fish.track.isin(counted)].label)]
ax.legend([plt.Rectangle((0, 0), 1, 1, color=COLOURS[l]) for l in shown], shown, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=len(shown), frameon=False)
for side in ("top", "right"): ax.spines[side].set_visible(False)
fig.savefig(f"{a.event}/timeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 6.4 * H / W + 0.5))
frames = sorted(df.frame.unique())
def draw(f):
    ax.clear(); ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[]); ax.set_facecolor("#f4f1ea")
    d = df[df.frame == f]; ax.set_title(f"What the model sees, {d.t_seconds.iloc[0]:.1f} s (boxes only, no camera image)", fontsize=10)
    for r in d.itertuples():
        if r.label == "person":
            ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fc="#9aa0a6", alpha=0.45, lw=0)); ax.text((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, "person\n(blurred)", ha="center", va="center", fontsize=7)
        elif int(r.track) in number:
            c = COLOURS.get(r.label, "#777777")
            ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, ec=c, lw=2.5)); ax.text(r.x1, r.y1 - 8, f"Fish {number[int(r.track)]}: {r.label} {r.confidence:.2f}", fontsize=8, color=c, weight="bold")
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.92)
FuncAnimation(fig, draw, frames=frames).save(f"{a.event}/replay.gif", writer=PillowWriter(fps=a.fps), dpi=90)
print(f"{a.event}/replay.gif: {len(frames)} frames, {os.path.getsize(a.event + '/replay.gif') / 1e6:.1f} MB; {a.event}/timeline.png")
