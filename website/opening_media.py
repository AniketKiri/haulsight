"""Makes the pictures for the opening of the site from the stock originals, which are kept outside this repository.

    python website/opening_media.py <folder with the original media> <folder with the blurred clip frames>

Only cropped, graded, blurred and compressed frames are written, to website/src/media/open/. CREDITS.md lists the sources.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "media", "open")
NV, END_V, RATE = 91, 20.4, 50  # boat frames, spread over the first 20.4 s of the video, which has 50 frames a second
NL, FPS_L = 49, 2.6   # lens frames, 0 to 18.5 s
T_V = [END_V * i / (NV - 1) for i in range(NV)]
# centre of the boat, by eye, at a time in seconds
BOAT = [(0, 1125, 677), (2, 1199, 672), (4, 1250, 668), (6, 1277, 660), (8, 1227, 665), (10, 1201, 672), (12, 1214, 685), (14, 1167, 692), (16, 1068, 698), (18, 1011, 708), (20.5, 1003, 719)]
# the hull number every 1/2.1 s, by eye, on the review sheet (1.103 sheet pixels to one video pixel, from 165 left and 70 above the boat centre in BOAT)
HULL = [(144, 101), (144, 101), (142, 102), (145, 102), (149, 101), (145, 104), (153, 107), (152, 107), (149, 106), (154, 106), (164, 105), (172, 105), (190, 109), (198, 109), (194, 108),
        (210, 106), (212, 105), (210, 105), (204, 102), (202, 102), (196, 102), (196, 101), (188, 100), (187, 98), (190, 93), (188, 94), (193, 93), (208, 88), (218, 85), (218, 84),
        (243, 84), (241, 83), (243, 82), (241, 82), (237, 82), (228, 84), (216, 82), (206, 82), (200, 84), (195, 84), (190, 86), (186, 88), (184, 90), (182, 92)]
# the outline of the bridge against the sky and sea in photo 88784, in its own pixels
EDGE = [(1234, 300), (1375, 437), (1475, 577), (1475, 606), (1505, 628), (1510, 1125), (1494, 1212), (1469, 1362), (1431, 1587), (1419, 1612), (1262, 1737), (1250, 1775), (1075, 2615)]


STILL = 10  # the clip frame used as a still in "How it works" and in the sharing picture


def soft(im, box, r, pad=6):
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rounded_rectangle(box, pad, fill=255)
    return Image.composite(im.filter(ImageFilter.GaussianBlur(r)), im, m.filter(ImageFilter.GaussianBlur(pad / 2)))


def grade(im, ex=1, wb=(1, 1, 1), sat=1, g=1):
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255 * np.array(wb, np.float32) * ex
    a = np.clip(a, 0, 1) ** g; y = (a @ np.array([.2126, .7152, .0722], np.float32))[..., None]; a = y + (a - y) * sat
    lo, hi = np.array([13, 20, 25], np.float32) / 255, np.array([250, 240, 226], np.float32) / 255  # one shared tone: cool blacks, warm whites
    return Image.fromarray((np.clip(lo + a * (hi - lo), 0, 1) * 255).astype(np.uint8))


def save(im, name, q):
    p = os.path.join(OUT, name + ".webp"); im.save(p, quality=q, method=6); return os.path.getsize(p)


def boat(t):
    """by eye"""
    return [float(np.interp(t, [b[0] for b in BOAT], [b[k] for b in BOAT])) for k in (1, 2)]


def track(video):
    """The boat's position in every frame of the video. Points on the boat are followed from frame to frame; the slow drift of that sum is taken out with BOAT."""
    v = cv2.VideoCapture(video); fps = v.get(cv2.CAP_PROP_FPS); assert round(fps) == RATE, fps
    at = [boat(0)]; old = None
    while True:
        ok, im = v.read()
        if not ok or len(at) > END_V * fps + 2:
            break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if old is not None:
            x, y = map(int, at[-1]); m = np.zeros_like(g); m[y - 45:y + 28, x - 110:x + 110] = 255
            p = cv2.goodFeaturesToTrack(old, 150, .02, 4, mask=m); q, found, _ = cv2.calcOpticalFlowPyrLK(old, g, p, None, winSize=(21, 21))
            at.append([a + b for a, b in zip(at[-1], np.median((q - p)[found[:, 0] == 1].reshape(-1, 2), 0))])
        old = g
    at = np.array(at); t = np.arange(len(at)) / fps; eye = np.array([boat(k) for k in t]); w = int(fps * 4) | 1; pad = np.pad(eye - at, ((w // 2,) * 2, (0, 0)), "edge")
    drift = np.stack([np.convolve(pad[:, k], np.ones(w) / w, "valid") for k in (0, 1)], 1); print("tracking drift, px", np.abs(eye - at).max(0).round(1)); at = at + drift
    return lambda s: [float(np.interp(s, t, at[:, k])) for k in (0, 1)]


def hull(s, pos):
    """Middle of the hull number: measured by eye every 1/2.1 s, carried along with the tracked boat in between."""
    ts = np.arange(len(HULL)) / 2.1; k = min(int(s * 2.1), len(HULL) - 2); w = s * 2.1 - k; out = []
    for j in (k, k + 1):
        e, p = boat(ts[j]), pos(ts[j]); out.append([int(e[0]) - 165 + HULL[j][0] / 1.103 - p[0], int(e[1]) - 70 + HULL[j][1] / 1.103 - p[1]])
    p = pos(s); return [p[i] + out[0][i] * (1 - w) + out[1][i] * w for i in (0, 1)]


def vessel(job):
    path, i, (x, y), (hx, hy) = job; im = Image.open(path).convert("RGB")
    im = soft(im, (int(hx - 24), int(hy - 12), int(hx + 21), int(hy + 12)), 8, 4)
    d = np.clip((i / (NV - 1) - .35) / .65, 0, 1); d = d * d * (3 - 2 * d)  # sunset, then slowly dusk
    im = grade(im.filter(ImageFilter.GaussianBlur(.45)), .96 - .17 * d, (1 - .13 * d, .98 - .05 * d, 1 + .05 * d), .8 - .08 * d)
    x0 = int(np.clip(x - 300, 0, 1920 - 600))
    return save(im, f"v{i:02d}", 62 if i == 0 else 42), save(im.crop((x0, 0, x0 + 600, 1080)), f"p{i:02d}", 62 if i == 0 else 52) if i % 2 == 0 or i == 0 else 0, x0


def lens(job):
    path, i = job; raw = Image.open(path).convert("RGB")
    a = np.asarray(raw.convert("L").filter(ImageFilter.GaussianBlur(2))).astype(float); c = (934, 541); r = np.arange(12, 290); ang = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    prof = np.array([a[(c[1] + r * np.sin(t)).astype(int), (c[0] + r * np.cos(t)).astype(int)] for t in ang])
    rs = []
    for p, t in zip(prof, ang):
        if .15 < t / np.pi < 1.0:  # the lower blades are lit, so their edge is clear
            rs.append(r[int(np.argmax(np.gradient(p)))])
    dark = a < 34; yy, xx = np.nonzero(dark[c[1] - 200:c[1] + 200, c[0] - 200:c[0] + 200]); near = np.hypot(yy - 200, xx - 200) < np.median(rs) * 1.25 + 6
    mid = (float(xx[near].mean()) + c[0] - 200, float(yy[near].mean()) + c[1] - 200) if near.sum() > 50 else c
    im = grade(soft(raw, (760, 250, 1130, 430), 13, 60), .74, (1.0, .97, .98), .55, 1.15)
    save(im, f"l{i:02d}", 48); save(im.crop((634, 0, 1234, 1080)), f"m{i:02d}", 50) if i % 2 == 0 else 0
    return float(np.median(rs)), mid


def stills(O):
    s = Image.open(O + "/precurseur_side_88784.jpg").convert("RGB"); W, H = s.size
    m = Image.new("L", s.size, 0); ImageDraw.Draw(m).polygon([(EDGE[0][0] - 40, 0), *EDGE, (W, H), (W, 0)], fill=255); m = m.filter(ImageFilter.GaussianBlur(1.6))
    g = np.asarray(grade(s, .96, (1.0, .97, .9), .6, 1.1)).astype(np.float32)
    ys = np.arange(H); ex = np.interp(ys, [p[1] for p in EDGE], [p[0] for p in EDGE]); d = np.arange(W)[None, :] - ex[:, None]
    k = .16 + .84 * np.clip(d / 620, 0, 1) ** .9                  # the leading edge is in shadow
    k *= 1 - .97 * np.clip((np.arange(W)[None, :] - (W - 760)) / 700, 0, 1) ** 1.4  # and the far end falls into the dark
    g = np.array([13, 20, 25]) + (g - np.array([13, 20, 25])) * k[..., None]
    im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)); im.putalpha(m)
    im = im.crop((1000, 400, W, 2500)); im = im.resize((round(im.width * .85), round(im.height * .85)), Image.LANCZOS); print("side", im.size, save(im, "side", 58) // 1024, "KB")
    b = Image.open(O + "/precurseur_bridge_45847.jpg").convert("RGB")
    for q in [(1528, 1568, 1588, 1590), (1400, 1346, 1424, 1362), (990, 1398, 1026, 1416), (18, 1340, 124, 1390), (1815, 1240, 2010, 1660)]:
        b = soft(b, q, 14, 8)
    b = grade(b.filter(ImageFilter.GaussianBlur(.9)), .95, (.95, .97, 1.05), .68, 1.08).crop((0, 570, 1920, 1650)); return monitor(b)


def monitor(b):
    """Cuts the glass out of the photo's monitor, so that the footage can be shown behind the real frame, and makes its shadow, reflection and glow."""
    a = np.asarray(b).astype(np.float32); g = cv2.GaussianBlur(a.mean(2), (0, 0), 1.1); X0, Y0, X1, Y1 = 1330, 690, 1800, 1080
    low, high = np.median(g[850:950, 1500:1650]), np.median(g[830:960, 1732:1752]); dark = (g < (low + high) / 2).astype(np.uint8)
    n, lab = cv2.connectedComponents(dark, connectivity=4); glass = (lab == lab[900, 1560]).astype(np.uint8); ys, xs = np.nonzero(glass)
    assert 1370 < xs.min() and xs.max() < 1740 and 770 < ys.min() and ys.max() < 1010, (xs.min(), xs.max(), ys.min(), ys.max())
    glass = cv2.morphologyEx(cv2.morphologyEx(glass, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))  # smooth, with rounded corners
    m = np.clip(cv2.GaussianBlur(glass.astype(np.float32), (0, 0), 1.5), 0, 1)          # as soft as the photo's own edges
    inside, outside = cv2.distanceTransform(glass, cv2.DIST_L2, 5), cv2.distanceTransform(1 - glass, cv2.DIST_L2, 5)
    # four corners from straight lines through the sides, and how far the top and bottom edges bow
    rows = np.arange(ys.min() + 25, ys.max() - 25); L = np.polyfit(rows, [np.nonzero(glass[y])[0].min() for y in rows], 1); R = np.polyfit(rows, [np.nonzero(glass[y])[0].max() + 1 for y in rows], 1)
    cols = np.arange(xs.min() + 30, xs.max() - 30); T = np.polyfit(cols, [np.nonzero(glass[:, x])[0].min() for x in cols], 2); B = np.polyfit(cols, [np.nonzero(glass[:, x])[0].max() + 1 for x in cols], 2)
    quad = []
    for side, edge in ((L, T), (R, T), (R, B), (L, B)):
        y = 890.
        for _ in range(20):
            x = np.polyval(side, y); y = np.polyval(edge, x)
        quad.append([round(float(x), 1), round(float(y), 1)])
    bow = [round(float(np.polyval(e, (quad[i][0] + quad[k][0]) / 2) - (quad[i][1] + quad[k][1]) / 2), 1) for e, i, k in ((T, 0, 1), (B, 3, 2))]
    print("glass corners", quad, "bow", bow)
    cut = lambda im: Image.fromarray(np.dstack([np.asarray(im), np.uint8(255 * (1 - m))]))
    for name, im, q in (("bridge", b, 62), ("bridge_soft", b.filter(ImageFilter.GaussianBlur(9)), 50), ("bridge_dark", Image.new("RGB", b.size, (13, 20, 25)), 40)):
        print(name, save(cut(im), name, q) // 1024, "KB")
    s = np.s_[Y0:Y1, X0:X1]; yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32); c = np.mean(quad, 0); u, v = (xx - c[0]) / 170, (yy - c[1]) / 105
    lit = np.clip(yy - quad[0][1], 0, 40) / 40                                            # the frame's shadow is deeper along the top
    k = .62 * np.exp(-inside[s] / 5) + (.30 * (1 - lit) + .10) * np.exp(-inside[s] / 16) + .34 * np.clip(np.hypot(u, v) - .82, 0, 1) ** 1.3 * 1.6
    shade = np.zeros((*k.shape, 4), np.uint8); shade[..., :3] = (8, 11, 13); shade[..., 3] = 255 * np.clip(k, 0, .9) * (outside[s] < 6); print("shadow", save(Image.fromarray(shade), "glass_dark", 70) // 1024, "KB")
    seen = np.clip(a - np.array([13, 20, 25]), 0, 255); wide = cv2.GaussianBlur(seen, (0, 0), 7); grain = seen - cv2.GaussianBlur(seen, (0, 0), 2.2)   # what the dark glass reflects, and the photo's grain
    body = seen[s] / 255 * np.array([176, 178, 172], np.float32) * (.50 * np.exp(-outside[s] / 4.5) + .17 * np.exp(-outside[s] / 18))[..., None]
    light = m[s][..., None] * np.clip(wide[s] * .85 + 5 + grain[s] * 1.1, 0, 255) + (1 - m[s][..., None]) * body
    print("light", save(Image.fromarray(np.clip(light, 0, 255).astype(np.uint8)), "glass_light", 88) // 1024, "KB")
    return {"quad": quad, "bow": bow, "at": [X0, Y0]}


def clip(F):
    """The approved clip without its box and label. opening.js draws those, from boxes.json, once the lens is wide enough to show them whole."""
    order = [*range(3, 24), *range(22, 3, -1)]  # frames 3 to 23, forwards then backwards, so the loop has no jump
    with tempfile.TemporaryDirectory() as t:
        for k, i in enumerate(order):
            Image.open(f"{F}/frame_{i:02d}.png").convert("RGB").crop((0, 0, 1280, 750)).save(f"{t}/{k:02d}.png")
        for name, vf, q in (("clip", "scale=1280:750", 27), ("clip_small", "scale=800:-2", 27)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "5", "-i", f"{t}/%02d.png", "-vf", vf + ",format=yuv420p", "-c:v", "libx264", "-crf", str(q), "-preset", "slow", "-tune", "stillimage", "-g", "5",
                            "-movflags", "+faststart", "-an", os.path.join(OUT, name + ".mp4")], check=True)
            print(name, os.path.getsize(os.path.join(OUT, name + ".mp4")) // 1024, "KB")
    Image.open(f"{F}/frame_{STILL:02d}.png").convert("RGB").crop((0, 0, 1280, 750)).save(os.path.join(OUT, "..", "deck.jpg"), quality=84, optimize=True, progressive=True)
    B = list(csv.DictReader(open(os.path.join(os.path.dirname(OUT), "..", "..", "..", "results", "event_showcase", "boxes.csv"), encoding="utf-8")))  # what event_pipeline.py wrote for these frames
    assert [int(b["frame"]) for b in B] == list(range(21))  # one fish in every frame
    return [[f"{B[i - 3]['label'].replace(' tuna', '')} {float(B[i - 3]['confidence']):.2f}", "#5ff0d8", *(int(B[i - 3][k]) for k in ("x1", "y1", "x2", "y2"))] for i in order]


if __name__ == "__main__":
    O, F = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); boats = O + "/pexels_vessel_15774455.mp4"
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(7) as ex:
        still, cl, pos = ex.submit(stills, O), ex.submit(clip, F), ex.submit(track, boats)
        pick = "+".join(f"eq(n,{round(x * RATE)})" for x in T_V)
        jobs = [subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", boats, "-vf", f"select='{pick}'", "-fps_mode", "passthrough", f"{t}/v%02d.png"]),
                subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-i", O + "/pexels_lens_5245970.mp4", "-vf", f"fps={FPS_L}:start_time=0", "-frames:v", str(NL), f"{t}/l%02d.png"])]
        assert not any(j.wait() for j in jobs); pos = pos.result(); when = [round(x * RATE) / RATE for x in T_V]; at = [pos(x) for x in when]
        v = list(ex.map(vessel, [(f"{t}/v{i + 1:02d}.png", i, at[i], hull(when[i], pos)) for i in range(NV)])); r = list(ex.map(lens, [(f"{t}/l{i + 1:02d}.png", i) for i in range(NL)])); glass = still.result(); box = cl.result()
    w = np.array([1, 2, 3, 2, 1]) / 9; even = lambda q: np.convolve(np.pad(np.array(q, float), 2, "edge"), w, "valid")  # the measured opening wobbles a little from frame to frame
    hole, mx, my = np.maximum.accumulate(even([x for x, _ in r])[NL // 6:]), even([m[0] for _, m in r]), even([m[1] for _, m in r]); hole = np.r_[np.full(NL // 6, hole[0]), hole]
    print("boat KB", sum(x[0] for x in v) // 1024, "first", v[0][0] // 1024, "phone", sum(x[1] for x in v) // 1024, "first", v[0][1] // 1024); print("hole", [round(x) for x in hole])
    json.dump({"boat": [[round(c, 1) for c in p] for p in at], "px": [x[2] for x in v], "hole": [round(x, 1) for x in hole], "mid": [[round(a, 1), round(b, 1)] for a, b in zip(mx, my)], "box": box, "still": STILL - 3, "glass": glass},
              open(os.path.join(OUT, "opening.json"), "w"), separators=(",", ":"))
