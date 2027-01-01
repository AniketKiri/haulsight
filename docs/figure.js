/* The drawing engine below is Hairline.
MIT License

Copyright (c) 2026 Lucas Marques

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
(() => {
/* hairline kernel sha256:346b48bdef2cdfafd5343eba01494255cf75f9c078e6fcd1aafc62bab62980a1 */
/*
 * HL: everything a figure may call. Read this index; the code under it is the
 * package's src/core, unchanged, and a figure should not need to read it.
 *
 * Every figure is drawn in a 400 × 320 viewBox. World space is x/y on the
 * ground and z up. Plates are filled with the ground colour and painted back
 * to front, so a nearer one covers a farther one: append in that order. At
 * the default camera, Cam(45, 0.5, S), +x runs down to the right and +y down
 * to the left, so the corner with the largest x and y is nearest the viewer:
 * append by ascending x + y, from the far corner (smallest x and y) to it.
 *
 * Camera
 *   Cam(azDeg, k, S)                       a camera: azimuth in degrees, k = sin(elevation) (0.5 is the 2:1 view), S = scale
 *   fit(C, points, cx, cy)                 centres the box of [x, y, z] points on (cx, cy); call it once, before proj
 *                                          it only centres, it never scales: choose S by trying values, with the most extreme pose in points.
 *                                          The six figures use S 1.42 to 2.12; the boxes they fit come out 230 to 310 wide and 180 to 245 tall
 *   proj(C)                                returns P(x, y, z), which gives [sx, sy]
 *   unproj(C, sx, sy, z)                   the world [x, y] under a screen point, on the plane at height z
 *   facing(C)                              returns front(sample): whether a ring sample faces the camera
 * Rounded solids
 *   rrect(u0, v0, u1, v1, r, n)            a rounded rectangle, as a ring of samples {u, v, nu, nv}
 *   circ(R, n)                             a circle, as a ring
 *   rings(x0, y0, x1, y1, r, b)            [ring, inner]: a rounded footprint and its crease ring, inset by b
 *                                          r, the corner radius, is cut to half the shorter side. b, the crease's inset in world units
 *                                          (0.6 to 2.2 in the figures), must stay under half the shorter side or the crease turns inside out
 *   prism(P, front, ring, inner, z0, z1)   {sil, crease}: a solid standing from z0 to z1, as two path strings
 *   ringAt(P, ring, z)                     the ring's points, projected at height z
 *   run(ring, keep)                        the one cyclic run of samples that pass keep
 *   hull(points)                           the convex hull of screen points
 *   extremes(P, ring)                      [left, right, nearest] samples: where dashed drops fall from
 *   fillet(points, radii, n)               rounds every vertex of a closed polygon; returns the new points
 *                                          radii is an array, one radius per vertex, each cut to half its shorter edge; a single number gives NaN.
 *                                          n is the steps round each corner, default 4: each vertex becomes n + 1 points
 *   ghost(P, front, ring, z0, depth)       a reflection's path {d, y0, y1}; reflect() draws it for you
 * Paths and numbers
 *   poly(points)                           a closed path string
 *   open(points)                           an open polyline string
 *   seg(a, b)                              one segment between two screen points [sx, sy], as its own subpath; project world points with P first
 *   clamp(v, a, b)
 *   lerp(a, b, t)
 *   rad(deg)
 *   r2(n)                                  two decimals
 * The continuous clock: one spring per moving number
 *   spring(x, opts)                        at rest on x; write .t to retarget; opts {k, c, m, eps}, default k 100, c 18, m 1
 *   stepS(sp, dt)                          advances by dt seconds; returns whether it is still moving
 * The discrete clock: a 700ms tween on (.32, .72, 0, 1)
 *   tween(v, dur)                          at rest on v; dur defaults to 700 (ms)
 *   tset(tw, to, now, delay)               retargets from where it is, after delay ms: the stagger
 *                                          the same target again does nothing, so calling it on every pointer move is safe
 *   tval(tw, now)                          its value at now
 *   tdone(tw, now)                         whether it has landed
 *   bezier(x1, y1, x2, y2)                 a CSS cubic-bezier, as a function of progress
 *   EASE_LIFT                              the lift curve itself
 *   reducedMotion()                        true when the reader asked for less motion; springs and tweens already land at once
 *   setReducedMotion(on)                   the loop's business, not a figure's
 * Drawing
 *   mk(tag, attrs, parent)                 one svg element: the only way a figure makes a node
 *   solid(parent)                          {g, sil, cr}: a group holding a silhouette path and a crease path
 *   put(solid, paths)                      writes prism()'s {sil, crease} into solid()'s {sil, cr}: sil into sil, crease into cr
 *   flatDot(parent, C, r, cls)             a dot lying on the ground plane; cls is "dot", "dot m" or "dot off"
 *   place(el, point)                       moves a dot or a circle to [sx, sy]
 *   reflect(svg, parent, P, front, ring, z0, depth)   a fading mirror under a solid
 *   fade(svg, y0, y1, a0)                  a vertical fade, as a mask; returns the value for a mask attribute
 * Life
 *   register(stage, tick)                  joins the one frame loop; tick(dt in seconds, now in ms) returns true to ask for another frame; gives {wake, unregister}
 *   pointer(stage, handlers)               {move(point), down(point), leave()}, points in viewBox units; returns its disposer
 *   disposer()                             {add, on, dispose}: collects tear-down, so destroy is bag.dispose
 * The bench's business, not a figure's
 *   css(lightDark)
 *   inject(root)
 *   tour(stage, stops, onStop)             an unseen pointer that walks the stops, [x, y] in viewBox units or null to leave, and gives way to a real one; onStop(i) on each arrival; returns {stop}
 *   LAP                                    the default stops: a diamond around the centre, then a leave
 *
 * Classes, on path, polygon, ellipse and line. They are the whole palette; a
 * figure sets no colour, width or fill of its own.
 *     (none)   filled with the ground colour, medium stroke
 *     sil      the silhouette's stroke        hi    the bright stroke: the only highlight
 *     lo       the dim stroke                 nf    no fill        fo   fill only, no stroke
 *     dash     a dashed guide
 *     dot      a bright dot                   dot m   a medium dot     dot off   a dim dot
 */
var HL = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // packages/hairline/src/core/kernel.ts
  var kernel_exports = {};
  __export(kernel_exports, {
    Cam: () => Cam,
    EASE_LIFT: () => EASE_LIFT,
    LAP: () => LAP,
    bezier: () => bezier,
    circ: () => circ,
    clamp: () => clamp,
    css: () => css,
    disposer: () => disposer,
    extremes: () => extremes,
    facing: () => facing,
    fade: () => fade,
    fillet: () => fillet,
    fit: () => fit,
    flatDot: () => flatDot,
    ghost: () => ghost,
    hull: () => hull,
    inject: () => inject,
    lerp: () => lerp,
    mk: () => mk,
    open: () => open,
    place: () => place,
    pointer: () => pointer,
    poly: () => poly,
    prism: () => prism,
    proj: () => proj,
    put: () => put,
    r2: () => r2,
    rad: () => rad,
    reducedMotion: () => reducedMotion,
    reflect: () => reflect,
    register: () => register,
    ringAt: () => ringAt,
    rings: () => rings,
    rrect: () => rrect,
    run: () => run,
    seg: () => seg,
    setReducedMotion: () => setReducedMotion,
    solid: () => solid,
    spring: () => spring,
    stepS: () => stepS,
    tdone: () => tdone,
    tour: () => tour,
    tset: () => tset,
    tval: () => tval,
    tween: () => tween,
    unproj: () => unproj
  });

  // packages/hairline/src/core/iso.ts
  var clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  var lerp = (a, b, t) => a + (b - a) * t;
  var rad = (d) => d * Math.PI / 180;
  var r2 = (n) => Math.round(n * 100) / 100;
  var poly = (pts) => "M" + pts.map((p) => r2(p[0]) + " " + r2(p[1])).join("L") + "Z";
  var seg = (a, b) => `M${r2(a[0])} ${r2(a[1])}L${r2(b[0])} ${r2(b[1])}`;
  var open = (pts) => pts.length < 2 ? "" : "M" + pts.map((p) => r2(p[0]) + " " + r2(p[1])).join("L");
  var Cam = (azDeg, k, S) => ({ az: rad(azDeg), k, S, ox: 0, oy: 0 });
  function proj(C) {
    const c = Math.cos(C.az), s = Math.sin(C.az), zf = Math.sqrt(1 - C.k * C.k);
    return (x, y, z) => {
      const X = x * c - y * s, Y = x * s + y * c;
      return [C.ox + C.S * X, C.oy + C.S * (Y * C.k - z * zf)];
    };
  }
  function unproj(C, sx, sy, z) {
    const c = Math.cos(C.az), s = Math.sin(C.az), zf = Math.sqrt(1 - C.k * C.k);
    const X = (sx - C.ox) / C.S, Y = ((sy - C.oy) / C.S + z * zf) / C.k;
    return [X * c + Y * s, -X * s + Y * c];
  }
  function fit(C, pts, cx, cy) {
    C.ox = 0;
    C.oy = 0;
    const P = proj(C);
    let a = 1e9, b = -1e9, c = 1e9, d = -1e9;
    for (const p of pts) {
      const q = P(p[0], p[1], p[2]);
      a = Math.min(a, q[0]);
      b = Math.max(b, q[0]);
      c = Math.min(c, q[1]);
      d = Math.max(d, q[1]);
    }
    C.ox = cx - (a + b) / 2;
    C.oy = cy - (c + d) / 2;
  }
  function rrect(u0, v0, u1, v1, r, n = 4) {
    r = Math.max(0, Math.min(r, (u1 - u0) / 2, (v1 - v0) / 2));
    const out = [];
    for (const [cu, cv, a0] of [[u1 - r, v1 - r, 0], [u0 + r, v1 - r, 90], [u0 + r, v0 + r, 180], [u1 - r, v0 + r, 270]])
      for (let k = 0; k <= n; k++) {
        const a = rad(a0 + 90 * k / n), ca = Math.cos(a), sa = Math.sin(a);
        out.push({ u: cu + r * ca, v: cv + r * sa, nu: ca, nv: sa });
      }
    return out;
  }
  function circ(R, n = 96) {
    const out = [];
    for (let k = 0; k < n; k++) {
      const a = k / n * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
      out.push({ u: R * ca, v: R * sa, nu: ca, nv: sa });
    }
    return out;
  }
  function hull(input) {
    const pts = input.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const x = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], up = [];
    for (const p of pts) {
      while (lo.length > 1 && x(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
      lo.push(p);
    }
    for (let i = pts.length - 1; i >= 0; i--) {
      const p = pts[i];
      while (up.length > 1 && x(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop();
      up.push(p);
    }
    lo.pop();
    up.pop();
    return lo.concat(up);
  }
  var ringAt = (P, ring, z) => ring.map((q) => P(q.u, q.v, z));
  var facing = (C) => {
    const s = Math.sin(C.az), c = Math.cos(C.az);
    return (q) => q.nu * s + q.nv * c >= -1e-6;
  };
  function run(ring, keep) {
    const n = ring.length;
    let s = -1;
    for (let i = 0; i < n; i++) if (keep(ring[i]) && !keep(ring[(i + n - 1) % n])) {
      s = i;
      break;
    }
    if (s < 0) return keep(ring[0]) ? ring.slice() : [];
    const out = [];
    for (let k = 0; k < n && keep(ring[(s + k) % n]); k++) out.push(ring[(s + k) % n]);
    return out;
  }
  function prism(P, front, ring, inner, z0, z1) {
    return {
      sil: poly(hull(ringAt(P, ring, z1).concat(ringAt(P, ring, z0)))),
      crease: inner ? open(ringAt(P, run(inner, front), z1)) : ""
    };
  }
  var rings = (x0, y0, x1, y1, r, b) => [
    rrect(x0, y0, x1, y1, r),
    rrect(x0 + b, y0 + b, x1 - b, y1 - b, Math.max(0.3, r - b))
  ];
  function extremes(P, ring) {
    const pr = ring.map((q) => P(q.u, q.v, 0));
    let a = 0, b = 0, c = 0;
    pr.forEach((p, k) => {
      if (p[0] < pr[a][0]) a = k;
      if (p[0] > pr[b][0]) b = k;
      if (p[1] > pr[c][1]) c = k;
    });
    return [ring[a], ring[b], ring[c]];
  }
  function fillet(pts, rs, n = 4) {
    const m = pts.length, out = [];
    for (let i = 0; i < m; i++) {
      const a = pts[(i + m - 1) % m], p = pts[i], b = pts[(i + 1) % m];
      const la = Math.hypot(a[0] - p[0], a[1] - p[1]), lb = Math.hypot(b[0] - p[0], b[1] - p[1]);
      const t = Math.min(rs[i], la / 2, lb / 2);
      const p1 = [p[0] + (a[0] - p[0]) / la * t, p[1] + (a[1] - p[1]) / la * t];
      const p2 = [p[0] + (b[0] - p[0]) / lb * t, p[1] + (b[1] - p[1]) / lb * t];
      for (let k = 0; k <= n; k++) {
        const s = k / n, w = 1 - s;
        out.push([w * w * p1[0] + 2 * w * s * p[0] + s * s * p2[0], w * w * p1[1] + 2 * w * s * p[1] + s * s * p2[1]]);
      }
    }
    return out;
  }
  function ghost(P, front, ring, z0, depth) {
    const f = run(ring, front), lowP = ringAt(P, f, z0 - depth);
    return {
      d: open(lowP) + [f[0], f[f.length - 1]].map((q) => seg(P(q.u, q.v, z0), P(q.u, q.v, z0 - depth))).join(""),
      y0: Math.min(...ringAt(P, f, z0).map((p) => p[1])),
      y1: Math.max(...lowP.map((p) => p[1])) + 2
    };
  }

  // packages/hairline/src/core/motion.ts
  var reduced = false;
  var setReducedMotion = (on) => {
    reduced = on;
  };
  var reducedMotion = () => reduced;
  function spring(x, o = {}) {
    return { x, v: 0, t: x, k: o.k ?? 100, c: o.c ?? 18, m: o.m ?? 1, eps: o.eps ?? 0.01 };
  }
  function stepS(sp, dt) {
    if (reduced) {
      sp.x = sp.t;
      sp.v = 0;
      return false;
    }
    const n = Math.max(1, Math.ceil(dt * 240)), h = dt / n;
    for (let i = 0; i < n; i++) {
      const a = (-sp.k * (sp.x - sp.t) - sp.c * sp.v) / sp.m;
      sp.v += a * h;
      sp.x += sp.v * h;
    }
    if (Math.abs(sp.x - sp.t) < sp.eps && Math.abs(sp.v) < sp.eps * 10) {
      sp.x = sp.t;
      sp.v = 0;
      return false;
    }
    return true;
  }
  function bezier(x1, y1, x2, y2) {
    const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
    const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
    const X = (u) => ((ax * u + bx) * u + cx) * u;
    const Y = (u) => ((ay * u + by) * u + cy) * u;
    const dX = (u) => (3 * ax * u + 2 * bx) * u + cx;
    return (t) => {
      if (t <= 0) return 0;
      if (t >= 1) return 1;
      let u = t;
      for (let i = 0; i < 8; i++) {
        const e = X(u) - t;
        if (Math.abs(e) < 1e-5) break;
        const d = dX(u);
        if (Math.abs(d) < 1e-6) break;
        u -= e / d;
      }
      if (!(u >= 0 && u <= 1) || Math.abs(X(u) - t) > 1e-4) {
        let lo = 0, hi = 1;
        u = t;
        for (let i = 0; i < 24; i++) {
          if (X(u) < t) lo = u;
          else hi = u;
          u = (lo + hi) / 2;
        }
      }
      return Y(u);
    };
  }
  var EASE_LIFT = bezier(0.32, 0.72, 0, 1);
  var tween = (v, dur = 700) => ({ from: v, to: v, t0: -1e9, dur });
  var tval = (tw, now) => {
    const p = clamp((now - tw.t0) / tw.dur, 0, 1);
    return tw.from + (tw.to - tw.from) * (reduced ? 1 : EASE_LIFT(p));
  };
  var tset = (tw, to, now, delay) => {
    if (tw.to === to) return;
    tw.from = tval(tw, now);
    tw.to = to;
    tw.t0 = now + delay;
  };
  var tdone = (tw, now) => reduced || now >= tw.t0 + tw.dur;

  // packages/hairline/src/core/stage.ts
  var NS = "http://www.w3.org/2000/svg";
  function mk(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, String(attrs[k]));
    if (parent) parent.appendChild(e);
    return e;
  }
  function solid(parent) {
    const g = mk("g", {}, parent);
    return { g, sil: mk("path", { class: "sil" }, g), cr: mk("path", { class: "nf lo" }, g) };
  }
  var put = (el, s) => {
    el.sil.setAttribute("d", s.sil);
    el.cr.setAttribute("d", s.crease);
  };
  var flatDot = (parent, C, r, cls) => mk("ellipse", { rx: r2(r * C.S), ry: r2(r * C.S * C.k), class: cls }, parent);
  var place = (el, q) => {
    el.setAttribute("cx", String(r2(q[0])));
    el.setAttribute("cy", String(r2(q[1])));
  };
  var fid = 0;
  function fade(svg, y0, y1, a0 = 0.7) {
    const id = "hl-fd" + ++fid, defs = mk("defs", {}, svg);
    const lg = mk("linearGradient", { id: id + "g", gradientUnits: "userSpaceOnUse", x1: 0, y1: r2(y0), x2: 0, y2: r2(y1) }, defs);
    mk("stop", { offset: 0, "stop-color": "#fff", "stop-opacity": a0 }, lg);
    mk("stop", { offset: 1, "stop-color": "#fff", "stop-opacity": 0 }, lg);
    const m = mk("mask", { id, maskUnits: "userSpaceOnUse", x: 0, y: 0, width: 400, height: 320 }, defs);
    mk("rect", { x: 0, y: 0, width: 400, height: 320, fill: `url(#${id}g)` }, m);
    return `url(#${id})`;
  }
  function reflect(svg, parent, P, front, ring, z0, depth) {
    const r = ghost(P, front, ring, z0, depth);
    const gh = mk("g", { class: "ghost", mask: fade(svg, r.y0, r.y1) }, parent);
    mk("path", { d: r.d }, gh);
  }
  var boards = [];
  var byStage = /* @__PURE__ */ new Map();
  var raf = 0;
  var last = 0;
  var io = null;
  var rm = null;
  function frame() {
    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1e3));
    last = now;
    let any = false;
    for (const b of boards.slice()) if (b.vis && b.awake) {
      try {
        b.awake = !!b.tick(dt, now);
      } catch (err) {
        b.awake = false;
        setTimeout(() => {
          throw err;
        });
      }
      any = any || b.awake;
    }
    raf = any ? requestAnimationFrame(frame) : 0;
  }
  function wake(b) {
    b.awake = true;
    if (!raf) {
      last = performance.now();
      raf = requestAnimationFrame(frame);
    }
  }
  var onMotion = () => {
    setReducedMotion(!!rm?.matches);
    boards.forEach(wake);
  };
  function start() {
    if (io) return;
    io = new IntersectionObserver((es) => {
      for (const e of es) {
        const set = byStage.get(e.target);
        if (!set) continue;
        for (const b of set) {
          b.vis = e.isIntersecting;
          if (b.vis) wake(b);
        }
      }
    }, { rootMargin: "80px" });
    rm = matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(rm.matches);
    rm.addEventListener("change", onMotion);
  }
  function stop() {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    io?.disconnect();
    io = null;
    rm?.removeEventListener("change", onMotion);
    rm = null;
  }
  function register(stage, tick) {
    start();
    const b = { stage, tick, vis: false, awake: true };
    boards.push(b);
    const peers = byStage.get(stage);
    if (peers) {
      for (const p of peers) b.vis = p.vis;
      peers.add(b);
      if (b.vis) wake(b);
    } else {
      byStage.set(stage, /* @__PURE__ */ new Set([b]));
      io.observe(stage);
    }
    tick(0, performance.now());
    let gone = false;
    return {
      wake: () => {
        if (!gone) wake(b);
      },
      unregister: () => {
        if (gone) return;
        gone = true;
        boards = boards.filter((x) => x !== b);
        const set = byStage.get(stage);
        if (set) {
          set.delete(b);
          if (!set.size) {
            byStage.delete(stage);
            io?.unobserve(stage);
          }
        }
        if (!boards.length) stop();
      }
    };
  }
  var handlers = /* @__PURE__ */ new WeakMap();
  var touring = /* @__PURE__ */ new WeakMap();
  function pointer(stage, on) {
    handlers.set(stage, on);
    let tm = 0;
    const pt = (e) => {
      const r = stage.getBoundingClientRect();
      return [(e.clientX - r.left) / r.width * 400, (e.clientY - r.top) / r.height * 320];
    };
    const move = (e) => {
      clearTimeout(tm);
      touring.get(stage)?.hold();
      on.move(pt(e), e);
    };
    const down = (e) => {
      clearTimeout(tm);
      touring.get(stage)?.hold();
      if (e.pointerType !== "mouse") stage.releasePointerCapture?.(e.pointerId);
      if (on.down) on.down(pt(e), e);
      else on.move(pt(e), e);
    };
    const leave = (e) => {
      clearTimeout(tm);
      tm = window.setTimeout(() => {
        on.leave(e);
        touring.get(stage)?.release();
      }, e.pointerType === "mouse" ? 0 : 1400);
    };
    stage.addEventListener("pointermove", move);
    stage.addEventListener("pointerdown", down);
    stage.addEventListener("pointerleave", leave);
    return () => {
      clearTimeout(tm);
      if (handlers.get(stage) === on) handlers.delete(stage);
      stage.removeEventListener("pointermove", move);
      stage.removeEventListener("pointerdown", down);
      stage.removeEventListener("pointerleave", leave);
    };
  }
  var LAP = [[128, 150], [200, 118], [272, 150], [200, 206], null];
  var TRAVEL = 900;
  var DWELL = 1200;
  var REST = 1800;
  var RESUME = 1200;
  var STAGGER = 450;
  var GHOST = { pointerType: "ghost" };
  var started = 0;
  function entry([x, y]) {
    const dx = x - 200, dy = y - 160;
    if (!dx && !dy) return [200, 320];
    const k = Math.min(dx ? (dx > 0 ? 200 : -200) / dx : Infinity, dy ? (dy > 0 ? 160 : -160) / dy : Infinity);
    return [200 + dx * k, 160 + dy * k];
  }
  function tour(stage, stops, onStop) {
    let i = 0;
    let wait = RESUME + STAGGER * (started++ % 4);
    let t = -1;
    let at = null;
    let origin = [200, 320];
    let hand = false, keys = stage.contains(stage.ownerDocument.activeElement);
    let gone = false;
    const leave = () => {
      at = null;
      t = -1;
      handlers.get(stage)?.leave(GHOST);
    };
    const tick = (dt) => {
      if (hand || keys || !stops.length) return false;
      if (reducedMotion()) {
        if (at) leave();
        return false;
      }
      if (wait > 0) {
        wait -= dt * 1e3;
        return true;
      }
      const stop2 = stops[i];
      if (stop2 === null) {
        if (at) leave();
        onStop?.(i);
        i = (i + 1) % stops.length;
        wait = REST;
        return true;
      }
      const h = handlers.get(stage);
      if (!h) return true;
      if (t < 0) {
        origin = at ?? entry(stop2);
        t = 0;
      }
      t = Math.min(TRAVEL, t + dt * 1e3);
      const k = EASE_LIFT(t / TRAVEL);
      at = [origin[0] + (stop2[0] - origin[0]) * k, origin[1] + (stop2[1] - origin[1]) * k];
      h.move(at, GHOST);
      if (t < TRAVEL) return true;
      onStop?.(i);
      i = (i + 1) % stops.length;
      t = -1;
      wait = DWELL;
      return true;
    };
    const take = () => {
      at = null;
      t = -1;
    };
    const give = () => {
      if (hand || keys) return;
      i = 0;
      t = -1;
      wait = RESUME;
      board.wake();
    };
    const me = {
      hold: () => {
        hand = true;
        take();
      },
      release: () => {
        if (!hand) return;
        hand = false;
        give();
      }
    };
    const focusIn = () => {
      keys = true;
      take();
    };
    const focusOut = (e) => {
      if (keys && !stage.contains(e.relatedTarget)) {
        keys = false;
        give();
      }
    };
    stage.addEventListener("focusin", focusIn);
    stage.addEventListener("focusout", focusOut);
    touring.set(stage, me);
    const board = register(stage, tick);
    return {
      stop: () => {
        if (gone) return;
        gone = true;
        board.unregister();
        stage.removeEventListener("focusin", focusIn);
        stage.removeEventListener("focusout", focusOut);
        if (touring.get(stage) === me) touring.delete(stage);
        if (at) leave();
      }
    };
  }
  function disposer() {
    let fns = [];
    return {
      add: (fn) => {
        fns.push(fn);
      },
      on: (target, type, fn, opts) => {
        const h = fn;
        target.addEventListener(type, h, opts);
        fns.push(() => target.removeEventListener(type, h, opts));
      },
      dispose: () => {
        const run2 = fns;
        fns = [];
        for (let i = run2.length - 1; i >= 0; i--) run2[i]();
      }
    };
  }

  // packages/hairline/src/core/styles.ts
  var LIGHT = { plate: "#ffffff", hi: "#232327", edge: "#a4a4ac", mid: "#c3c3c9", lo: "#e0e0e4" };
  var DARK = { plate: "#08090a", hi: "#d0d6e0", edge: "#5b5d64", mid: "#3e3e44", lo: "#29292d" };
  var KEYS = ["plate", "hi", "edge", "mid", "lo"];
  var vars = (p) => KEYS.map((k) => `--hl-${k}:var(--hairline-${k},${p[k]});`).join("");
  var EASE = "cubic-bezier(0.5,0,0.1,1)";
  var SVG = ":where([data-hairline]>svg)";
  function css(lightDark) {
    const both = Object.fromEntries(KEYS.map((k) => [k, `light-dark(${LIGHT[k]},${DARK[k]})`]));
    return [
      // the box, and the palette: light unless something below says otherwise
      `:where([data-hairline]){display:block;position:relative;aspect-ratio:5/4;touch-action:pan-y;user-select:none;-webkit-user-select:none;--hl-sw:var(--hairline-stroke,0.9);${vars(LIGHT)}}`,
      // the page's color-scheme
      lightDark ? `:where([data-hairline]){${vars(both)}}` : "",
      // an ancestor that says dark
      `:where(.dark,[data-theme="dark"]) :where([data-hairline]){${vars(DARK)}}`,
      // the figure's own theme option
      `:where([data-hairline][data-hairline-theme="light"]){${vars(LIGHT)}}`,
      `:where([data-hairline][data-hairline-theme="dark"]){${vars(DARK)}}`,
      `:where([data-hairline]:focus-visible){outline:1.5px solid var(--hl-hi);outline-offset:2px}`,
      `${SVG}{position:absolute;inset:0;width:100%;height:100%;display:block}`,
      // Riffle's live region: read, not seen
      `:where([data-hairline]>[data-hairline-live]){position:absolute;width:1px;height:1px;margin:-1px;padding:0;border:0;overflow:hidden;clip-path:inset(50%);white-space:nowrap}`,
      // the drawing: plates are filled with the plate colour and painted back to front
      `${SVG} :where(path,polygon,ellipse,line){fill:var(--hl-plate);stroke:var(--hl-mid);stroke-width:var(--hl-sw);vector-effect:non-scaling-stroke;stroke-linejoin:round;stroke-linecap:round;transition:stroke 260ms ${EASE}}`,
      `${SVG} :where(.nf){fill:none}`,
      `${SVG} :where(.fo){stroke:none}`,
      `${SVG} :where(.sil){stroke:var(--hl-edge)}`,
      `${SVG} :where(.hi){stroke:var(--hl-hi)}`,
      `${SVG} :where(.lo){stroke:var(--hl-lo)}`,
      `${SVG} :where(.dash){stroke-dasharray:1 3}`,
      `${SVG} :where(.dot){stroke:none;fill:var(--hl-hi);transition:fill 260ms ${EASE}}`,
      `${SVG} :where(.dot.m){fill:var(--hl-edge)}`,
      `${SVG} :where(.dot.off){fill:var(--hl-lo)}`,
      `${SVG} :where(.ghost path){fill:none;stroke:var(--hl-mid)}`
    ].join("");
  }
  var done = /* @__PURE__ */ new WeakSet();
  function inject(root) {
    if (done.has(root)) return;
    done.add(root);
    const doc = root.nodeType === 9 ? root : root.ownerDocument;
    const win = doc.defaultView;
    const text = css(!!win?.CSS?.supports?.("color", "light-dark(#000,#fff)"));
    if (win && "adoptedStyleSheets" in root) {
      try {
        const sheet = new win.CSSStyleSheet();
        sheet.replaceSync(text);
        root.adoptedStyleSheets = [...root.adoptedStyleSheets, sheet];
        return;
      } catch {
      }
    }
    const style = doc.createElement("style");
    style.setAttribute("data-hairline-style", "");
    style.textContent = text;
    (root.nodeType === 9 ? doc.head ?? doc.documentElement : root).appendChild(style);
  }
  return __toCommonJS(kernel_exports);
})();
/* /hairline kernel */

/* Puts the figures on the page. Without scripts the drawings stay hidden and nothing else changes. */
const CARDS = [{"file":"results/trust/fish_outcomes_int8.json","page":"#accuracy","read":"fish-outcomes","title":"Found, misnamed and missed fish","fact":"Of every 100 labelled fish on cameras it knows, 48 got the right name, 12 got the wrong name and 40 were missed. On new cameras it was 34, 23 and 43.","marks":[["L",0,[[0,0.14],[1,0.14]]],["R",1,0.04,0.14,0.15,0.9464],["R",2,0.17,0.14,0.28,0.7112],["T",0,0.16,0.02,"Right name","middle"],["R",1,0.38,0.14,0.49,0.3416],["R",2,0.51,0.14,0.62,0.5264],["T",0,0.5,0.02,"Wrong name","middle"],["R",1,0.72,0.14,0.83,0.812],["R",2,0.85,0.14,0.96,0.8624],["T",0,0.8400000000000001,0.02,"Missed","middle"]]},{"file":"results/trust/error_buckets.json","page":"results.html#fails","read":"mistakes","title":"Kinds of mistake","fact":"Missed fish is the most common mistake: 40.4 in every 100 labelled fish on known cameras and 43.0 on new ones.","marks":[["L",0,[[0.38,0],[0.38,1]]],["T",0,0,0.89,"Missed","start"],["R",1,0.38,0.93,0.9367,0.985],["R",2,0.38,0.865,0.9721,0.92],["T",0,0,0.7233333333333334,"Wrong name","start"],["R",1,0.38,0.7633,0.5403,0.8183],["R",2,0.38,0.6983,0.6801,0.7533],["T",0,0,0.5566666666666668,"Second box","start"],["R",1,0.38,0.5967,0.4362,0.6517],["R",2,0.38,0.5317,0.501,0.5867],["T",0,0,0.39,"Box misplaced","start"],["R",1,0.38,0.43,0.4372,0.485],["R",2,0.38,0.365,0.409,0.42],["T",0,0,0.22333333333333338,"Name and box","start"],["R",1,0.38,0.2633,0.4081,0.3183],["R",2,0.38,0.1983,0.4558,0.2533],["T",0,0,0.05666666666666663,"No fish there","start"],["R",1,0.38,0.0967,0.4508,0.1517],["R",2,0.38,0.0317,0.472,0.0867]]},{"file":"results/trust/calibration_routing_int8.json","page":"results.html#sure","read":"confidence","title":"Is it honest about being unsure?","fact":"After one correction, the average gap between how sure it says it is and how often it is right is 9.1% on known cameras and 3.9% on new ones.","marks":[["L",0,[[0.1,0.14],[1,0.14]]],["L",0,[[0.1,0.14],[0.1,1]]],["L",0,[[0.1,0.14],[1,1]]],["T",0,0.55,0.02,"How sure it says it is","middle"],["T",0,0.13,0.93,"How often it is right","start"],["L",1,[[0.2467,0.4668],[0.3079,0.527],[0.3673,0.6397],[0.4303,0.6276],[0.4888,0.57],[0.55,0.6508],[0.6112,0.7687],[0.6697,0.7833],[0.7291,0.7695],[0.7912,0.871],[0.8497,0.9028],[0.9145,0.9475],[0.9676,0.994]]],["D",1,0.2467,0.4668],["D",1,0.3079,0.527],["D",1,0.3673,0.6397],["D",1,0.4303,0.6276],["D",1,0.4888,0.57],["D",1,0.55,0.6508],["D",1,0.6112,0.7687],["D",1,0.6697,0.7833],["D",1,0.7291,0.7695],["D",1,0.7912,0.871],["D",1,0.8497,0.9028],["D",1,0.9145,0.9475],["D",1,0.9676,0.994],["L",2,[[0.2494,0.3137],[0.3097,0.4023],[0.3691,0.5021],[0.4294,0.4935],[0.4879,0.5777],[0.5518,0.6259],[0.6085,0.6268],[0.6724,0.7102],[0.7318,0.7687],[0.7912,0.8117],[0.8506,0.8564],[0.9091,0.8934],[0.9604,0.9372]]],["D",2,0.2494,0.3137],["D",2,0.3097,0.4023],["D",2,0.3691,0.5021],["D",2,0.4294,0.4935],["D",2,0.4879,0.5777],["D",2,0.5518,0.6259],["D",2,0.6085,0.6268],["D",2,0.6724,0.7102],["D",2,0.7318,0.7687],["D",2,0.7912,0.8117],["D",2,0.8506,0.8564],["D",2,0.9091,0.8934],["D",2,0.9604,0.9372]]},{"file":"results/trust/species.csv","page":"results.html#species","read":"species","title":"Scores for each fish","fact":"On cameras it knows, opah (few examples) scores highest at 0.752 out of 1, and mahi mahi (few examples) lowest at 0.122. The lines show the range each score could fall in.","marks":[["L",0,[[0.38,0],[0.38,1]]],["T",0,0,0.8866666666666666,"Albacore","start"],["L",1,[[0.6168,0.9517],[0.8915,0.9517]]],["D",1,0.8047,0.9517],["L",2,[[0.5034,0.8817],[0.708,0.8817]]],["D",2,0.6373,0.8817],["T",0,0,0.72,"Yellowfin","start"],["L",1,[[0.6596,0.785],[0.7526,0.785]]],["D",1,0.7117,0.785],["L",2,[[0.5288,0.715],[0.6708,0.715]]],["D",2,0.6206,0.715],["T",0,0,0.5533333333333332,"Opah","start"],["L",1,[[0.5995,0.6183],[0.9969,0.6183]]],["D",1,0.8462,0.6183],["T",0,0,0.3866666666666666,"Bigeye","start"],["L",1,[[0.3955,0.4517],[0.7346,0.4517]]],["D",1,0.5883,0.4517],["L",2,[[0.4011,0.3817],[0.4922,0.3817]]],["D",2,0.424,0.3817],["T",0,0,0.22,"Mahi mahi","start"],["L",1,[[0.3819,0.285],[0.6119,0.285]]],["D",1,0.4556,0.285],["L",2,[[0.3893,0.215],[0.5245,0.215]]],["D",2,0.4203,0.215],["T",0,0,0.05333333333333337,"Other fish","start"],["L",1,[[0.4184,0.1183],[0.7681,0.1183]]],["D",1,0.571,0.1183],["L",2,[[0.4129,0.0483],[0.6745,0.0483]]],["D",2,0.5722,0.0483]]},{"file":"results/trust/final_timing.json","page":"results.html#timing","read":"timings","title":"Timings","fact":"The model takes 62.7 ms to check one picture before compressing and 28.3 ms after, on a laptop with one processor thread.","marks":[["T",0,0,0.7899999999999999,"Original","start"],["R",3,0.3,0.7,0.8,0.96],["T",0,1,0.7899999999999999,"62.7 ms","end"],["T",0,0,0.32999999999999996,"Compressed","start"],["R",1,0.3,0.24,0.5257,0.5],["T",0,1,0.32999999999999996,"28.3 ms","end"]]},{"file":"results/trust/adaptation_check.json","page":"results.html#adapting","read":"new-cameras","title":"Learning new cameras","fact":"200 labelled pictures raised its score on new cameras from 0.278 to 0.459. On cameras it already knew, the score fell from 0.518 to 0.458.","marks":[["L",0,[[0.2,0.14],[0.2,1]]],["L",0,[[0.8,0.14],[0.8,1]]],["T",0,0.2,0.02,"Before","middle"],["T",0,0.8,0.02,"After 200 pictures","middle"],["L",1,[[0.2,0.8238],[0.8,0.6953]]],["D",1,0.2,0.8238],["D",1,0.8,0.6953],["T",0,0.16,0.793818401685849,"0.518","end"],["L",2,[[0.2,0.3078],[0.8,0.697]]],["D",2,0.2,0.3078],["D",2,0.8,0.697],["T",0,0.16,0.2777672989200849,"0.278","end"]]},{"file":"results/trust/privacy.json","page":"results.html#privacy","read":"blurring-people","title":"Blurring people","fact":"The automatic blur missed 17.8% of labelled people on known cameras and 19.9% on new ones, so a person must check it.","marks":[["R",2,0.006,0.86,0.042,0.98],["R",2,0.006,0.7,0.042,0.82],["R",2,0.006,0.54,0.042,0.66],["R",2,0.006,0.38,0.042,0.5],["R",2,0.006,0.22,0.042,0.34],["R",2,0.056,0.86,0.092,0.98],["R",2,0.056,0.7,0.092,0.82],["R",2,0.056,0.54,0.092,0.66],["R",2,0.056,0.38,0.092,0.5],["R",2,0.056,0.22,0.092,0.34],["R",2,0.106,0.86,0.142,0.98],["R",2,0.106,0.7,0.142,0.82],["R",2,0.106,0.54,0.142,0.66],["R",2,0.106,0.38,0.142,0.5],["R",2,0.106,0.22,0.142,0.34],["R",2,0.156,0.86,0.192,0.98],["R",2,0.156,0.7,0.192,0.82],["R",2,0.156,0.54,0.192,0.66],["R",2,0.156,0.38,0.192,0.5],["R",2,0.156,0.22,0.192,0.34],["R",0,0.206,0.86,0.242,0.98],["R",0,0.206,0.7,0.242,0.82],["R",0,0.206,0.54,0.242,0.66],["R",0,0.206,0.38,0.242,0.5],["R",0,0.206,0.22,0.242,0.34],["R",0,0.256,0.86,0.292,0.98],["R",0,0.256,0.7,0.292,0.82],["R",0,0.256,0.54,0.292,0.66],["R",0,0.256,0.38,0.292,0.5],["R",0,0.256,0.22,0.292,0.34],["R",0,0.306,0.86,0.342,0.98],["R",0,0.306,0.7,0.342,0.82],["R",0,0.306,0.54,0.342,0.66],["R",0,0.306,0.38,0.342,0.5],["R",0,0.306,0.22,0.342,0.34],["R",0,0.356,0.86,0.392,0.98],["R",0,0.356,0.7,0.392,0.82],["R",0,0.356,0.54,0.392,0.66],["R",0,0.356,0.38,0.392,0.5],["R",0,0.356,0.22,0.392,0.34],["R",0,0.406,0.86,0.442,0.98],["R",0,0.406,0.7,0.442,0.82],["R",0,0.406,0.54,0.442,0.66],["R",0,0.406,0.38,0.442,0.5],["R",0,0.406,0.22,0.442,0.34],["R",0,0.456,0.86,0.492,0.98],["R",0,0.456,0.7,0.492,0.82],["R",0,0.456,0.54,0.492,0.66],["R",0,0.456,0.38,0.492,0.5],["R",0,0.456,0.22,0.492,0.34],["R",0,0.506,0.86,0.542,0.98],["R",0,0.506,0.7,0.542,0.82],["R",0,0.506,0.54,0.542,0.66],["R",0,0.506,0.38,0.542,0.5],["R",0,0.506,0.22,0.542,0.34],["R",0,0.556,0.86,0.592,0.98],["R",0,0.556,0.7,0.592,0.82],["R",0,0.556,0.54,0.592,0.66],["R",0,0.556,0.38,0.592,0.5],["R",0,0.556,0.22,0.592,0.34],["R",0,0.606,0.86,0.642,0.98],["R",0,0.606,0.7,0.642,0.82],["R",0,0.606,0.54,0.642,0.66],["R",0,0.606,0.38,0.642,0.5],["R",0,0.606,0.22,0.642,0.34],["R",0,0.656,0.86,0.692,0.98],["R",0,0.656,0.7,0.692,0.82],["R",0,0.656,0.54,0.692,0.66],["R",0,0.656,0.38,0.692,0.5],["R",0,0.656,0.22,0.692,0.34],["R",0,0.706,0.86,0.742,0.98],["R",0,0.706,0.7,0.742,0.82],["R",0,0.706,0.54,0.742,0.66],["R",0,0.706,0.38,0.742,0.5],["R",0,0.706,0.22,0.742,0.34],["R",0,0.756,0.86,0.792,0.98],["R",0,0.756,0.7,0.792,0.82],["R",0,0.756,0.54,0.792,0.66],["R",0,0.756,0.38,0.792,0.5],["R",0,0.756,0.22,0.792,0.34],["R",0,0.806,0.86,0.842,0.98],["R",0,0.806,0.7,0.842,0.82],["R",0,0.806,0.54,0.842,0.66],["R",0,0.806,0.38,0.842,0.5],["R",0,0.806,0.22,0.842,0.34],["R",0,0.856,0.86,0.892,0.98],["R",0,0.856,0.7,0.892,0.82],["R",0,0.856,0.54,0.892,0.66],["R",0,0.856,0.38,0.892,0.5],["R",0,0.856,0.22,0.892,0.34],["R",0,0.906,0.86,0.942,0.98],["R",0,0.906,0.7,0.942,0.82],["R",0,0.906,0.54,0.942,0.66],["R",0,0.906,0.38,0.942,0.5],["R",0,0.906,0.22,0.942,0.34],["R",0,0.956,0.86,0.992,0.98],["R",0,0.956,0.7,0.992,0.82],["R",0,0.956,0.54,0.992,0.66],["R",0,0.956,0.38,0.992,0.5],["R",0,0.956,0.22,0.992,0.34],["T",0,0,0.04,"Not blurred, per 100 on new cameras","start"]]},{"file":"results/event/summary.json","page":"results.html#size","read":"clip-and-record","title":"The clip with Fish 1","fact":"The clip is 3.83 MB. The record HaulSight wrote about it is 0.58 KB. The squares are drawn to scale.","marks":[["S",0,0.02,0.2,0.66],["S",1,0.02,0.2,0.0081],["T",0,1,0.76,"Video 3.83 MB","end"],["T",0,1,0.2,"Record 0.58 KB","end"]]}], SVG = "http://www.w3.org/2000/svg", $id = (i) => document.getElementById(i);
const URL_ = (i) => "https://github.com/AniketKiri/haulsight/blob/main/results/readable/" + CARDS[i].read + ".md";
/* The card that was pulled, drawn flat and large, with its words. It stays when the pointer leaves, so its link can be followed. */
let shown = -1;
const graph = (i) => {
  const svg = $id("cardg"), W = svg.clientWidth, H = svg.clientHeight, X = (x) => 6 + x * (W - 12), Y = (y) => H - 6 - y * (H - 12);
  if (!W) return;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = CARDS[i].marks.map((m) => {
    const [t, k, a, b, c, d] = m;
    if (t === "R") return `<rect class="k${k}" x="${X(a)}" y="${Y(d)}" width="${X(c) - X(a)}" height="${Y(b) - Y(d)}"/>`;
    if (t === "S") return `<rect class="k${k}" x="${X(a)}" y="${Y(b) - c * (H - 12)}" width="${c * (H - 12)}" height="${c * (H - 12)}"/>`;
    if (t === "L") return `<polyline class="l${k}" points="${a.map((p) => X(p[0]) + "," + Y(p[1])).join(" ")}"/>`;
    if (t === "D") return `<circle class="k${k}" cx="${X(a)}" cy="${Y(b)}" r="4.5"/>`;
    return `<text x="${X(a)}" y="${Y(b)}" text-anchor="${d}">${c}</text>`;
  }).join("");
};
const show = (i) => {
  if (i === shown) return;
  shown = i;
  const c = CARDS[i], both = [1, 2].every((k) => c.marks.some((m) => m[1] === k));
  $id("cardt").textContent = c.title; $id("cardf").textContent = c.fact; $id("cardn").textContent = `${i + 1} of ${CARDS.length}`;
  $id("cardk").style.visibility = both ? "visible" : "hidden"; $id("file").href = c.page; $id("raw").href = URL_(i);
  graph(i);
  const g = $id("cardg"); g.classList.remove("in"); void g.getBoundingClientRect(); g.classList.add("in");
};
const caption = {
  set textContent(v) { if (+v) show(v - 1); },
  open: (i) => { if (matchMedia("(hover:hover)").matches) $id("file").click(); },
};
const hairline = ({ name, range, mount }) => {
  const stage = $id(name);
  if (!stage) return;
  stage.closest("figure").hidden = false;
  stage.setAttribute("data-hairline", "");
  HL.inject(document);
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 400 320"); svg.setAttribute("aria-hidden", "true");
  stage.append(svg);
  if (name === "files") {
    stage.closest("section").classList.add("drawn"); $id("card").hidden = false;
    show(0); new ResizeObserver(() => graph(shown)).observe($id("cardg"));
  }
  mount({ stage, svg, read: caption }, range[1]);
  if (name === "files") [["cardp", -1], ["cardq", 1]].forEach(([b, d]) => { $id(b).onclick = () => caption.pull((shown + d + CARDS.length) % CARDS.length); });
};

{
/**
 * A drawer of eight cards: Hairline's own Riffle figure by Lucas Marques (MIT, see LICENSE), changed so that
 * each card is one of our results files, with a small graph of it on its face. Pulling a card shows it large beside the drawer, and clicking opens the result in plain words.
 */
const {
  Cam, clamp, facing, fillet, fit, hull, open, poly, proj, rad, ringAt, rrect, run, seg,
  tdone, tset, tval, tween, disposer, mk, place, pointer, reflect, register,
} = HL;

const N = 8, W = 84, H = 54, G = 13, TW = 22, TH = 7, TABS = [6, 31, 56], TK = 1.4;
const REST = -12, BACK = -24, FWD = 20, LIFT = 30;
const X0 = -5, X1 = W + 5, Y0 = -9, Y1 = (N - 1) * G + 9, WH = 20, WR = 6, WT = 2.4;

/** A run of points ordered left to right on screen. */
const LR = (pts) => (pts[0][0] <= pts[pts.length - 1][0] ? pts : pts.slice().reverse());

/** The tray, which never moves: `far` is painted before the cards, `near` after them; each entry is [d, class]. */
function tray(P, front, outer, inner) {
  // far half: body, the rim's inner edge, and the floor seam along the far walls
  const far = [
    [poly(hull(ringAt(P, outer, 0).concat(ringAt(P, outer, WH)))), "sil"],
    [poly(ringAt(P, inner, WH)), "nf"],
    [open(ringAt(P, run(inner, (q) => !front(q)), 2.5)), "nf lo"],
  ];
  // near half: one opaque piece from the rim's inner edge down to the floor
  const iF = LR(ringAt(P, run(inner, front), WH)), oT = LR(ringAt(P, run(outer, front), WH)), oB = LR(ringAt(P, run(outer, front), 0));
  // a finger pull, set into the front
  const hx = (X0 + X1) / 2, onFront = (ring) => ring.map((q) => P(q.u, Y1, q.v));
  const near = [
    [poly([...iF, oT[oT.length - 1], ...oB.slice().reverse(), oT[0]]), "fo"],
    [open(oT), "nf lo"],
    [open(iF), "nf"],
    [open([oT[0], ...oB, oT[oT.length - 1]]), "nf sil"],
    [poly(onFront(rrect(hx - 11, 6.5, hx + 11, 12.5, 3, 5))), "nf"],
    [poly(onFront(rrect(hx - 9.4, 8, hx + 9.4, 11, 1.5, 5))), "nf lo"],
  ];
  return { far, near };
}

/** Card i, back to front: its number (8 at the back), which of three tab positions it takes, and its filleted outline, upright in its own plane. */
function card(i) {
  const n = N - i, t0 = TABS[(N - 1 - i) % 3];
  const shape = fillet(
    [[0, 0], [W, 0], [W, H], [t0 + TW, H], [t0 + TW, H + TH], [t0, H + TH], [t0, H], [0, H]],
    [1, 1, 3.2, 1.8, 2.4, 2.4, 1.8, 3.2],
  );
  return { n, t0, shape };
}

/** A card's graph, laid on its face: one path for each kind of mark and colour. The words are left off and drawn as short lines. */
function graphOn(marks, at) {
  const out = {}, put = (k, d) => { out[k] = (out[k] || "") + d; };
  const box = (x0, y0, x1, y1) => poly([at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)]);
  for (const [t, k, a, b, c, d] of marks) {
    if (t === "R") put("k" + k, box(a, b, c, d));
    else if (t === "S") put("k" + k, box(a, b, a + c * 36 / 70, b + c));
    else if (t === "L") put("l" + k, open(a.map((p) => at(p[0], p[1]))));
    else if (t === "D") put("k" + k, box(a - .012, b - .024, a + .012, b + .024));
    else if (d === "start") put("l0", seg(at(a, b + .03), at(a + .22, b + .03)));
  }
  return out;
}

/** Card i leaning th degrees (negative leans back) and lifted by `lift`: its paths, and where its eight punches sit. */
function pose(P, i, t0, shape, th, lift) {
  const yb = i * G, s = Math.sin(rad(th)), c = Math.cos(rad(th));
  const w = (u, v) => P(u, yb + v * s, v * c + lift);
  const wb = (u, v) => P(u, yb + v * s - TK * c, v * c + TK * s + lift);
  const punch = [];
  for (let k = 0; k < 8; k++) punch.push(w(t0 + TW / 2 + ((k % 4) - 1.5) * 3.6, H + TH / 2 + (0.5 - Math.floor(k / 4)) * 2.8));
  return {
    back: poly(shape.map((p) => wb(p[0], p[1]))),
    face: poly(shape.map((p) => w(p[0], p[1]))),
    head: seg(w(6, H - 6), w(40, H - 6)),
    graph: graphOn(CARDS[N - i - 1].marks, (x, y) => w(7 + x * 70, 7 + y * 36)),
    punch,
  };
}

function mount({ stage, svg, read }, value) {
  const bag = disposer();
  let stag = value;

  // The camera is fitted to the tray with a card lifted, so nothing leaves the frame in any pose.
  const C = Cam(45, 0.5, 1.62);
  fit(C, [[X0, Y0, 0], [X1, Y1, -8], [X1, Y0, 0], [X0, Y1, 0], [X0, Y0, H + TH], [X1, Y0, H + TH + LIFT]], 200, 166);
  const P = proj(C), front = facing(C);
  const outer = rrect(X0, Y0, X1, Y1, WR, 6), inner = rrect(X0 + WT, Y0 + WT, X1 - WT, Y1 - WT, WR - WT, 6);
  const paths = tray(P, front, outer, inner);

  const g = mk("g", {}, svg);
  reflect(svg, g, P, front, outer, 0, 14);
  for (const [d, cls] of paths.far) mk("path", { d, class: cls }, g);

  const cards = [];
  for (let i = 0; i < N; i++) {
    const { n, t0, shape } = card(i);
    const grp = mk("g", {}, g);
    const back = mk("path", { class: "lo" }, grp), face = mk("path", { class: "sil" }, grp);
    const head = mk("path", { class: "nf" }, grp), inks = Object.fromEntries(["k0", "l0", "k3", "k1", "k2", "l1", "l2"].map((c) => [c, mk("path", { class: "ink " + c }, grp)]));
    // the card's number, punched in a 4 × 2 grid on its tab
    const punch = [];
    for (let k = 0; k < 8; k++) punch.push(mk("circle", { r: 1.05, class: "dot " + (k === n - 1 ? "m" : "off") }, grp));
    cards.push({ n, t0, shape, grp, back, face, head, inks, punch, a: tween(REST), z: tween(0) });
  }

  for (const [d, cls] of paths.near) mk("path", { d, class: cls }, g);

  // hit bands: oblique strips along the RESTING top edges. They never move, and nothing draws them.
  const top = (i) => P(W / 2, i * G + H * Math.sin(rad(REST)), H * Math.cos(rad(REST)));
  const c0 = top(0), c1 = top(1), d = [c1[0] - c0[0], c1[1] - c0[1]];
  const px0 = P(0, 0, 0), px1 = P(1, 0, 0), ex = [px1[0] - px0[0], px1[1] - px0[1]];
  const HALF = W / 2 + 6, det = d[0] * ex[1] - d[1] * ex[0];

  /** The card whose band holds the point, in the band's own (s, r) coordinates; -1 outside. */
  function hit([x, y]) {
    const qx = x - c0[0], qy = y - c0[1];
    const s = (qx * ex[1] - qy * ex[0]) / det, r = (d[0] * qy - d[1] * qx) / det;
    if (Math.abs(r) > HALF || s < -0.5 || s > N + 1) return -1;
    return clamp(Math.round(s), 0, N - 1);
  }

  function draw(i, th, lift) {
    const cd = cards[i], q = pose(P, i, cd.t0, cd.shape, th, lift);
    cd.back.setAttribute("d", q.back);
    cd.face.setAttribute("d", q.face);
    cd.head.setAttribute("d", q.head);
    for (const c in q.graph) cd.inks[c].setAttribute("d", q.graph[c]);
    cd.punch.forEach((el, k) => place(el, q.punch[k]));
  }

  const B = register(stage, (_dt, now) => {
    let moving = false;
    cards.forEach((cd, i) => { draw(i, tval(cd.a, now), tval(cd.z, now)); if (!tdone(cd.a, now) || !tdone(cd.z, now)) moving = true; });
    return moving;
  });
  bag.add(B.unregister);

  let act = -1;
  bag.on(stage, "click", () => { if (act >= 0) read.open(N - act - 1); });
  const caption = (a) => (a < 0 ? "rest" : String(N - a).padStart(2, "0"));
  /** Pulls card a (-1 puts them all back). The stagger spreads out from the card pulled, or the one let go. */
  function setActive(a) {
    if (a === act) return;
    const now = performance.now(), from = a >= 0 ? a : act;
    act = a;
    cards.forEach((cd, i) => {
      const delay = Math.abs(i - from) * stag;
      const th = a < 0 ? REST : i < a ? BACK : i > a ? FWD : 0;
      tset(cd.a, th, now, delay); tset(cd.z, a === i ? LIFT : 0, now, delay);
      cd.grp.classList.toggle("on", i === a); cd.face.classList.toggle("hi", i === a); cd.head.classList.toggle("hi", i === a); cd.punch[cd.n - 1].classList.toggle("m", i !== a);
    });
    read.textContent = caption(a);
    B.wake();
  }

  read.pull = (i) => setActive(N - 1 - i);
  bag.add(pointer(stage, { move: (p) => setActive(hit(p)), leave: () => setActive(-1) }));
  bag.add(() => svg.replaceChildren());

  return {
    set: (v) => { stag = v; },
    destroy: bag.dispose,
  };
}

hairline({
  name: "files",
  means: "Eight cards in a tray: the one under the pointer stands up, and its neighbours lean away in turn.",
  rules: [1, 2, 8, 10],
  range: [0, 40, 90],
  tour: [[160, 160], [200, 120], [280, 120], null],
  mount,
});

}
{
/**
 * A camera on a mast above a deck with five fish. The fish under the pointer rises a little,
 * and the camera's frame slides over to it with its sight lines. Leaving returns the frame to the middle fish.
 */
const { Cam, facing, fillet, fit, open, poly, prism, proj, rad, ringAt, rings, seg, unproj,
  tdone, tset, tval, tween, disposer, mk, place, pointer, put, reflect, register, solid } = HL;

const W = 116, D = 92, TOP = 7, THICK = 2.6, LIFT = 6, REST = 3, PAD = 3.5;
const LENS = [31, 9, 73];
/** Where each fish lies: x, y, turn in degrees, size. Painted in this order, far to near. */
const FISH = [[52, 24, 10, 1], [94, 27, -28, .92], [25, 60, 62, .9], [59, 54, -14, 1.08], [92, 76, 12, .96]];
const BODY = fillet([[17, 0], [9, 4.8], [0, 5.6], [-9, 2.4], [-12, 1.3], [-18, 6], [-15.6, 0], [-18, -6], [-12, -1.3], [-9, -2.4], [0, -5.6], [9, -4.8]],
  [2, 7, 9, 6, 1.4, .8, 1, .8, 1.4, 6, 9, 7]);
const GILL = [[8.2, 3.6], [6.6, 1.8], [6.1, 0], [6.6, -1.8], [8.2, -3.6]];

function mount({ stage, svg, read }) {
  const bag = disposer(), C = Cam(45, .5, 1.86);
  fit(C, [[0, 0, 0], [W, D, 0], [W, 0, 0], [0, D, 0], [4, 4, 80], [W, D, -8]], 200, 160);
  const P = proj(C), front = facing(C), g = mk("g", {}, svg);

  // the deck and its planks
  const [ring, inner] = rings(0, 0, W, D, 9, 2);
  reflect(svg, g, P, front, ring, 0, 12);
  put(solid(g), prism(P, front, ring, inner, 0, TOP));
  for (let y = 15.4; y < D - 8; y += 15.4) mk("path", { d: seg(P(5, y, TOP), P(W - 5, y, TOP)), class: "nf lo" }, g);

  // the mast, the camera on it and its lens
  const box = (x0, y0, x1, y1, r, b, z0, z1) => { const [a, c] = rings(x0, y0, x1, y1, r, b); put(solid(g), prism(P, front, a, c, z0, z1)); };
  box(5, 5, 13, 13, 3, .9, TOP, TOP + 3);
  box(7.2, 7.2, 10.8, 10.8, 1.8, .5, TOP + 3, 67);
  box(3, 3.5, 30, 14.5, 2.4, 1.1, 67, 79);
  const disc = (r) => poly(Array.from({ length: 28 }, (_, i) => P(30, LENS[1] + r * Math.cos(i / 14 * Math.PI), LENS[2] + r * Math.sin(i / 14 * Math.PI))));
  mk("path", { d: disc(4.1) }, g); mk("path", { d: disc(2.2), class: "sil" }, g);

  // the frame and the four sight lines lie on the deck, under the fish
  const sight = mk("path", { class: "nf dash" }, g), frame = mk("path", { class: "nf hi" }, g);

  const fish = FISH.map(([x, y, turn, size], i) => {
    const c = Math.cos(rad(turn)) * size, s = Math.sin(rad(turn)) * size, at = ([a, b]) => [x + a * c - b * s, y + a * s + b * c];
    const body = BODY.map(at), xs = body.map((p) => p[0]), ys = body.map((p) => p[1]);
    const x0 = Math.min(...xs) - PAD, x1 = Math.max(...xs) + PAD, y0 = Math.min(...ys) - PAD, y1 = Math.max(...ys) + PAD;
    const grp = mk("g", {}, g);
    return { x, y, body, gill: GILL.map(at), eye: at([12, 1.4]), box: [x0, y0, x1, y1], z: tween(i === REST ? LIFT : 0), was: null,
      under: mk("path", {}, grp), top: mk("path", { class: i === REST ? "sil hi" : "sil" }, grp), cut: mk("path", { class: "nf" }, grp), dot: mk("circle", { r: 1.1, class: "dot m" }, grp) };
  });
  const edge = fish[REST].box.map((v) => tween(v));
  let drawn = "";

  const B = register(stage, (_dt, now) => {
    let moving = false;
    for (const f of fish) {
      const z = TOP + tval(f.z, now);
      if (!tdone(f.z, now)) moving = true;
      if (z === f.was) continue;
      f.was = z;
      const flat = (pts, h) => pts.map((p) => P(p[0], p[1], h));
      f.under.setAttribute("d", poly(flat(f.body, z))); f.top.setAttribute("d", poly(flat(f.body, z + THICK)));
      f.cut.setAttribute("d", open(flat(f.gill, z + THICK))); place(f.dot, P(f.eye[0], f.eye[1], z + THICK));
    }
    const [x0, y0, x1, y1] = edge.map((t) => tval(t, now)), key = [x0, y0, x1, y1].join();
    if (edge.some((t) => !tdone(t, now))) moving = true;
    if (key !== drawn) {
      drawn = key;
      const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      frame.setAttribute("d", poly(ringAt(P, rings(x0, y0, x1, y1, 2.5, .6)[0], TOP)));
      sight.setAttribute("d", corners.map((q) => seg(P(...LENS), P(q[0], q[1], TOP))).join(""));
    }
    return moving;
  });
  bag.add(B.unregister);

  let act = REST;
  const choose = (i, name) => {
    read.textContent = name;
    if (i === act) return;
    const now = performance.now(); act = i;
    fish.forEach((f, j) => { tset(f.z, j === i ? LIFT : 0, now, 0); f.top.classList.toggle("hi", j === i); });
    edge.forEach((t, k) => tset(t, fish[i].box[k], now, 0));
    B.wake();
  };
  /** The fish whose resting place is nearest the pointer on the deck; none when the pointer is off the deck. */
  const move = ([sx, sy]) => {
    const [x, y] = unproj(C, sx, sy, TOP);
    if (x < -4 || y < -4 || x > W + 4 || y > D + 4) return choose(REST, "rest");
    const far = fish.map((f) => Math.hypot(f.x - x, f.y - y)), i = far.indexOf(Math.min(...far));
    choose(i, "fish " + (i + 1));
  };
  bag.add(pointer(stage, { move, leave: () => choose(REST, "rest") }));
  bag.add(() => svg.replaceChildren());
  return { set: () => {}, destroy: bag.dispose };
}

hairline({
  name: "deck",
  means: "A camera above a deck: point at a fish and the camera's frame moves to it.",
  rules: [1, 4, 5, 8],
  range: [0, 0.5, 1],
  tour: [[240, 150], [130, 200], [275, 210], null],
  mount,
});

}
})();
