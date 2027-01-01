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
