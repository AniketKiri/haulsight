/* Puts the figures on the page. Without scripts the drawings stay hidden and nothing else changes. */
const CARDS = /*CARDS*/, SVG = "http://www.w3.org/2000/svg", $id = (i) => document.getElementById(i);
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
