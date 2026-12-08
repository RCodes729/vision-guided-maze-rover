// Landing page controller: preloader, scroll -> chapter float -> 3D world + DOM, cursor, magnetic buttons, page transition.
// Smooth scrolling keeps the NATIVE scrollbar, keyboard and anchor links: the page scrolls normally and only the values
// that drive the animation are eased (a lerped copy of scrollY). On touch devices and with reduced motion the raw value is used.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const html = document.documentElement;
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const coarse = window.matchMedia("(pointer: coarse)").matches;
const clamp01 = (t) => Math.min(1, Math.max(0, t));
const sstep = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- split text (word by word)
function splitWords(el) {
  let n = 0;
  const walk = (node, grad) => {
    Array.from(node.childNodes).forEach((c) => {
      if (c.nodeType === 3) {
        const frag = document.createDocumentFragment();
        c.textContent.split(/(\s+)/).forEach((tok) => {
          if (!tok) return;
          if (/^\s+$/.test(tok)) { frag.appendChild(document.createTextNode(" ")); return; }
          const w = document.createElement("span"), inner = document.createElement("span");
          w.className = "w"; inner.textContent = tok; inner.style.setProperty("--i", n++);
          if (grad) inner.className = "grad-text";
          w.appendChild(inner); frag.appendChild(w);
        });
        c.replaceWith(frag);
      } else if (c.nodeType === 1) {
        const g = c.classList.contains("grad-text");
        if (g) c.classList.remove("grad-text");
        walk(c, grad || g);
      }
    });
  };
  const label = el.textContent.trim();
  walk(el, false);
  el.setAttribute("aria-label", label);
  $$(".w", el).forEach((w) => w.setAttribute("aria-hidden", "true"));
}
$$(".split").forEach(splitWords);
if (reduced) $$(".split").forEach((s) => s.classList.add("in"));

// ---------------------------------------------------------------- ARIA* bars (values copied from results/E2_dynamic_summary.csv, column expanded_mean)
(function bars() {
  const rows = [
    ["Perfect maze", 5335.8, 2945.0, 1361.8], ["Braided", 5296.9, 2762.8, 2170.9], ["Open field", 4583.2, 1591.1, 1262.6],
    ["Weighted terrain", 5991.2, 2693.4, 2122.7], ["Heuristic trap", 5495.3, 1527.8, 1013.7], ["Rooms and doors", 5370.8, 1972.4, 1736.8],
  ];
  const scale = 7200, host = $("#bars");
  const fmt = (v) => Math.round(v).toLocaleString("en-US");
  host.innerHTML = rows.map(([name, a, d, r]) => {
    const bar = (cls, v) => `<div class="bar ${cls}" style="--w:${(v / scale * 100).toFixed(1)}%"><i></i><b>${fmt(v)}</b></div>`;
    return `<div class="bar-row"><label>${name}</label><div class="bar-set">${bar("a", a)}${bar("d", d)}${bar("r", r)}</div></div>`;
  }).join("");
})();

// ---------------------------------------------------------------- chapters (measured, re-measured on resize)
const chapters = $$(".ch").map((el) => ({
  el, keep: el.dataset.keep || "", copy: $(".copy:not(.strip-title), .finale", el), splits: $$(".split", el), top: 0, span: 1,
}));
chapters.forEach((c) => { c.el.style.height = c.el.dataset.len + "vh"; });
let vh = window.innerHeight;
function measure() {
  vh = window.innerHeight;
  chapters.forEach((c) => { c.top = c.el.getBoundingClientRect().top + window.scrollY; c.span = Math.max(1, c.el.offsetHeight - vh); });
}
function cfFromY(y) {
  for (let i = chapters.length - 1; i >= 0; i--) {
    if (y >= chapters[i].top - 0.5) return i + clamp01((y - chapters[i].top) / chapters[i].span);
  }
  return 0;
}

// ---------------------------------------------------------------- stat counters (finale)
const counters = $$("[data-count]");
let countersRun = false;
function runCounters() {
  if (countersRun) return; countersRun = true;
  if (reduced) return;
  counters.forEach((el) => {
    const target = parseFloat(el.dataset.count), d = parseInt(el.dataset.decimals || "0", 10), t0 = performance.now();
    const fmt = (v) => (el.dataset.prefix || "") + v.toFixed(d) + (el.dataset.suffix || "");
    const tick = (now) => { const f = Math.min(1, (now - t0) / 1500); el.textContent = fmt(target * (1 - Math.pow(1 - f, 3))); if (f < 1) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
}

// ---------------------------------------------------------------- preloader with real progress (three.js bytes + page images + scene build)
const pre = { el: $("#pre"), num: $("#pre-num"), bar: $("#pre-bar") };
const prog = { three: 0, js: 0, imgs: 0 };
let shown = 0, loadDone = false;
html.classList.add("loading");
function target() { return prog.three * 0.62 + prog.js * 0.06 + prog.imgs * 0.32; }
function paintPre() {
  shown += (target() - shown) * 0.18; if (target() - shown < 0.0015) shown = target();
  const pct = Math.round(shown * 100);
  pre.num.textContent = pct; pre.bar.style.width = pct + "%";
  if (!loadDone) requestAnimationFrame(paintPre);
}
requestAnimationFrame(paintPre);

async function fetchModule(url, onp) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("HTTP " + r.status);
  const total = parseInt(r.headers.get("Content-Length") || "0", 10);
  const reader = r.body.getReader(), chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length; if (total) onp(got / total);
  }
  onp(1);
  return URL.createObjectURL(new Blob(chunks, { type: "text/javascript" }));
}
function trackImages() {
  const imgs = $$("img"); let n = 0;
  if (!imgs.length) { prog.imgs = 1; return; }
  const one = () => { n++; prog.imgs = n / imgs.length; };
  imgs.forEach((im) => { if (im.complete) one(); else { im.addEventListener("load", one, { once: true }); im.addEventListener("error", one, { once: true }); } });
}
trackImages();

let world = null;
async function loadWorld() {
  try {
    const url = await fetchModule("/static/vendor/three.module.js", (p) => { prog.three = p; });
    const THREE = await import(url);
    const mod = await import("./hero3d.js");
    prog.js = 0.5;
    world = mod.createWorld(THREE, $("#world"), { reducedMotion: reduced });
    prog.js = 1;
    if (!world) throw new Error("WebGL unavailable");
    world.onLost = () => { $("#world").classList.remove("ready"); html.classList.add("no3d"); world = null; };
  } catch (e) {
    console.warn("3D world unavailable, using the static illustration.", e);
    world = null; html.classList.add("no3d"); prog.three = prog.js = 1;
  }
}

// ---------------------------------------------------------------- cursor, magnetic buttons, launch transition
const finePointer = window.matchMedia("(pointer: fine)").matches && !coarse;
const cur = { x: -100, y: -100, rx: -100, ry: -100 };
const dot = $("#cursor-dot"), ring = $("#cursor-ring");
if (finePointer && !reduced) {
  html.classList.add("has-cursor");
  window.addEventListener("pointermove", (e) => {
    cur.x = e.clientX; cur.y = e.clientY;
    dot.style.transform = `translate(${cur.x}px,${cur.y}px)`;
    ring.classList.toggle("big", !!(e.target.closest && e.target.closest("a, button, [data-cursor]")));
  }, { passive: true });
  const mags = $$(".magnetic");
  window.addEventListener("pointermove", (e) => {
    mags.forEach((m) => {
      const r = m.getBoundingClientRect(), mx = r.left + r.width / 2, my = r.top + r.height / 2, dx = e.clientX - mx, dy = e.clientY - my;
      if (Math.hypot(dx, dy) < Math.max(r.width, 90) * 0.8) m.style.transform = `translate(${(dx * 0.22).toFixed(1)}px,${(dy * 0.28).toFixed(1)}px)`;
      else if (m.style.transform) m.style.transform = "";
    });
  }, { passive: true });
}
$$("[data-launch]").forEach((a) => a.addEventListener("click", (e) => {
  if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  if (reduced) { location.href = a.href; return; }
  html.classList.add("leaving");
  setTimeout(() => { location.href = a.href; }, 760);
}));
window.addEventListener("pageshow", () => html.classList.remove("leaving"));

// ---------------------------------------------------------------- main loop
const dots = $$("#dots a"), nav = $("#nav"), cue = $(".scroll-cue");
const strip = $("#strip"), stripProg = $("#strip-prog"), chart = $("#chart"), ariaCopy = $("#aria-copy"), parts = $$("#parts li");
const mBfs = $("#m-bfs"), mAstar = $("#m-astar"), mRoute = $("#m-route"), mSlick = $("#m-slick");
let smoothY = window.scrollY, lastRaw = window.scrollY, lastT = performance.now(), activeDot = -1, lastCi = -1;
let frameAcc = 0, frameN = 0;
const smoothing = !reduced && !coarse;

function setVar(el, k, v) { if (el) el.style.setProperty(k, v); }

function updateDom(cf, y) {
  chapters.forEach((c, i) => {
    const p = clamp01(cf - i);
    if (!c.copy) return;
    let o = 1, dy = 0;
    if (reduced) o = Math.floor(Math.min(chapters.length - 1, cf)) === i ? 1 : 0;
    else {
      const fin = c.keep === "start" ? 1 : sstep(0, 0.1, p), fout = c.keep === "end" ? 1 : 1 - sstep(0.9, 1, p);
      const inActive = cf >= i - 0.0001 && cf <= i + 1.0001;
      o = inActive ? fin * fout : 0; dy = (1 - fin) * 36 - (1 - fout) * 36;
    }
    const key = o.toFixed(3) + "|" + dy.toFixed(1);
    if (key !== c.last) {                                  // only touch the DOM when something changed
      c.last = key;
      setVar(c.copy, "--o", o.toFixed(3)); setVar(c.copy, "--y", dy.toFixed(1) + "px");
      c.copy.style.pointerEvents = o > 0.6 ? "auto" : "none";
    }
    if (!reduced && cf > i - 0.12) c.splits.forEach((s) => s.classList.add("in"));
  });
  const p0 = clamp01(cf);
  if (cue) cue.style.setProperty("--cue", (1 - sstep(0, 0.12, p0)).toFixed(2));
  // dots
  const di = Math.min(chapters.length - 1, Math.floor(cf + 0.5));
  if (di !== activeDot) { activeDot = di; dots.forEach((d, k) => d.classList.toggle("on", k === di)); }
  // searches: live counters from the 3D scene
  if (world) {
    const inf = world.info, rp = sstep(0.82, 1, clamp01(cf - 2));
    mBfs.textContent = inf.bfsCount.toLocaleString("en-US"); mAstar.textContent = inf.astarCount.toLocaleString("en-US");
    mRoute.textContent = Math.round(inf.pathLen * rp);
  }
  // learns: 20.0 s -> 0.7 s
  const p3 = clamp01(cf - 3), sv = reduced ? 0.7 : lerp(20.0, 0.7, sstep(0.6, 0.95, p3));
  mSlick.textContent = reduced ? "20.0 s to 0.7 s" : sv.toFixed(1) + " s";
  mSlick.classList.toggle("low", sv < 3);
  // ARIA*: parts light up one after another, then the bar chart replaces them
  const p4 = clamp01(cf - 4);
  parts.forEach((li, k) => li.classList.toggle("on", reduced ? true : p4 > 0.06 + k * 0.1));
  const swap = reduced ? (p4 > 0.5 ? 1 : 0) : sstep(0.6, 0.7, p4);
  setVar(ariaCopy, "--oa", (1 - swap).toFixed(3)); setVar(ariaCopy, "--ob", swap.toFixed(3));
  chart.style.pointerEvents = swap > 0.5 ? "auto" : "none";
  $(".pane-a").style.pointerEvents = swap > 0.5 ? "none" : "auto";
  setVar(chart, "--bp", (reduced ? 1 : sstep(0.68, 0.95, p4)).toFixed(3));
  // results: pinned horizontal strip (fades in once the ARIA* chapter has faded out)
  const rp = clamp01(cf - 5), pinStrip = $(".pin-strip");
  const so = reduced ? (cf >= 5 && cf < 6 ? 1 : 0) : sstep(0.02, 0.1, rp) * (cf < 6 ? 1 : 1 - sstep(0, 0.1, cf - 6));
  pinStrip.style.opacity = so.toFixed(3); pinStrip.style.visibility = so < 0.01 ? "hidden" : "visible";
  const p5 = clamp01((clamp01(cf - 5) - 0.06) / 0.88), dist = Math.max(0, strip.scrollWidth - window.innerWidth + window.innerWidth * 0.06);
  strip.style.transform = `translate3d(${(-p5 * dist).toFixed(1)}px,0,0)`; stripProg.style.transform = `scaleX(${p5.toFixed(3)})`;
  // finale
  if (cf > 6.15) runCounters();
}

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
  const y = window.scrollY;
  // nav: hide while scrolling down, show while scrolling up
  const d = y - lastRaw; lastRaw = y;
  if (y < 120 || d < -4) nav.classList.remove("hide"); else if (d > 6) nav.classList.add("hide");
  // eased scroll value (native scroll is untouched)
  smoothY = smoothing ? lerp(smoothY, y, 1 - Math.exp(-dt * 6.5)) : y;
  if (Math.abs(smoothY - y) < 0.2) smoothY = y;
  const cf = cfFromY(smoothY);
  updateDom(cf, smoothY);
  if (finePointer && !reduced) {
    cur.rx += (cur.x - cur.rx) * (1 - Math.exp(-dt * 14)); cur.ry += (cur.y - cur.ry) * (1 - Math.exp(-dt * 14));
    ring.style.transform = `translate(${cur.rx.toFixed(1)}px,${cur.ry.toFixed(1)}px)`;
  }
  if (world) {
    try {
      if (reduced) {
        const ci = Math.min(chapters.length - 1, Math.floor(cf));
        if (ci !== lastCi) { lastCi = ci; world.update(0.016, ci + 0.5, ci + 1); world.render(); }
      } else {
        world.update(dt, cf, cf); world.render();
        // adaptive quality: step down if the frame time stays high
        frameAcc += dt; frameN++;
        if (frameN === 90) {
          if (frameAcc / frameN > 0.026 && world.quality < 2) world.setQuality(world.quality + 1);
          frameAcc = 0; frameN = 0;
        }
      }
    } catch (e) { console.error("3D world error", e); world = null; html.classList.add("no3d"); $("#world").classList.remove("ready"); }
  }
}
window.addEventListener("resize", () => { measure(); if (world && reduced) { world.resize(); lastCi = -1; } });
document.addEventListener("visibilitychange", () => { lastT = performance.now(); });

// ---------------------------------------------------------------- boot
(async function boot() {
  measure();
  const failsafe = new Promise((r) => setTimeout(r, 20000));
  await Promise.race([Promise.all([loadWorld(), new Promise((r) => { const t = setInterval(() => { if (prog.imgs >= 1) { clearInterval(t); r(); } }, 60); })]), failsafe]);
  prog.three = prog.js = prog.imgs = 1;
  measure();
  requestAnimationFrame(frame);
  await new Promise((r) => setTimeout(r, 350));
  loadDone = true; pre.num.textContent = "100"; pre.bar.style.width = "100%";
  pre.el.classList.add("done"); html.classList.remove("loading");
  measure();
  if (world) { world.intro(); $("#world").classList.add("ready"); world.update(0.016, cfFromY(window.scrollY)); }
  setTimeout(() => { $$(".split").forEach((s) => { if (s.closest("#hero")) s.classList.add("in"); }); }, 500);
  setTimeout(() => { pre.el.classList.add("gone"); measure(); }, 1100);
  // images change nothing in chapter heights, but fonts / late layout might
  window.addEventListener("load", measure);
})();
