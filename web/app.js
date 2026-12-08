// UI logic: talks to the Python server (REST + Server-Sent Events) and drives the 3D scene.

const $ = (id) => document.getElementById(id);
const api = {
  get: (p) => fetch(p, { cache: "no-store" }).then(r => r.json()),
  act: (body) => fetch("/api/action", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then(r => r.json()).then(res => { if (!res.ok && res.error) toast(res.error); return res; }),
};

const MODE_INFO = {
  plan: "<b>Plan:</b> the overhead camera sees the whole arena. The chosen algorithm plans a route, the rover drives it, and the plan is repaired when the camera sees a new obstacle on the route.",
  explore: "<b>Explore:</b> the maze is <b>unknown</b>. The camera only tells the rover where it is (like GPS). The rover maps walls with its ultrasonic sensors (amber walls) and replans every time it discovers one. Dark tiles = never seen. Try A* vs D* Lite on a <i>perfect maze</i> with the same seed and compare <i>nodes expanded</i> in Run history.",
  qlearn: "<b>Q-learning:</b> a reinforcement-learning agent learns the arena by trial and error (rewards: −cost per move, −5 for hitting a wall, +100 at the goal). Arrows show the learned policy, colour = learned value. Then the rover drives the policy. If the route gets blocked it keeps learning from where it is.",
};
const TERRAIN = { 1: "floor", 2: "sand (slow)", 5: "mud (very slow)" };

let scene = null;
let catalog = null;
let live = null;
const ver = { mapKey: "", map: -1, plan: -1, belief: -1, q: -1, compare: -1, history: -1, risk: "" };
let hidden = [];
let compareData = null;
let selectedCompare = null;
let pendingFetch = {};

// ------------------------------------------------------------------ boot
async function boot() {
  catalog = await api.get("/api/catalog");
  fillSelects();
  wireControls();
  wireCollapsible();
  await load3D();
  connect();
}

async function load3D() {
  let THREE = null;
  try { THREE = await import("./vendor/three.module.js"); }
  catch (e) {
    try { THREE = await import("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"); }
    catch (e2) { $("three-error").classList.remove("hidden"); return; }
  }
  const { createScene } = await import("./scene3d.js");
  scene = createScene(THREE, $("scene"));
  scene.onCellClick((r, c) => api.act({ action: "obstacle", r, c }));
  readFlags();
}

function fillSelects() {
  const kind = $("maze-kind");
  for (const [k, v] of Object.entries(catalog.mazes)) kind.add(new Option(v.name, k));
  kind.value = "braided";
  const size = $("maze-size");
  for (const s of catalog.sizes) size.add(new Option(s[0].toUpperCase() + s.slice(1), s));
  size.value = "medium";
  const algo = $("algo");
  const groups = {};
  for (const a of catalog.algorithms) {
    if (!groups[a.group]) { groups[a.group] = document.createElement("optgroup"); groups[a.group].label = a.group; algo.appendChild(groups[a.group]); }
    groups[a.group].appendChild(new Option(a.name, a.key));
  }
  algo.value = "astar";
  $("btn-compare").textContent = compareLabel();
  showMazeInfo(); showAlgoInfo();
  buildLegend();
}

function showMazeInfo() {
  const m = catalog.mazes[$("maze-kind").value];
  $("maze-info").innerHTML = `${m.desc}<br><span class="best">Best: ${m.best}</span><br><span class="watch">Watch: ${m.watch}</span>`;
}
function showAlgoInfo() {
  const a = catalog.algorithms.find(x => x.key === $("algo").value);
  $("algo-info").innerHTML = a ? `<b>${a.group}.</b> ${a.desc}` : "";
}
function buildLegend() {
  const items = [["#1b2757", "wall"], ["#e0408f", "learned hazard"], ["#8b5cf6", "obstacle"], ["#6b4526", "mud ×5"], ["#d8b45a", "sand ×2"],
    ["#3b82f6", "start"], ["#34d399", "goal"], ["#19e3f0", "route"], ["linear-gradient(90deg,#22d3ee,#8b5cf6)", "searched (forward)"],
    ["#f08a24", "searched (backward)"], ["#64748b", "pruned by AC-3"], ["#f5a524", "wall found by sonar"]];
  $("legend").innerHTML = items.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
}

// panel sections fold away when their heading is clicked (UI only)
function wireCollapsible() {
  document.querySelectorAll(".panel section").forEach(sec => {
    const h = sec.querySelector(":scope > h3");
    if (!h) return;
    h.tabIndex = 0;
    h.setAttribute("role", "button");
    h.title = "Click to fold or unfold";
    const toggle = () => { const c = sec.classList.toggle("collapsed"); h.setAttribute("aria-expanded", String(!c)); };
    h.setAttribute("aria-expanded", "true");
    h.onclick = toggle;
    h.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
  });
}
// set text and briefly glow the value when it changed
function setFlash(id, text) {
  const el = $(id), t = String(text);
  if (el.textContent === t) return;
  el.textContent = t;
  el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
}

function wireControls() {
  $("maze-kind").onchange = showMazeInfo;
  $("algo").onchange = () => { showAlgoInfo(); api.act({ action: "set_algo", algo: $("algo").value }); };
  $("btn-new").onclick = () => {
    const seed = $("maze-seed").value ? parseInt($("maze-seed").value) : null;
    api.act({ action: "new_maze", kind: $("maze-kind").value, size: $("maze-size").value, seed, hazards: $("risk-hazards").checked });
  };
  $("risk-w").oninput = () => {
    const w = parseFloat($("risk-w").value);
    $("risk-val").textContent = w === 0 ? "0 (shortest)" : w.toFixed(2).replace(/0$/, "");
    api.act({ action: "set_risk", weight: w });
  };
  $("risk-learn").onchange = () => api.act({ action: "set_risk", learn: $("risk-learn").checked });
  $("btn-forget").onclick = () => api.act({ action: "forget_risk" });
  document.querySelectorAll("#mode-seg button").forEach(b => b.onclick = () => {
    api.act({ action: "set_mode", mode: b.dataset.mode }).then(() => scene && scene.snapRover());
  });
  $("btn-start").onclick = () => api.act({ action: "start" });
  $("btn-pause").onclick = () => api.act({ action: "pause" });
  $("btn-reset").onclick = () => api.act({ action: "reset" }).then(() => scene && scene.snapRover());
  $("speed").oninput = () => { $("speed-val").textContent = $("speed").value + "×"; api.act({ action: "speed", value: parseFloat($("speed").value) }); };
  $("btn-obstacle").onclick = () => api.act({ action: "random_obstacle" });
  $("btn-clear").onclick = () => api.act({ action: "clear_obstacles" });
  $("btn-train").onclick = () => api.act({ action: "train_q", episodes: parseInt($("q-episodes").value) || 1500 });
  $("btn-compare").onclick = () => { $("btn-compare").textContent = "Running…"; api.act({ action: "compare" }); };
  document.querySelectorAll("#view-seg button").forEach(b => b.onclick = () => {
    document.querySelectorAll("#view-seg button").forEach(x => x.classList.toggle("on", x === b));
    scene && scene.setView(b.dataset.view);
  });
  ["show-wave", "show-path", "show-sonar", "show-q", "show-risk", "show-hidden"].forEach(id => $(id).onchange = readFlags);
  // drawer
  $("drawer-toggle").onclick = () => toggleDrawer();
  document.querySelectorAll(".drawer-tabs button[data-tab]").forEach(b => b.onclick = () => {
    document.querySelectorAll(".drawer-tabs button[data-tab]").forEach(x => x.classList.toggle("on", x === b));
    document.querySelectorAll("[data-pane]").forEach(p => p.classList.toggle("hidden", p.dataset.pane !== b.dataset.tab));
    toggleDrawer(true);
  });
}
function toggleDrawer(open) {
  const d = $("drawer");
  const willOpen = open === undefined ? d.classList.contains("collapsed") : open;
  d.classList.toggle("collapsed", !willOpen);
  $("legend").classList.toggle("hidden", willOpen);
  $("drawer-toggle").textContent = willOpen ? "▼" : "▲";
}
function readFlags() {
  scene && scene.setFlags({ wave: $("show-wave").checked, path: $("show-path").checked, sonar: $("show-sonar").checked, q: $("show-q").checked,
    risk: $("show-risk").checked, hidden: $("show-hidden").checked });
}

// ------------------------------------------------------------------ live stream
function connect() {
  const es = new EventSource("/events");
  es.onmessage = (ev) => { live = JSON.parse(ev.data); onLive(live); };
  es.onerror = () => { $("status").textContent = "connection lost - is server.py running?"; $("status").className = "status bad"; $("pill-status").textContent = "connection lost"; $("pill").className = "glass-pill bad"; };
}

function once(key, fn, gap = 0) {
  // run fn now, or later if a fetch for the same key is running / happened too recently
  const s = pendingFetch[key] || (pendingFetch[key] = { busy: false, t: 0, again: false, timer: null });
  if (s.busy) { s.again = true; return; }
  const wait = s.t + gap - performance.now();
  if (wait > 0) { if (!s.timer) s.timer = setTimeout(() => { s.timer = null; once(key, fn, gap); }, wait); return; }
  s.busy = true; s.t = performance.now();
  fn().catch(e => console.error(e)).finally(() => { s.busy = false; if (s.again) { s.again = false; once(key, fn, gap); } });
}

function onLive(L) {
  const b = L.brain;
  // map (new arena / obstacles)
  if (L.map_version !== ver.map) {
    ver.map = L.map_version;
    once("maze", async () => {
      const m = await api.get("/api/maze");
      const key = `${m.kind}|${m.seed}|${m.rows}`;
      if (key !== ver.mapKey) {
        ver.mapKey = key;
        ver.plan = ver.belief = ver.q = -1;
        compareData = null; renderCompare();
        $("maze-kind").value = m.kind; showMazeInfo();
        hidden = m.hidden_hazards || [];
        $("risk-hazards").checked = hidden.length > 0 || $("risk-hazards").checked;
        if (scene) { scene.setArena(m); scene.setHidden(hidden); scene.snapRover(); }
      }
      scene && scene.setObstacles(m.obstacles);
    });
  }
  if (scene) {
    scene.setRover(L.rover);
    scene.setSonar(b.metrics.sonar_cm);
    scene.setObstacles(L.obstacles);
    scene.setMode(b.mode);
  }
  // versions -> fetch payloads
  const v = b.versions;
  if (v.plan !== ver.plan) {
    const isNew = ver.plan === -1;
    ver.plan = v.plan;
    once("plan", async () => {
      const p = await api.get("/api/plan");
      if (!scene) return;
      scene.setPath(p.path);
      if (p.viz) {
        selectedCompare = null;
        markCompareRow();
        scene.playSearch(p.viz, p.viz.reason === "initial" ? 1.5 : 0.7);
        showLastSearch(p.viz);
      } else if (!isNew) { scene.clearSearch(); }
    });
  }
  if (v.risk !== ver.risk) {
    ver.risk = v.risk;
    once("risk", async () => { const d = await api.get("/api/risk"); scene && scene.setRisk(d); }, 300);
  }
  if (v.belief !== ver.belief) {
    ver.belief = v.belief;
    once("belief", async () => { const d = await api.get("/api/belief"); scene && scene.setBelief(d); }, 250);
  }
  if (v.q !== ver.q) {
    ver.q = v.q;
    once("q", async () => { const d = await api.get("/api/q"); renderQ(d); scene && scene.setPolicy(b.mode === "qlearn" ? d.policy : null); }, 300);
  }
  if (v.compare !== ver.compare) {
    ver.compare = v.compare;
    once("compare", async () => { const d = await api.get("/api/compare"); compareData = d.compare; renderCompare(); $("btn-compare").textContent = compareLabel(); });
  }
  if (v.history !== ver.history) {
    ver.history = v.history;
    once("history", async () => renderHistory(await api.get("/api/history")));
  }
  renderStatus(L);
}

// ------------------------------------------------------------------ panels
function compareLabel() { return `Run all ${catalog.algorithms.length} algorithms on this arena`; }
function algoName(key) { const a = catalog.algorithms.find(x => x.key === key); return a ? a.name : key; }

function renderStatus(L) {
  const b = L.brain, m = b.metrics;
  const st = $("status");
  st.textContent = b.status;
  st.className = "status" + (b.status.startsWith("goal") ? " goal" : /stuck|no path|error|lost|not visible/.test(b.status) ? " bad" : "");
  $("st-mode").textContent = { plan: "Plan (known map)", explore: "Explore (unknown map)", qlearn: "Q-learning" }[b.mode];
  $("st-algo").textContent = b.mode === "qlearn" ? "Q-learning policy" : algoName(b.algo);
  // compact status pill at the top of the view
  $("pill-mode").textContent = { plan: "Plan", explore: "Explore", qlearn: "Q-learning" }[b.mode];
  $("pill-algo").textContent = b.mode === "qlearn" ? "Q-learning policy" : algoName(b.algo);
  $("pill-status").textContent = b.status;
  $("pill").className = "glass-pill" + (b.running ? " run" : "") + (st.classList.contains("goal") ? " goal" : st.classList.contains("bad") ? " bad" : "");
  $("st-time").textContent = m.run_time_s != null ? `${m.run_time_s.toFixed(1)} s (sim)` : "–";
  document.querySelectorAll("#mode-seg button").forEach(x => x.classList.toggle("on", x.dataset.mode === b.mode));
  $("mode-info").innerHTML = MODE_INFO[b.mode];
  $("algo-section").classList.toggle("hidden", b.mode === "qlearn");
  $("q-section").classList.toggle("hidden", b.mode !== "qlearn");
  if (document.activeElement !== $("algo") && $("algo").value !== b.algo) { $("algo").value = b.algo; showAlgoInfo(); }
  setFlash("m-expanded", m.expanded_total.toLocaleString());
  setFlash("m-replans", m.replans);
  setFlash("m-planms", m.plan_ms_total.toFixed(1));
  $("m-percms").textContent = m.perception_ms.toFixed(1);
  const reasons = Object.entries(m.reasons || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
  $("reasons").textContent = reasons ? "Replan causes - " + reasons : "";
  $("m-cmdlat").textContent = m.cmd_latency_ms != null ? `${m.cmd_latency_ms.toFixed(1)} ms` : "–";
  const rl = m.replan_latency_ms || [];
  if (rl.length) {
    const avg = rl.reduce((a, x) => a + x, 0) / rl.length, mx = Math.max(...rl);
    $("m-replat").innerHTML = `<span class="${mx < 100 ? "ok" : "warn"}">last ${rl[rl.length - 1].toFixed(0)} · avg ${avg.toFixed(0)} · max ${mx.toFixed(0)} ms</span>`;
  } else $("m-replat").textContent = "drop an obstacle on the route";
  drawLatency(rl);
  const s = m.sonar_cm || [50, 50, 50];
  [["f", 0], ["l", 1], ["r", 2]].forEach(([k, i]) => {
    $("s-" + k).style.width = Math.min(100, s[i] / 50 * 100) + "%";
    $("s-" + k + "v").textContent = s[i].toFixed(1) + " cm";
  });
  $("r-speed").textContent = m.speed_cms != null ? `${m.speed_cms.toFixed(1)} cm/s` : "–";
  $("r-terrain").textContent = TERRAIN[L.rover.terrain] || L.rover.terrain;
  $("r-odo").textContent = `${L.rover.odom_m.toFixed(2)} m · ${L.rover.bumps}`;
  const rk = b.risk;
  const sf = rk.path_safety;
  $("m-safety").innerHTML = sf != null ? `<span class="${sf >= 80 ? "safe-hi" : sf >= 60 ? "safe-mid" : "safe-lo"}">${sf.toFixed(0)}%</span>` : "–";
  setFlash("m-learned", rk.learned_cells);
  $("m-slip").textContent = L.brain.running ? `${(rk.slip_est * 100).toFixed(0)} %` : "–";
  $("m-slick").textContent = hidden.length ? `${L.rover.slick_s.toFixed(1)} s (${L.rover.slick_entries}×)` : "no hidden patches";
  $("m-scrape").textContent = L.rover.scrapes;
  if (document.activeElement !== $("risk-w") && parseFloat($("risk-w").value) !== rk.weight) { $("risk-w").value = rk.weight; $("risk-val").textContent = rk.weight === 0 ? "0 (shortest)" : String(rk.weight); }
  if (document.activeElement !== $("risk-learn")) $("risk-learn").checked = rk.learn;
}

function showLastSearch(viz) {
  const s = viz.summary;
  $("last-search").innerHTML = `Last search: <b>${viz.name}</b> (${viz.reason}) - ${s.expanded} expanded, ` +
    `frontier ${s.max_frontier}, path ${s.path_len} cells, cost ${s.path_cost}, ${s.time_ms} ms` + (s.note ? `<br>${s.note}` : "");
}

function drawLatency(vals) {
  const cv = $("lat-chart"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const top = Math.max(120, ...vals);
  const y100 = H - (100 / top) * (H - 6) - 3;
  ctx.strokeStyle = "#ff5c5c88"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(0, y100); ctx.lineTo(W, y100); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#7d8b99"; ctx.font = "10px sans-serif"; ctx.fillText("100 ms", 4, y100 - 3);
  if (vals.length < 2) return;
  ctx.strokeStyle = "#42d07c"; ctx.lineWidth = 2; ctx.beginPath();
  vals.forEach((v, i) => { const x = (i / (vals.length - 1)) * (W - 8) + 4, y = H - (v / top) * (H - 6) - 3; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
}

function renderQ(d) {
  const p = d.progress || {};
  const pct = p.planned ? Math.min(100, (p.episode / p.planned) * 100) : 0;
  $("q-bar").style.width = pct + "%";
  $("q-info").innerHTML = p.episode
    ? `Episode <b>${p.episode}</b> / ${p.planned} · ε = ${p.epsilon} · ${d.training ? "training…" : "idle"}<br>` +
      (p.converged ? `<span class="ok">Policy reaches the goal in ${p.policy_len} moves</span>` : `<span class="warn">Policy does not reach the goal yet</span>`) +
      ` · ${p.train_s}s training`
    : "Not trained yet - press Train or Start.";
  const cv = $("q-curve"), ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const curve = p.curve || [];
  if (curve.length < 2) return;
  const W = cv.width, H = cv.height;
  const maxS = Math.max(...curve.map(c => c[1]));
  ctx.fillStyle = "#7d8b99"; ctx.font = "10px sans-serif";
  ctx.fillText("steps per episode (lower = learned)", 6, 12);
  ctx.strokeStyle = "#f5a524"; ctx.lineWidth = 1.5; ctx.beginPath();
  curve.forEach((c, i) => { const x = (i / (curve.length - 1)) * (W - 10) + 5, y = H - 5 - (c[1] / maxS) * (H - 22); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.stroke();
}

// ------------------------------------------------------------------ comparison
function renderCompare() {
  const t = $("cmp-table");
  if (!compareData) { t.innerHTML = `<tr><td class="l">Press the button to run every algorithm on this arena from the start cell.</td></tr>`; drawCompareChart(); return; }
  const opt = compareData.optimal_cost;
  let html = `<thead><tr><th>Algorithm</th><th>Group</th><th>Result</th><th>Expanded</th><th>Frontier</th><th>Path</th><th>Cost</th><th>vs optimal</th><th>Safety</th><th>ms</th></tr></thead><tbody>`;
  for (const r of compareData.table) {
    const res = r.status === "found" ? `<span class="ok">found</span>` : `<span class="no">${r.status}</span>`;
    const ratio = r.cost_ratio != null ? (r.optimal ? `<span class="ok">optimal</span>` : `<span class="warn">${r.cost_ratio}×</span>`) : "–";
    html += `<tr data-key="${r.key}" class="${selectedCompare === r.key ? "sel" : ""}"><td>${r.name}</td><td class="grp">${r.group}</td><td>${res}</td><td>${r.expanded.toLocaleString()}</td>` +
      `<td>${r.max_frontier}</td><td>${r.path_len}</td><td>${r.status === "found" ? r.path_cost : "–"}</td><td>${ratio}</td><td>${r.safety != null ? r.safety + "%" : "–"}</td><td>${r.time_ms}</td></tr>`;
  }
  html += `</tbody><caption style="caption-side:bottom;text-align:left;color:#7d8b99;padding-top:6px">Optimal cost on this arena: ${opt} · arena: ${catalog.mazes[compareData.kind].name}</caption>`;
  t.innerHTML = html;
  t.querySelectorAll("tbody tr").forEach(tr => tr.onclick = async () => {
    selectedCompare = tr.dataset.key;
    markCompareRow();
    const viz = await api.get("/api/compare_viz?algo=" + selectedCompare);
    if (scene && viz.order) { scene.playSearch(viz, 1.6); showLastSearch(viz); }
  });
  drawCompareChart();
}
function markCompareRow() { document.querySelectorAll("#cmp-table tbody tr").forEach(tr => tr.classList.toggle("sel", tr.dataset.key === selectedCompare)); }

function drawCompareChart() {
  const cv = $("cmp-chart"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!compareData) return;
  const rows = compareData.table;
  const mx = Math.max(...rows.map(r => r.expanded), 1);
  const log = mx / Math.max(1, Math.min(...rows.map(r => r.expanded))) > 30;
  const f = v => log ? Math.log10(1 + v) / Math.log10(1 + mx) : v / mx;
  const colors = { Uninformed: "#3b82f6", Informed: "#19c3d1", Dynamic: "#f08a24", Hybrid: "#34d399", Local: "#a78bfa" };
  ctx.font = "11px sans-serif";
  ctx.fillStyle = "#7d8b99";
  ctx.fillText(`Nodes expanded${log ? " (log scale)" : ""}`, 8, 14);
  const bh = (H - 30) / rows.length;
  rows.forEach((r, i) => {
    const y = 22 + i * bh;
    ctx.fillStyle = "#c9d5e0"; ctx.textAlign = "right"; ctx.fillText(r.name.replace(" (Dijkstra)", ""), 140, y + bh * 0.7);
    ctx.fillStyle = r.status === "found" ? colors[r.group] : "#ff5c5c";
    const w = Math.max(2, f(r.expanded) * (W - 215));
    ctx.fillRect(146, y + 2, w, bh - 5);
    ctx.fillStyle = "#c9d5e0"; ctx.textAlign = "left"; ctx.fillText(r.expanded.toLocaleString() + (r.optimal === false ? " *" : ""), 150 + w, y + bh * 0.7);
  });
  ctx.textAlign = "left"; ctx.fillStyle = "#7d8b99";
  ctx.fillText("* path not optimal · red = failed / stuck", 8, H - 4);
}

function renderHistory(rows) {
  const t = $("hist-table");
  if (!rows.length) { t.innerHTML = `<tr><td class="l">Finished runs appear here, so you can compare algorithms and modes on the same arena (use the same seed).</td></tr>`; return; }
  let html = `<thead><tr><th>#</th><th class="l">Mode</th><th class="l">Arena</th><th class="l">Algorithm</th><th class="l">Result</th><th>Time s</th><th>Distance m</th><th>Replans</th><th>Expanded</th><th>Plan ms</th><th>Obstacles</th><th>Wall hits</th><th>Slick s</th><th>Safety w</th><th>Learn</th></tr></thead><tbody>`;
  rows.slice().reverse().forEach((h, i) => {
    html += `<tr><td>${rows.length - i}</td><td class="l">${h.mode}</td><td class="l">${h.maze} ${h.size}×${h.size} #${h.seed}</td><td class="l">${h.algo}</td>` +
      `<td class="l ${h.result.startsWith("goal") ? "ok" : "no"}">${h.result}</td><td>${h.time_s}</td><td>${h.distance_m}</td><td>${h.replans}</td>` +
      `<td>${(h.expanded_total || 0).toLocaleString()}</td><td>${h.plan_ms_total}</td><td>${h.obstacles}</td><td>${h.bumps}</td><td>${h.slick_s ?? "–"}</td><td>${h.risk_w ?? 0}</td><td>${h.learn ? "on" : "off"}</td></tr>`;
  });
  t.innerHTML = html + "</tbody>";
}

let toastTimer = null;
function toast(msg) {
  const st = $("status");
  st.textContent = msg; st.className = "status bad";
  clearTimeout(toastTimer);
}

renderCompare();
renderHistory([]);
boot();
