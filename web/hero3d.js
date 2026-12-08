// Landing page "world": ONE WebGL scene that stays behind the whole page. Scrolling moves a camera along a spline
// through deep space around a floating maze island; each page chapter scrubs its own animation (search waves,
// scanning overlay, slick patches, ARIA* nodes ...). Everything is deterministic in the scroll value, so scrubbing
// back works. Procedural only: no network, no textures from files. Vendored three.js, nothing else.
//
// Chapter float  cf = chapterIndex + progressInsideChapter   (0 .. 7)
//   0 hero  1 sees  2 searches  3 learns  4 ARIA*  5 results  6 finale

const N = 13;                 // maze grid size incl. border walls (odd)
const WALL_H = 0.75;
export const CHAPTERS = 7;
const clamp01 = (t) => Math.min(1, Math.max(0, t));
const sstep = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const easeOut = (t) => 1 - Math.pow(1 - clamp01(t), 3);
const lerp = (a, b, t) => a + (b - a) * t;

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ maze data (pure JS, no three.js)
export function makeMaze(rand) {
  const g = Array.from({ length: N }, () => new Array(N).fill(1));
  const stack = [[1, 1]];
  g[1][1] = 0;
  while (stack.length) {
    const [r, c] = stack[stack.length - 1];
    const dirs = [[0, 2], [2, 0], [0, -2], [-2, 0]];
    for (let i = dirs.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [dirs[i], dirs[j]] = [dirs[j], dirs[i]]; }
    let moved = false;
    for (const [dr, dc] of dirs) {
      const nr = r + dr, nc = c + dc;
      if (nr > 0 && nc > 0 && nr < N - 1 && nc < N - 1 && g[nr][nc] === 1) {
        g[r + dr / 2][c + dc / 2] = 0; g[nr][nc] = 0; stack.push([nr, nc]); moved = true; break;
      }
    }
    if (!moved) stack.pop();
  }
  // braid a few loops so the searches have something to choose between
  const cand = [];
  for (let r = 1; r < N - 1; r++) for (let c = 1; c < N - 1; c++) {
    if (g[r][c] !== 1) continue;
    if (r % 2 === 1 && c % 2 === 0 && !g[r][c - 1] && !g[r][c + 1]) cand.push([r, c]);
    if (r % 2 === 0 && c % 2 === 1 && !g[r - 1][c] && !g[r + 1][c]) cand.push([r, c]);
  }
  for (let k = 0; k < 5 && cand.length; k++) { const [r, c] = cand.splice(Math.floor(rand() * cand.length), 1)[0]; g[r][c] = 0; }

  const start = [1, 1], goal = [N - 2, N - 2];
  const key = (r, c) => r * N + c;
  const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]];

  // BFS: expansion order + shortest path
  const par = new Map(), order = [];
  const q = [start]; par.set(key(...start), -1);
  for (let h = 0; h < q.length; h++) {
    const [r, c] = q[h];
    order.push([r, c]);
    if (r === goal[0] && c === goal[1]) break;
    for (const [dr, dc] of DIRS) {
      const nr = r + dr, nc = c + dc;
      if (g[nr][nc] === 0 && !par.has(key(nr, nc))) { par.set(key(nr, nc), key(r, c)); q.push([nr, nc]); }
    }
  }
  const path = [];
  for (let k = key(...goal); k !== -1; k = par.get(k)) path.push([Math.floor(k / N), k % N]);
  path.reverse();

  // A* (Manhattan heuristic, larger g first among equal f): expansion order
  const gs = new Map([[key(...start), 0]]), closed = new Set(), open = [[Math.abs(goal[0] - 1) + Math.abs(goal[1] - 1), 0, start]], astarOrder = [];
  while (open.length) {
    let bi = 0;
    for (let i = 1; i < open.length; i++) if (open[i][0] < open[bi][0] || (open[i][0] === open[bi][0] && open[i][1] > open[bi][1])) bi = i;
    const [, gv, [r, c]] = open.splice(bi, 1)[0];
    if (closed.has(key(r, c))) continue;
    closed.add(key(r, c)); astarOrder.push([r, c]);
    if (r === goal[0] && c === goal[1]) break;
    for (const [dr, dc] of DIRS) {
      const nr = r + dr, nc = c + dc;
      if (g[nr][nc] !== 0 || closed.has(key(nr, nc))) continue;
      const ng = gv + 1;
      if (!gs.has(key(nr, nc)) || ng < gs.get(key(nr, nc))) { gs.set(key(nr, nc), ng); open.push([ng + Math.abs(goal[0] - nr) + Math.abs(goal[1] - nc), ng, [nr, nc]]); }
    }
  }
  return { grid: g, start, goal, order, astarOrder, path };
}

// ------------------------------------------------------------------ camera path (position, look-at, island shift)
const CAM_KEYS = [
  //  position            look-at           (index = chapter whose START this is)
  [[20, 14, 20], [0, -1, 0]],      // 0 hero
  [[16, 16, 16], [0, 0, 0]],       // 1 sees   (dives to the top-down view during the chapter)
  [[0.4, 31, 4], [0, 0, 0]],       // 2 searches (starts top-down, tilts back)
  [[-15, 14, 15], [0, 0, 0]],      // 3 learns
  [[14, 10, 17], [0, 1, 0]],       // 4 ARIA* (same side as the previous key, so the path never crosses the island)
  [[0, 9, 18], [0, 2, 0]],         // 5 results
  [[10, 12, 30], [0, 0, 0]],       // 6 finale (pulls far back during the chapter)
  [[110, 70, 170], [0, -70, 0]],    // end (looks below the island so it floats above the finale text)
];
// horizontal framing per chapter: + puts the island on the right of the screen (text on the left), - on the left
const SHIFT = [4.6, -3.6, 4.6, -3.6, 4.6, 0, 0];
const DIST = 1.5;

// ------------------------------------------------------------------ scene
export function createWorld(THREE, container, opts = {}) {
  const reduced = !!opts.reducedMotion;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
  } catch (e) { return null; }
  if (!renderer.getContext()) return null;
  let pixelRatio = Math.min(window.devicePixelRatio || 1, 1.5);
  renderer.setPixelRatio(pixelRatio);
  renderer.setClearColor(0x050816, 1);
  const canvas = renderer.domElement;
  container.appendChild(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1.6, 0.5, 1200);
  const root = new THREE.Group(); scene.add(root);          // idle rotation + parallax
  const island = new THREE.Group(); root.add(island);

  scene.add(new THREE.HemisphereLight(0xa9c2ff, 0x1a1050, 1.25));
  const key = new THREE.DirectionalLight(0xffffff, 1.5); key.position.set(6, 11, 5); scene.add(key);
  const rim = new THREE.DirectionalLight(0x22d3ee, 1.1); rim.position.set(-8, 4, -6); scene.add(rim);
  const rim2 = new THREE.DirectionalLight(0x8b5cf6, 1.0); rim2.position.set(8, 2, -8); scene.add(rim2);

  const C = (h) => new THREE.Color(h);
  const CYAN = C(0x22d3ee), VIOLET = C(0x8b5cf6), ROUTE = C(0x9ff4ff), AMBER = C(0xfbbf24), PINK = C(0xf472b6), MAG = C(0xff2fb4);
  const BASE = C(0x0e1738), STARTC = C(0x3b82f6), GOALC = C(0x34d399);
  const tmp = new THREE.Color(), tmp2 = new THREE.Color();

  const mkTex = (w, h, draw, srgb = true) => {
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    draw(cv.getContext("2d"), w, h);
    const t = new THREE.CanvasTexture(cv); if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t;
  };
  const glowTex = mkTex(64, 64, (ctx) => {
    const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.25, "rgba(255,255,255,.55)"); g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g; ctx.fillRect(0, 0, 64, 64);
  });
  const ADD = THREE.AdditiveBlending;
  const addMat = (extra) => new THREE.MeshBasicMaterial(Object.assign({ transparent: true, blending: ADD, depthWrite: false }, extra));
  const lineMat = (color, opacity) => new THREE.LineBasicMaterial({ color, transparent: true, opacity, blending: ADD, depthWrite: false });

  // ---------------------------------------------------------------- space: nebula dome, stars, debris
  const nebTex = mkTex(1024, 512, (ctx, w, h) => {
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#050816"); bg.addColorStop(0.5, "#0a1030"); bg.addColorStop(1, "#050816");
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
    const rnd = mulberry32(11);
    const blob = (x, y, r, col, a) => {
      const g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, col.replace("A", a)); g.addColorStop(1, col.replace("A", 0));
      ctx.fillStyle = g; ctx.fillRect(x - r, y - r, r * 2, r * 2);
    };
    for (let i = 0; i < 9; i++) blob(rnd() * w, h * (0.25 + rnd() * 0.5), 120 + rnd() * 180, i % 2 ? "rgba(139,92,246,A)" : "rgba(34,211,238,A)", 0.09 + rnd() * 0.08);
    blob(w * 0.7, h * 0.45, 260, "rgba(236,72,153,A)", 0.07);
  });
  const dome = new THREE.Mesh(new THREE.SphereGeometry(500, 32, 16), new THREE.MeshBasicMaterial({ map: nebTex, side: THREE.BackSide, depthWrite: false, fog: false }));
  dome.renderOrder = -2; scene.add(dome);

  const STARS = 2200;
  const sPos = new Float32Array(STARS * 3), sCol = new Float32Array(STARS * 3);
  const srand = mulberry32(3);
  for (let i = 0; i < STARS; i++) {
    const u = srand() * 2 - 1, a = srand() * Math.PI * 2, r = 300 + srand() * 100, s = Math.sqrt(1 - u * u);
    sPos[i * 3] = r * s * Math.cos(a); sPos[i * 3 + 1] = r * u; sPos[i * 3 + 2] = r * s * Math.sin(a);
    tmp.setRGB(1, 1, 1).lerp(srand() < 0.5 ? CYAN : VIOLET, srand() * 0.6).multiplyScalar(0.35 + srand() * 0.65); tmp.toArray(sCol, i * 3);
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute("position", new THREE.BufferAttribute(sPos, 3)); sGeo.setAttribute("color", new THREE.BufferAttribute(sCol, 3));
  const stars = new THREE.Points(sGeo, new THREE.PointsMaterial({ size: 2.4, map: glowTex, vertexColors: true, transparent: true, blending: ADD,
    depthWrite: false, sizeAttenuation: false, fog: false }));
  stars.frustumCulled = false; stars.renderOrder = -1; scene.add(stars);

  const DEB = 260;
  const dPos = new Float32Array(DEB * 3), dCol = new Float32Array(DEB * 3), dVel = new Float32Array(DEB * 3);
  const drand = mulberry32(9);
  for (let i = 0; i < DEB; i++) {
    const a = drand() * Math.PI * 2, r = 9 + drand() * 34;
    dPos[i * 3] = Math.cos(a) * r; dPos[i * 3 + 1] = (drand() - 0.5) * 30; dPos[i * 3 + 2] = Math.sin(a) * r;
    dVel[i * 3] = (drand() - 0.5) * 0.25; dVel[i * 3 + 1] = 0.05 + drand() * 0.2; dVel[i * 3 + 2] = (drand() - 0.5) * 0.25;
    tmp.copy(CYAN).lerp(VIOLET, drand()).multiplyScalar(0.3 + drand() * 0.6); tmp.toArray(dCol, i * 3);
  }
  const dGeo = new THREE.BufferGeometry();
  dGeo.setAttribute("position", new THREE.BufferAttribute(dPos, 3)); dGeo.setAttribute("color", new THREE.BufferAttribute(dCol, 3));
  const debris = new THREE.Points(dGeo, new THREE.PointsMaterial({ size: 0.28, map: glowTex, vertexColors: true, transparent: true, blending: ADD,
    depthWrite: false, sizeAttenuation: true }));
  debris.frustumCulled = false; scene.add(debris);

  // ---------------------------------------------------------------- island: slab, rock, rings
  const S = N + 0.8;
  const slab = new THREE.Mesh(new THREE.BoxGeometry(S, 0.4, S), new THREE.MeshStandardMaterial({ color: 0x0f173b, roughness: 0.4, metalness: 0.5, emissive: 0x0a1030 }));
  slab.position.y = -0.2; island.add(slab);
  const slabEdges = new THREE.LineSegments(new THREE.EdgesGeometry(slab.geometry), lineMat(0x22d3ee, 0.7));
  slabEdges.position.copy(slab.position); island.add(slabEdges);
  const taper = new THREE.Mesh(new THREE.CylinderGeometry(S / Math.SQRT2, 1.9, 3.8, 4, 1),
    new THREE.MeshStandardMaterial({ color: 0x0b1130, roughness: 0.6, metalness: 0.3, flatShading: true, emissive: 0x120a3a }));
  taper.rotation.y = Math.PI / 4; taper.position.y = -0.4 - 1.9; island.add(taper);
  const taperEdges = new THREE.LineSegments(new THREE.EdgesGeometry(taper.geometry), lineMat(0x8b5cf6, 0.55));
  taperEdges.rotation.copy(taper.rotation); taperEdges.position.copy(taper.position); island.add(taperEdges);
  const under = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0x8b5cf6, transparent: true, opacity: 0.5, blending: ADD, depthWrite: false }));
  under.scale.set(16, 16, 1); under.position.y = -5; island.add(under);
  const rings = [];
  for (const [r0, y, col] of [[10.5, -1.2, 0x22d3ee], [12.5, -2.2, 0x8b5cf6]]) {
    const m = new THREE.Mesh(new THREE.RingGeometry(r0, r0 + 0.05, 96), addMat({ color: col, opacity: 0.35, side: THREE.DoubleSide }));
    m.rotation.x = -Math.PI / 2; m.position.y = y; island.add(m); rings.push(m);
  }

  // tiles, walls
  const tileGeo = new THREE.BoxGeometry(0.9, 0.06, 0.9); tileGeo.translate(0, 0.03, 0);
  const tiles = new THREE.InstancedMesh(tileGeo, new THREE.MeshBasicMaterial({ color: 0xffffff }), N * N);
  island.add(tiles);
  const wallsGroup = new THREE.Group(); island.add(wallsGroup);
  const wallGeo = new THREE.BoxGeometry(0.98, WALL_H, 0.98); wallGeo.translate(0, WALL_H / 2, 0);
  const walls = new THREE.InstancedMesh(wallGeo, new THREE.MeshStandardMaterial({ color: 0x18214d, roughness: 0.5, metalness: 0.35, emissive: 0x0b1740 }), N * N);
  const capGeo = new THREE.BoxGeometry(0.86, 0.05, 0.86); capGeo.translate(0, WALL_H + 0.01, 0);
  const caps = new THREE.InstancedMesh(capGeo, addMat({ color: 0x22d3ee, opacity: 0.3 }), N * N);
  wallsGroup.add(walls); wallsGroup.add(caps);
  tiles.frustumCulled = walls.frustumCulled = caps.frustumCulled = false;
  const wallLineMat = lineMat(0x22d3ee, 0.6);

  // goal beam + ring
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.26, 2.6, 20, 1, true), addMat({ color: 0x34d399, opacity: 0.2, side: THREE.DoubleSide }));
  island.add(beam);
  const gring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.42, 32), addMat({ color: 0x34d399, opacity: 0.9, side: THREE.DoubleSide }));
  gring.rotation.x = -Math.PI / 2; island.add(gring);

  // route tube, rover, trail
  let tube = null, tubeSegs = 0;
  const tubeMat = addMat({ color: 0xb8f7ff, opacity: 0.95 });
  const rover = new THREE.Group(); island.add(rover);
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.15, 0.32), new THREE.MeshStandardMaterial({ color: 0x0b1130, emissive: 0x22d3ee, emissiveIntensity: 0.9, roughness: 0.3, metalness: 0.5 }));
  body.position.y = 0.15; rover.add(body);
  const nose = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.06, 0.2), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  nose.position.set(0.2, 0.25, 0); rover.add(nose);
  const roverGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0x22d3ee, transparent: true, opacity: 0.9, blending: ADD, depthWrite: false }));
  roverGlow.scale.set(2.0, 2.0, 1); roverGlow.position.y = 0.2; rover.add(roverGlow);
  rover.scale.setScalar(1.25);
  const TRAIL = 16;
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
  trailGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(TRAIL * 3), 3));
  const trail = new THREE.Points(trailGeo, new THREE.PointsMaterial({ size: 0.42, map: glowTex, vertexColors: true, transparent: true, blending: ADD, depthWrite: false, sizeAttenuation: true }));
  trail.frustumCulled = false; island.add(trail);

  // vision overlay ("sees"): scanning frame, grid, sweeping line, hologram marker with corner brackets
  const vision = new THREE.Group(); island.add(vision);
  const frameV = []; const hf = S / 2, fy = 1.3;
  const corner = (sx, sz) => frameV.push(sx * hf, fy, sz * hf, sx * (hf - 2), fy, sz * hf, sx * hf, fy, sz * hf, sx * hf, fy, sz * (hf - 2));
  corner(1, 1); corner(-1, 1); corner(1, -1); corner(-1, -1);
  const frameGeo = new THREE.BufferGeometry(); frameGeo.setAttribute("position", new THREE.Float32BufferAttribute(frameV, 3));
  const frameMat = lineMat(0x22d3ee, 0.9); vision.add(new THREE.LineSegments(frameGeo, frameMat));
  const vgrid = new THREE.GridHelper(N, N, 0x22d3ee, 0x22d3ee);
  vgrid.position.y = fy - 0.35; vgrid.material.transparent = true; vgrid.material.blending = ADD; vgrid.material.depthWrite = false; vision.add(vgrid);
  const sweepMat = addMat({ color: 0x22d3ee, opacity: 0.35, side: THREE.DoubleSide });
  const sweep = new THREE.Mesh(new THREE.PlaneGeometry(S, 0.9), sweepMat); sweep.rotation.x = -Math.PI / 2; sweep.position.y = fy - 0.3; vision.add(sweep);
  const markerTex = mkTex(64, 64, (ctx) => {
    const bits = [[0,0,0,0,0,0],[0,1,0,1,1,0],[0,0,1,0,1,0],[0,1,1,0,0,0],[0,1,0,1,0,0],[0,0,0,0,0,0]];
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 64, 64);
    bits.forEach((row, y) => row.forEach((b, x) => { ctx.fillStyle = b ? "#fff" : "#000"; ctx.fillRect(4 + x * 9.33, 4 + y * 9.33, 9.4, 9.4); }));
  });
  markerTex.magFilter = THREE.NearestFilter;
  const markerMat = new THREE.MeshBasicMaterial({ map: markerTex, transparent: true, opacity: 0.0, depthWrite: false });
  const marker = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), markerMat); marker.rotation.x = -Math.PI / 2; vision.add(marker);
  const bracketV = []; const bq = 1.0, bl = 0.4;
  for (const [sx, sz] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) bracketV.push(sx * bq, 0, sz * bq, sx * (bq - bl), 0, sz * bq, sx * bq, 0, sz * bq, sx * bq, 0, sz * (bq - bl));
  const bGeo = new THREE.BufferGeometry(); bGeo.setAttribute("position", new THREE.Float32BufferAttribute(bracketV, 3));
  const brackets = new THREE.LineSegments(bGeo, lineMat(0x22d3ee, 1)); vision.add(brackets);

  // ARIA* nodes (four ideas orbit and merge into one core)
  const ariaGroup = new THREE.Group(); island.add(ariaGroup);
  const NODE_COL = [0x22d3ee, 0x8b5cf6, 0xfbbf24, 0x34d399];
  const nodes = NODE_COL.map((col) => {
    const m = new THREE.Mesh(new THREE.OctahedronGeometry(0.34), new THREE.MeshStandardMaterial({ color: 0x0b1130, emissive: col, emissiveIntensity: 1.1, roughness: 0.3, metalness: 0.5 }));
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: col, transparent: true, opacity: 0.9, blending: ADD, depthWrite: false }));
    s.scale.set(2.2, 2.2, 1); m.add(s); ariaGroup.add(m); return m;
  });
  const linkGeo = new THREE.BufferGeometry(); linkGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(8 * 3), 3));
  const links = new THREE.LineSegments(linkGeo, lineMat(0x9ff4ff, 0.6)); links.frustumCulled = false; ariaGroup.add(links);
  const core = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0xc4f6ff, transparent: true, opacity: 1, blending: ADD, depthWrite: false }));
  ariaGroup.add(core);
  const coreMesh = new THREE.Mesh(new THREE.IcosahedronGeometry(0.55, 1), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  ariaGroup.add(coreMesh);
  const ARIA_Y = 3.4;

  // distant glow: the island as a small point among the stars (finale)
  const farGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0x7dd3fc, transparent: true, opacity: 0, blending: ADD, depthWrite: false }));
  farGlow.scale.set(10, 10, 1); farGlow.position.set(0, 0.5, 0); scene.add(farGlow);

  // ------------------------------------------------------------------ maze-dependent state
  const dummy = new THREE.Object3D();
  const cx = (c) => c + 0.5 - N / 2, cz = (r) => r + 0.5 - N / 2;
  const maze = makeMaze(mulberry32(opts.seed || (1 + Math.floor(Math.random() * 100000)) * 7919));
  const tileCells = []; const idx = new Map();
  let wn = 0; const wl = [];
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    if (maze.grid[r][c] === 0) { idx.set(r * N + c, tileCells.length); tileCells.push([r, c]); continue; }
    dummy.position.set(cx(c), 0, cz(r)); dummy.updateMatrix(); walls.setMatrixAt(wn, dummy.matrix); caps.setMatrixAt(wn, dummy.matrix); wn++;
    const x0 = cx(c) - 0.49, x1 = cx(c) + 0.49, z0 = cz(r) - 0.49, z1 = cz(r) + 0.49, h = WALL_H + 0.02;
    wl.push(x0, h, z0, x1, h, z0, x1, h, z0, x1, h, z1, x1, h, z1, x0, h, z1, x0, h, z1, x0, h, z0, x0, 0, z0, x0, h, z0, x1, 0, z0, x1, h, z0, x1, 0, z1, x1, h, z1, x0, 0, z1, x0, h, z1);
  }
  walls.count = caps.count = wn;
  const wlg = new THREE.BufferGeometry(); wlg.setAttribute("position", new THREE.Float32BufferAttribute(wl, 3));
  const wallLines = new THREE.LineSegments(wlg, wallLineMat); wallLines.frustumCulled = false; wallsGroup.add(wallLines);
  tiles.count = tileCells.length;
  tileCells.forEach(([r, c], i) => { dummy.position.set(cx(c), 0, cz(r)); dummy.updateMatrix(); tiles.setMatrixAt(i, dummy.matrix); tiles.setColorAt(i, BASE); });
  const nT = tileCells.length;
  const startTile = idx.get(maze.start[0] * N + maze.start[1]), goalTile = idx.get(maze.goal[0] * N + maze.goal[1]);
  const bfsK = new Int16Array(nT).fill(-1), astK = new Int16Array(nT).fill(-1), routeK = new Int16Array(nT).fill(-1), slickAt = new Int16Array(nT).fill(-1);
  maze.order.forEach(([r, c], k) => { bfsK[idx.get(r * N + c)] = k; });
  maze.astarOrder.forEach(([r, c], k) => { astK[idx.get(r * N + c)] = k; });
  maze.path.forEach(([r, c], k) => { routeK[idx.get(r * N + c)] = k; });
  const olenB = Math.max(1, maze.order.length - 1), olenA = Math.max(1, maze.astarOrder.length - 1), plen = maze.path.length - 1;
  // hidden slick patches on the route, and the risk the planner learns around them
  const slickIdx = [0.22, 0.42, 0.6, 0.78].map((f) => Math.max(2, Math.min(plen - 2, Math.round(plen * f))));
  slickIdx.forEach((k) => { const [r, c] = maze.path[k]; slickAt[idx.get(r * N + c)] = k; });
  const risk = new Float32Array(nT);
  tileCells.forEach(([r, c], i) => {
    let d = 99; slickIdx.forEach((k) => { const [sr, sc] = maze.path[k]; d = Math.min(d, Math.hypot(sr - r, sc - c)); });
    risk[i] = d < 4 ? Math.exp(-d / 1.6) : 0;
  });
  const pathPts = maze.path.map(([r, c]) => new THREE.Vector3(cx(c), 0.1, cz(r)));
  const curve = new THREE.CurvePath();
  for (let i = 0; i + 1 < pathPts.length; i++) curve.add(new THREE.LineCurve3(pathPts[i], pathPts[i + 1]));
  tubeSegs = plen * 4;
  tube = new THREE.Mesh(new THREE.TubeGeometry(curve, tubeSegs, 0.06, 6, false), tubeMat); island.add(tube);
  beam.position.set(cx(maze.goal[1]), 1.3, cz(maze.goal[0])); gring.position.set(cx(maze.goal[1]), 0.08, cz(maze.goal[0]));
  const startPos = pathPts[0];
  marker.position.set(startPos.x, fy + 0.25, startPos.z); brackets.position.copy(marker.position);

  function pathPos(s, out) {
    s = Math.min(Math.max(s, 0), plen);
    const i = Math.min(plen - 1, Math.floor(s));
    return out.copy(pathPts[i]).lerp(pathPts[i + 1], s - i);
  }

  const info = { bfsTotal: maze.order.length, astarTotal: maze.astarOrder.length, bfsCount: 0, astarCount: 0, pathLen: plen + 1 };

  // ------------------------------------------------------------------ per-frame
  let T = 0, introT = reduced ? 99 : -1, heading = 0, camCf = 0, quality = 0;
  const par = { x: 0, y: 0, tx: 0, ty: 0 };
  const lookV = new THREE.Vector3(), posV = new THREE.Vector3(), dirV = new THREE.Vector3(), rightV = new THREE.Vector3();
  const curvePos = new THREE.CatmullRomCurve3(CAM_KEYS.map((k) => new THREE.Vector3(...k[0])), false, "centripetal");
  const curveLook = new THREE.CatmullRomCurve3(CAM_KEYS.map((k) => new THREE.Vector3(...k[1])), false, "centripetal");
  const roverAt = new THREE.Vector3(), tv = new THREE.Vector3();
  let narrow = false, aspect = 1.6;

  function framing(cf) {
    const i = Math.min(CHAPTERS - 1, Math.floor(cf)), f = cf - i;
    const a = SHIFT[i], b = SHIFT[Math.min(CHAPTERS - 1, i + 1)];
    return lerp(a, b, sstep(0.78, 1, f));
  }

  function updateCamera() {
    const tt = clamp01(camCf / (CAM_KEYS.length - 1));
    curvePos.getPoint(tt, posV); curveLook.getPoint(tt, lookV);
    dirV.copy(lookV).sub(posV).normalize();
    rightV.crossVectors(dirV, camera.up).normalize();
    // keep the island fully in frame on narrow windows; DIST pulls the whole path back from the island
    const spread = Math.max(1, 1.45 / aspect) * DIST;
    const shift = narrow ? 0 : framing(camCf) * spread;
    posV.sub(lookV).multiplyScalar(spread).add(lookV);
    lookV.addScaledVector(rightV, -shift);
    posV.addScaledVector(rightV, -shift);
    posV.addScaledVector(rightV, par.x * 0.9).y += -par.y * 0.6;
    camera.position.copy(posV); camera.lookAt(lookV);
  }

  function colorTiles(ac) {
    const P = (i) => clamp01(ac - i);
    const p2 = P(2), p3 = P(3), p4 = P(4);
    const bfsCnt = sstep(0.02, 0.34, p2) * olenB, bfsHide = sstep(0.38, 0.46, p2);
    const astCnt = sstep(0.46, 0.8, p2) * olenA, routeT = sstep(0.82, 1, p2) * plen;
    const bloom = sstep(0.55, 0.95, p3) * (1 - p4);
    const s = roverS(ac);
    info.bfsCount = Math.round(bfsCnt * info.bfsTotal / olenB); info.astarCount = Math.round(astCnt * info.astarTotal / olenA);
    for (let i = 0; i < nT; i++) {
      tmp2.copy(BASE);
      const kb = bfsK[i];
      if (kb >= 0 && kb <= bfsCnt && bfsHide < 1) {
        tmp.copy(CYAN).lerp(VIOLET, kb / olenB).multiplyScalar((0.34 + 0.9 * Math.exp(-(bfsCnt - kb) / 5)) * (1 - bfsHide)); tmp2.add(tmp);
      }
      const ka = astK[i];
      if (ka >= 0 && ka <= astCnt) { tmp.copy(AMBER).lerp(PINK, ka / olenA).multiplyScalar(0.36 + 0.9 * Math.exp(-(astCnt - ka) / 5)); tmp2.add(tmp); }
      const pk = routeK[i];
      if (pk >= 0 && pk <= routeT) { tmp.copy(ROUTE).multiplyScalar(0.55 + 0.7 * Math.exp(-(routeT - pk) / 3)); tmp2.add(tmp); }
      if (bloom > 0 && risk[i] > 0.02) { tmp.setHSL(0.33 * (1 - risk[i]), 0.9, 0.5).multiplyScalar(risk[i] * bloom * 0.85); tmp2.add(tmp); }
      const sk = slickAt[i];
      if (sk >= 0 && p3 > 0 && s >= sk) tmp2.add(tmp.copy(MAG).multiplyScalar(1.7 * Math.exp(-(s - sk) * 1.1) + 0.45));
      if (i === startTile) tmp2.copy(STARTC).multiplyScalar(0.95);
      else if (i === goalTile) tmp2.copy(GOALC).multiplyScalar(0.7 + 0.3 * Math.sin(T * 3));
      tiles.setColorAt(i, tmp2);
    }
    tiles.instanceColor.needsUpdate = true;
  }
  function roverS(ac) { return ac < 3 ? 0 : ac >= 4 ? plen : sstep(0.04, 0.88, ac - 3) * plen; }

  // slow-moving info for the page (read by landing.js)
  info.slickNow = 20.0;

  function update(dt, cf, ac) {
    dt = Math.min(0.05, dt); T += dt;
    camCf = clamp01(cf / CHAPTERS) * CHAPTERS;
    if (ac === undefined) ac = cf;
    const P = (i) => clamp01(ac - i);
    if (introT >= 0) introT += dt;
    const grow = reduced ? 1 : easeOut(introT / 1.8);
    wallsGroup.scale.y = Math.max(0.001, grow); wallLineMat.opacity = 0.6 * (0.4 + 0.6 * grow);

    par.x += (par.tx - par.x) * Math.min(1, dt * 3); par.y += (par.ty - par.y) * Math.min(1, dt * 3);
    root.rotation.y = (reduced ? 0.7 : T * 0.07) + 0.6 + cf * 0.28; root.rotation.x = par.y * 0.05;
    island.position.y = reduced ? 0 : Math.sin(T * 0.9) * 0.16;
    rings[0].rotation.z = T * 0.05; rings[1].rotation.z = -T * 0.04;

    // rover
    const s = roverS(ac);
    pathPos(s, roverAt);
    dirV.copy(pathPos(s + 0.2, tv)).sub(pathPos(s - 0.2, roverAt.clone()));
    if (dirV.lengthSq() > 1e-6) {
      const want = Math.atan2(-dirV.z, dirV.x); let d = want - heading; d = Math.atan2(Math.sin(d), Math.cos(d)); heading += d * Math.min(1, dt * 10);
    }
    pathPos(s, roverAt);
    rover.position.set(roverAt.x, 0, roverAt.z); rover.rotation.y = heading;
    roverGlow.material.opacity = 0.7 + 0.25 * Math.sin(T * 5);
    const tp = trailGeo.attributes.position.array, tc = trailGeo.attributes.color.array, moving = ac > 3 && ac < 4;
    for (let i = 0; i < TRAIL; i++) {
      pathPos(s - i * 0.3, tv); tp[i * 3] = tv.x; tp[i * 3 + 1] = 0.16; tp[i * 3 + 2] = tv.z;
      tmp.copy(CYAN).lerp(VIOLET, i / TRAIL).multiplyScalar(moving ? Math.pow(1 - i / TRAIL, 1.6) * 0.8 : 0); tmp.toArray(tc, i * 3);
    }
    trailGeo.attributes.position.needsUpdate = true; trailGeo.attributes.color.needsUpdate = true;

    // route tube grows with the search chapter
    const routeP = sstep(0.82, 1, P(2));
    tube.visible = routeP > 0.001; tube.geometry.setDrawRange(0, Math.floor(routeP * tubeSegs) * 36);
    beam.material.opacity = 0.2 * (0.8 + 0.2 * Math.sin(T * 2.4)); const rs = 1 + 0.25 * Math.sin(T * 3); gring.scale.set(rs, rs, rs);

    // vision overlay
    const vis = sstep(0, 0.15, P(1)) * (1 - sstep(0, 0.25, P(2)));
    vision.visible = vis > 0.01;
    if (vision.visible) {
      frameMat.opacity = 0.9 * vis; vgrid.material.opacity = 0.28 * vis; sweepMat.opacity = 0.35 * vis; markerMat.opacity = 0.95 * vis; brackets.material.opacity = vis;
      sweep.position.z = (((P(1) * 2.4) % 1) - 0.5) * S;
      const k = 1 + 0.12 * Math.sin(T * 4) * vis; brackets.scale.set(k, 1, k);
      marker.position.y = brackets.position.y = fy + 0.25 + 0.06 * Math.sin(T * 2);
    }

    // ARIA* nodes
    const p4 = P(4), av = sstep(0, 0.12, p4) * (1 - sstep(0, 0.3, P(5)));
    ariaGroup.visible = av > 0.01;
    if (ariaGroup.visible) {
      const merge = sstep(0.5, 0.82, p4), R = lerp(6.5, 0.0, merge);
      const lp = linkGeo.attributes.position.array;
      nodes.forEach((n, k) => {
        const a = k * Math.PI / 2 + T * 0.7 + p4 * 5;
        n.position.set(Math.cos(a) * R, ARIA_Y + Math.sin(a * 1.3 + k) * 0.5 * (1 - merge), Math.sin(a) * R);
        n.rotation.y = T + k; n.scale.setScalar(av * (1 - merge * 0.85));
        n.children[0].material.opacity = 0.9 * av * (1 - merge);
        n.position.toArray(lp, k * 6); nodes[(k + 1) % 4].position.toArray(lp, k * 6 + 3);
      });
      // links must reference current positions of the next node: rewrite second endpoint after all moved
      nodes.forEach((n, k) => nodes[(k + 1) % 4].position.toArray(lp, k * 6 + 3));
      linkGeo.attributes.position.needsUpdate = true; links.material.opacity = 0.6 * av * (1 - merge);
      const cs = (0.01 + sstep(0.7, 0.95, p4) * 3.4) * av + 0.05 * Math.sin(T * 6) * merge;
      core.position.set(0, ARIA_Y, 0); core.scale.set(cs * 1.6, cs * 1.6, 1); core.material.opacity = av * merge;
      coreMesh.position.set(0, ARIA_Y, 0); coreMesh.scale.setScalar(Math.max(0.001, sstep(0.72, 0.95, p4) * av)); coreMesh.rotation.y = T * 1.2; coreMesh.rotation.x = T * 0.7;
    }
    farGlow.material.opacity = sstep(0, 0.75, P(6)) * 0.95;

    // space follows the camera so it always looks infinitely far away
    dome.position.copy(camera.position); stars.position.copy(camera.position); stars.rotation.y = T * 0.004 + cf * 0.02;
    for (let i = 0; i < debCount; i++) {
      dPos[i * 3] += dVel[i * 3] * dt; dPos[i * 3 + 1] += dVel[i * 3 + 1] * dt; dPos[i * 3 + 2] += dVel[i * 3 + 2] * dt;
      if (dPos[i * 3 + 1] > 16) dPos[i * 3 + 1] = -16;
    }
    dGeo.attributes.position.needsUpdate = true;

    updateCamera();
    colorTiles(ac);
  }

  let debCount = reduced ? 120 : DEB;
  function setQuality(level) {
    quality = level;
    const pr = [1.5, 1.0, 1.0][level] || 1; const want = Math.min(window.devicePixelRatio || 1, pr);
    if (want !== pixelRatio) { pixelRatio = want; renderer.setPixelRatio(pixelRatio); resize(); }
    stars.geometry.setDrawRange(0, [STARS, 1400, 700][level] || 700);
    debCount = [DEB, 120, 50][level] || 50; debris.geometry.setDrawRange(0, debCount);
  }
  function render() { renderer.render(scene, camera); }
  function resize() {
    const w = Math.max(2, container.clientWidth), h = Math.max(2, container.clientHeight);
    renderer.setSize(w, h, false); aspect = w / h; narrow = w < 900;
    camera.aspect = aspect; camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize); ro.observe(container);
  resize();
  const onMove = (e) => { par.tx = (e.clientX / window.innerWidth - 0.5) * 2; par.ty = (e.clientY / window.innerHeight - 0.5) * 2; };
  if (!reduced) window.addEventListener("pointermove", onMove, { passive: true });
  let lost = false;
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); lost = true; if (world.onLost) world.onLost(); });

  const world = {
    info, update, render, resize, setQuality, onLost: null,
    get quality() { return quality; }, get lost() { return lost; },
    intro() { if (introT < 0) introT = 0; },
    destroy() { ro.disconnect(); window.removeEventListener("pointermove", onMove); renderer.dispose(); canvas.remove(); },
  };
  return world;
}
