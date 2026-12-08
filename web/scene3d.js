// 3D view of the maze rover world (three.js).
// World convention from the Python side: cell (r, c) centre = (x, z) = (c + .5, r + .5);
// heading theta: 0 = +x (east), +pi/2 = +z (south).

export function createScene(THREE, el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  el.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  // "dark neon glass" look: navy gradient backdrop, fog, emissive edges, additive glows (no post-processing)
  const bgCanvas = document.createElement("canvas"); bgCanvas.width = 4; bgCanvas.height = 256;
  const bgCtx = bgCanvas.getContext("2d");
  const bgGrad = bgCtx.createLinearGradient(0, 0, 0, 256);
  bgGrad.addColorStop(0, "#070b18"); bgGrad.addColorStop(0.6, "#0a1028"); bgGrad.addColorStop(1, "#0f1638");
  bgCtx.fillStyle = bgGrad; bgCtx.fillRect(0, 0, 4, 256);
  const bgTex = new THREE.CanvasTexture(bgCanvas); bgTex.colorSpace = THREE.SRGBColorSpace;
  scene.background = bgTex;
  scene.fog = new THREE.Fog(0x0a1029, 40, 90);
  const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.05, 300);

  scene.add(new THREE.HemisphereLight(0xa8c0ff, 0x1a1450, 1.15));
  scene.add(new THREE.AmbientLight(0xb8c8ff, 0.2));
  const sun = new THREE.DirectionalLight(0xdfe8ff, 2.0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  scene.add(sun);
  scene.add(sun.target);
  const rimLight = new THREE.DirectionalLight(0x22d3ee, 0.55);
  rimLight.position.set(-20, 8, -20);
  scene.add(rimLight);

  const C = {
    floor: 0x0c1230, wall: 0x1b2757, wallTop: 0x22d3ee, obstacle: 0x8b5cf6, mud: 0x6b4526, sand: 0xd8b45a,
    start: 0x3b82f6, goal: 0x34d399, path: 0x19e3f0, pruned: 0x64748b, belief: 0xf5a524, unseen: 0x05070f,
  };

  // soft round glow used by additive sprites / points
  const glowTex = (() => {
    const cv = document.createElement("canvas"); cv.width = cv.height = 64;
    const ctx = cv.getContext("2d");
    const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.3, "rgba(255,255,255,.5)"); g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g; ctx.fillRect(0, 0, 64, 64);
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; return t;
  })();
  // line segments outlining boxes (top rectangle + vertical edges) merged into one draw call
  function boxOutlines(cells, half, y0, y1, withBottom) {
    const v = [];
    for (const [r, c] of cells) {
      const x0 = c + 0.5 - half, x1 = c + 0.5 + half, z0 = r + 0.5 - half, z1 = r + 0.5 + half;
      v.push(x0, y1, z0, x1, y1, z0, x1, y1, z0, x1, y1, z1, x1, y1, z1, x0, y1, z1, x0, y1, z1, x0, y1, z0,
        x0, y0, z0, x0, y1, z0, x1, y0, z0, x1, y1, z0, x1, y0, z1, x1, y1, z1, x0, y0, z1, x0, y1, z1);
      if (withBottom) v.push(x0, y0, z0, x1, y0, z0, x1, y0, z0, x1, y0, z1, x1, y0, z1, x0, y0, z1, x0, y0, z1, x0, y0, z0);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(v, 3));
    return g;
  }

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();
  let G = 0;
  const groups = {};                         // things rebuilt with the arena
  const flags = { wave: true, path: true, sonar: true, q: true, risk: false, hidden: false };
  let lastRisk = null, lastHidden = [];
  let clickCb = null;
  let mode = "plan";

  function disposeGroup(name) {
    const g = groups[name];
    if (!g) return;
    g.traverse(o => { if (o.geometry) o.geometry.dispose(); if (o.material) { (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => { if (m.map) m.map.dispose(); m.dispose(); }); } });
    scene.remove(g);
    delete groups[name];
  }
  function newGroup(name) { disposeGroup(name); const g = new THREE.Group(); groups[name] = g; scene.add(g); return g; }

  // ------------------------------------------------------------------ arena
  let wallMesh = null, ghostMesh = null, floorMesh = null, wallGlow = null;
  function setArena(m) {
    G = m.rows;
    const g = newGroup("arena");
    // floor
    const floorMat = new THREE.MeshStandardMaterial({ color: C.floor, roughness: 0.9, metalness: 0.2, emissive: 0x060b22 });
    floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(G, G), floorMat);
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.position.set(G / 2, 0, G / 2);
    floorMesh.receiveShadow = true;
    g.add(floorMesh);
    // subtle glowing grid + bright arena border
    const grid = new THREE.GridHelper(G, G, 0x2a8fb0, 0x1c3a78);
    grid.material.transparent = true; grid.material.opacity = 0.5; grid.material.blending = THREE.AdditiveBlending; grid.material.depthWrite = false;
    grid.position.set(G / 2, 0.002, G / 2);
    g.add(grid);
    const bv = [0, 0, 0, G, 0, 0, G, 0, 0, G, 0, G, G, 0, G, 0, 0, G, 0, 0, G, 0, 0, 0];
    const bg = new THREE.BufferGeometry(); bg.setAttribute("position", new THREE.Float32BufferAttribute(bv, 3));
    const border = new THREE.LineSegments(bg, new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending, depthWrite: false }));
    border.position.y = 0.01; g.add(border);
    // terrain + start/goal pads
    const tiles = [];
    for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
      if (m.grid[r][c]) continue;
      const k = m.cost[r][c];
      if (k >= 5) tiles.push([r, c, C.mud]); else if (k >= 2) tiles.push([r, c, C.sand]);
    }
    tiles.push([m.start[0], m.start[1], C.start]);
    tiles.push([m.goal[0], m.goal[1], C.goal]);
    const tileMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.98, 0.02, 0.98),
      new THREE.MeshStandardMaterial({ roughness: 1 }), tiles.length);
    tiles.forEach(([r, c, col], i) => {
      dummy.position.set(c + 0.5, 0.01, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
      tileMesh.setMatrixAt(i, dummy.matrix); tileMesh.setColorAt(i, tmpColor.set(col));
    });
    tileMesh.receiveShadow = true;
    g.add(tileMesh);
    // walls
    const walls = [];
    for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) if (m.grid[r][c]) walls.push([r, c]);
    const wallGeo = new THREE.BoxGeometry(1, 0.8, 1);
    wallMesh = new THREE.InstancedMesh(wallGeo, new THREE.MeshStandardMaterial({ color: C.wall, roughness: 0.5, metalness: 0.35, emissive: 0x0a1a48 }), walls.length);
    ghostMesh = new THREE.InstancedMesh(wallGeo, new THREE.MeshStandardMaterial({ color: C.wall, transparent: true, opacity: 0.12, depthWrite: false }), walls.length);
    walls.forEach(([r, c], i) => {
      dummy.position.set(c + 0.5, 0.4, r + 0.5); dummy.updateMatrix();
      wallMesh.setMatrixAt(i, dummy.matrix); ghostMesh.setMatrixAt(i, dummy.matrix);
    });
    wallMesh.castShadow = true; wallMesh.receiveShadow = true;
    g.add(wallMesh); g.add(ghostMesh);
    ghostMesh.visible = false;
    // soft cyan glow on top of the walls + emissive edge lines (one instanced mesh + one line batch)
    wallGlow = new THREE.Group();
    const capMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.84, 0.04, 0.84),
      new THREE.MeshBasicMaterial({ color: C.wallTop, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending, depthWrite: false }), walls.length);
    walls.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.82, r + 0.5); dummy.updateMatrix(); capMesh.setMatrixAt(i, dummy.matrix); });
    wallGlow.add(capMesh);
    wallGlow.add(new THREE.LineSegments(boxOutlines(walls, 0.49, 0, 0.805, false),
      new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false })));
    g.add(wallGlow);
    // goal beacon
    const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.35, 3, 24, 1, true),
      new THREE.MeshBasicMaterial({ color: C.goal, transparent: true, opacity: 0.2, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
    beacon.position.set(m.goal[1] + 0.5, 1.5, m.goal[0] + 0.5);
    g.add(beacon);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.45, 32), new THREE.MeshBasicMaterial({ color: C.goal, side: THREE.DoubleSide, blending: THREE.AdditiveBlending }));
    ring.rotation.x = -Math.PI / 2; ring.position.set(m.goal[1] + 0.5, 0.03, m.goal[0] + 0.5);
    g.add(ring);
    groups.arena.userData = { ring, beacon };
    // lights / camera framing
    sun.position.set(G * 0.2, G * 1.4, G * 0.1);
    sun.target.position.set(G / 2, 0, G / 2);
    const s = G * 0.75;
    Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s, near: 1, far: G * 4 });
    sun.shadow.camera.updateProjectionMatrix();
    scene.fog.near = G * 2; scene.fog.far = G * 5;
    orbit.target.set(G / 2, 0, G / 2);
    orbit.radius = G * 1.25;
    clearSearch(); setPath([]); setBelief(null); setPolicy(null); setObstacles([]);
    disposeGroup("riskHeat"); disposeGroup("riskLearned"); disposeGroup("hidden");
    if (lastRisk && lastRisk.rows === G) setRisk(lastRisk);
    applyModeLook();
  }

  // ------------------------------------------------------------------ obstacles
  let obstacleKey = "";
  function setObstacles(list) {
    const key = JSON.stringify(list);
    if (key === obstacleKey && groups.obstacles) return;
    obstacleKey = key;
    const g = newGroup("obstacles");
    if (!list.length) return;
    // violet "glass" boxes: translucent, emissive, bright edge lines
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.86, 0.62, 0.86),
      new THREE.MeshStandardMaterial({ color: C.obstacle, roughness: 0.15, metalness: 0.3, emissive: 0x5b2fd0, emissiveIntensity: 0.55,
        transparent: true, opacity: 0.78 }), list.length);
    list.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.31, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.updateMatrix(); mesh.setMatrixAt(i, dummy.matrix); });
    mesh.castShadow = true;
    g.add(mesh);
    g.add(new THREE.LineSegments(boxOutlines(list, 0.435, 0.0, 0.62, true),
      new THREE.LineBasicMaterial({ color: 0xc4b5fd, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false })));
  }

  // ------------------------------------------------------------------ rover model
  const rover = new THREE.Group();
  scene.add(rover);
  (function buildRover() {
    const dark = new THREE.MeshStandardMaterial({ color: 0x20262d, roughness: 0.5, metalness: 0.4 });
    const pcb = new THREE.MeshStandardMaterial({ color: 0x0f5132, roughness: 0.6 });
    const tyre = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.9 });
    const metal = new THREE.MeshStandardMaterial({ color: 0xc0c7cf, roughness: 0.3, metalness: 0.8 });
    const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.08, 0.42), dark);
    chassis.position.y = 0.1; rover.add(chassis);
    const board = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.03, 0.36), pcb);
    board.position.y = 0.2; rover.add(board);
    for (const z of [-0.24, 0.24]) {
      const w = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.06, 24), tyre);
      w.rotation.x = Math.PI / 2; w.position.set(-0.05, 0.1, z); rover.add(w);
    }
    const caster = new THREE.Mesh(new THREE.SphereGeometry(0.04, 12, 12), metal);
    caster.position.set(0.2, 0.04, 0); rover.add(caster);
    for (const z of [-0.07, 0.07]) {          // HC-SR04 "eyes"
      const eye = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.05, 16), metal);
      eye.rotation.z = Math.PI / 2; eye.position.set(0.3, 0.13, z); rover.add(eye);
    }
    for (const s of [-1, 1]) {                 // side sensors
      const eye = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.04, 12), metal);
      eye.rotation.x = Math.PI / 2; eye.position.set(0.05, 0.13, s * 0.22); rover.add(eye);
    }
    // ESP32 + ArUco marker on top
    const esp = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.02, 0.1), dark);
    esp.position.set(-0.14, 0.225, 0); rover.add(esp);
    const cv = document.createElement("canvas"); cv.width = cv.height = 64;
    const ctx = cv.getContext("2d");
    const bits = [[0,0,0,0,0,0],[0,1,0,1,1,0],[0,0,1,0,1,0],[0,1,1,0,0,0],[0,1,0,1,0,0],[0,0,0,0,0,0]];
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, 64, 64);
    bits.forEach((row, y) => row.forEach((b, x) => { ctx.fillStyle = b ? "#fff" : "#000"; ctx.fillRect(4 + x * 9.33, 4 + y * 9.33, 9.4, 9.4); }));
    const tex = new THREE.CanvasTexture(cv);
    tex.magFilter = THREE.NearestFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const marker = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.3), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8 }));
    marker.rotation.x = -Math.PI / 2; marker.rotation.z = -Math.PI / 2; marker.position.set(0.06, 0.24, 0);
    rover.add(marker);
    const led = new THREE.Mesh(new THREE.SphereGeometry(0.025, 10, 10), new THREE.MeshBasicMaterial({ color: 0x19e3f0 }));
    led.position.set(-0.22, 0.25, 0.12); rover.add(led);
    rover.userData.led = led;
    rover.traverse(o => { if (o.isMesh) o.castShadow = true; });
  })();

  // glow under the rover + a short trail that fades out (one sprite, one Points object)
  const roverGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, color: 0x22d3ee, transparent: true, opacity: 0.6,
    blending: THREE.AdditiveBlending, depthWrite: false }));
  roverGlow.scale.set(1.4, 1.4, 1); roverGlow.position.y = 0.16;
  rover.add(roverGlow);
  const TRAIL = 22;
  const trailPos = new Float32Array(TRAIL * 3), trailCol = new Float32Array(TRAIL * 3), trailT = new Float32Array(TRAIL).fill(-1e9);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(trailPos, 3));
  trailGeo.setAttribute("color", new THREE.BufferAttribute(trailCol, 3));
  const trail = new THREE.Points(trailGeo, new THREE.PointsMaterial({ size: 0.34, map: glowTex, vertexColors: true, transparent: true,
    blending: THREE.AdditiveBlending, depthWrite: false, sizeAttenuation: true }));
  trail.frustumCulled = false;
  scene.add(trail);
  const trailA = new THREE.Color(0x22d3ee), trailB = new THREE.Color(0x8b5cf6);
  function updateTrail(now) {
    const dx = roverPose.x - trailPos[0], dz = roverPose.z - trailPos[2];
    if (dx * dx + dz * dz > 0.0064) {                       // moved > 0.08 cell since the last sample
      trailPos.copyWithin(3, 0, (TRAIL - 1) * 3); trailT.copyWithin(1, 0, TRAIL - 1);
      trailPos[0] = roverPose.x; trailPos[1] = 0.12; trailPos[2] = roverPose.z; trailT[0] = now;
    }
    for (let i = 0; i < TRAIL; i++) {
      const a = Math.max(0, 1 - (now - trailT[i]) / 1100) * 0.85;
      tmpColor.copy(trailA).lerp(trailB, i / TRAIL).multiplyScalar(a);
      trailCol[i * 3] = tmpColor.r; trailCol[i * 3 + 1] = tmpColor.g; trailCol[i * 3 + 2] = tmpColor.b;
    }
    trailGeo.attributes.position.needsUpdate = true; trailGeo.attributes.color.needsUpdate = true;
  }

  const roverPose = { x: 1.5, z: 1.5, th: 0, tx: 1.5, tz: 1.5, tth: 0, init: false };
  function setRover(p) {
    roverPose.tx = p.x; roverPose.tz = p.y; roverPose.tth = p.theta;
    if (!roverPose.init) { roverPose.x = p.x; roverPose.z = p.y; roverPose.th = p.theta; roverPose.init = true; trailT.fill(-1e9); }
  }
  function snapRover() { roverPose.init = false; }

  // sonar rays
  const sonarLines = [0, -Math.PI / 2, Math.PI / 2].map((a, i) => {
    const geo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(1, 0, 0)]);
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: i === 0 ? 0xff4d4d : 0x42d07c, transparent: true, opacity: 0.85 }));
    line.userData.angle = a;
    scene.add(line);
    return line;
  });
  let sonarCells = [2.5, 2.5, 2.5];
  function setSonar(cm) { if (cm) sonarCells = cm.map(v => v / 20); }

  // ------------------------------------------------------------------ route
  let routeDash = null;
  function dashCanvas() {
    const cv = document.createElement("canvas"); cv.width = 128; cv.height = 8;
    const ctx = cv.getContext("2d");
    const g = ctx.createLinearGradient(0, 0, 128, 0);
    g.addColorStop(0, "rgba(255,255,255,0)"); g.addColorStop(0.12, "rgba(255,255,255,1)"); g.addColorStop(0.55, "rgba(255,255,255,.9)");
    g.addColorStop(0.7, "rgba(255,255,255,0)"); g.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 8);
    return cv;
  }
  function setPath(path) {
    routeDash = null;
    const g = newGroup("path");
    if (!path || path.length < 2) return;
    const curve = new THREE.CurvePath();
    for (let i = 0; i + 1 < path.length; i++) {
      const a = path[i], b = path[i + 1];
      curve.add(new THREE.LineCurve3(new THREE.Vector3(a[1] + 0.5, 0.06, a[0] + 0.5), new THREE.Vector3(b[1] + 0.5, 0.06, b[0] + 0.5)));
    }
    const segs = Math.max(8, path.length * 4);
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, 0.035, 8, false),
      new THREE.MeshStandardMaterial({ color: C.path, emissive: C.path, emissiveIntensity: 1.0 }));
    g.add(tube);
    // flowing dashes: a wider additive tube whose texture scrolls along the route
    const dash = new THREE.CanvasTexture(dashCanvas());
    dash.colorSpace = THREE.SRGBColorSpace; dash.wrapS = THREE.RepeatWrapping;
    dash.repeat.set(Math.max(2, path.length * 0.9), 1);
    const halo = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, 0.085, 8, false),
      new THREE.MeshBasicMaterial({ map: dash, color: 0x7df3ff, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false }));
    g.add(halo);
    routeDash = dash;
    const end = path[path.length - 1];
    const pin = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.3, 16), new THREE.MeshStandardMaterial({ color: C.path, emissive: C.path, emissiveIntensity: 0.9 }));
    pin.rotation.x = Math.PI; pin.position.set(end[1] + 0.5, 0.35, end[0] + 0.5);
    g.add(pin);
    g.visible = flags.path;
  }

  // ------------------------------------------------------------------ search wave
  let wave = null;
  function clearSearch() { disposeGroup("wave"); wave = null; }
  function playSearch(viz, duration = 1.5) {
    clearSearch();
    if (!viz || !viz.order) return;
    const g = newGroup("wave");
    const order = viz.order;
    const n = order.length;
    if (n) {
      const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.9, 0.03, 0.9),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending, depthWrite: false }), n);
      order.forEach(([r, c, tag], i) => {
        dummy.position.set(c + 0.5, 0.035, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        const t = n > 1 ? i / (n - 1) : 0;
        if (tag === 1) tmpColor.setHSL(0.08 - 0.05 * t, 0.9, 0.55 - 0.15 * t);   // backward search: orange
        else tmpColor.setHSL(0.52 + 0.24 * t, 0.85, 0.5);                          // forward: cyan -> violet
        mesh.setColorAt(i, tmpColor);
      });
      mesh.count = 0;
      g.add(mesh);
      wave = { mesh, n, t0: performance.now(), dur: duration * 1000 };
    }
    if (viz.pruned && viz.pruned.length) {
      const pm = new THREE.InstancedMesh(new THREE.BoxGeometry(0.96, 0.02, 0.96),
        new THREE.MeshBasicMaterial({ color: C.pruned, transparent: true, opacity: 0.5, depthWrite: false }), viz.pruned.length);
      viz.pruned.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.025, r + 0.5); dummy.updateMatrix(); pm.setMatrixAt(i, dummy.matrix); });
      g.add(pm);
    }
    if (viz.path && viz.path.length > 1) {        // comparison replay draws its own route
      const curve = new THREE.CurvePath();
      for (let i = 0; i + 1 < viz.path.length; i++) {
        const a = viz.path[i], b = viz.path[i + 1];
        curve.add(new THREE.LineCurve3(new THREE.Vector3(a[1] + 0.5, 0.09, a[0] + 0.5), new THREE.Vector3(b[1] + 0.5, 0.09, b[0] + 0.5)));
      }
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, viz.path.length * 4, 0.06, 8, false),
        new THREE.MeshStandardMaterial({ color: 0xffe066, emissive: 0xffe066, emissiveIntensity: 0.7 }));
      tube.visible = false;
      g.add(tube);
      if (wave) wave.tube = tube; else tube.visible = true;
    }
    g.visible = flags.wave;
  }

  // ------------------------------------------------------------------ explore: belief / fog
  function setBelief(b) {
    const g = newGroup("belief");
    const active = b && b.active;
    if (ghostMesh) ghostMesh.visible = !!active;
    if (wallMesh) wallMesh.visible = !active;
    if (wallGlow) wallGlow.visible = !active;
    if (!active) return;
    const seen = new Set(b.seen.map(([r, c]) => r * 1000 + c));
    const walls = b.walls;
    if (walls.length) {
      const wm = new THREE.InstancedMesh(new THREE.BoxGeometry(0.96, 0.8, 0.96),
        new THREE.MeshStandardMaterial({ color: C.belief, roughness: 0.6 }), walls.length);
      walls.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.4, r + 0.5); dummy.updateMatrix(); wm.setMatrixAt(i, dummy.matrix); });
      wm.castShadow = true;
      g.add(wm);
    }
    const unseen = [];
    for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) if (!seen.has(r * 1000 + c)) unseen.push([r, c]);
    if (unseen.length) {
      const fm = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 0.04, 1),
        new THREE.MeshBasicMaterial({ color: C.unseen, transparent: true, opacity: 0.72, depthWrite: false }), unseen.length);
      unseen.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.05, r + 0.5); dummy.updateMatrix(); fm.setMatrixAt(i, dummy.matrix); });
      g.add(fm);
    }
  }

  // ------------------------------------------------------------------ Q-learning policy arrows
  function setPolicy(cells) {
    const g = newGroup("policy");
    if (!cells || !cells.length) return;
    let lo = Infinity, hi = -Infinity;
    cells.forEach(c => { lo = Math.min(lo, c[3]); hi = Math.max(hi, c[3]); });
    const geo = new THREE.ConeGeometry(0.16, 0.42, 3);
    geo.rotateZ(-Math.PI / 2);                // point along +x
    const mesh = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9 }), cells.length);
    const yaw = [Math.PI / 2, 0, -Math.PI / 2, Math.PI];   // N E S W
    cells.forEach(([r, c, a, v], i) => {
      dummy.position.set(c + 0.5, 0.08, r + 0.5); dummy.rotation.set(0, yaw[a], 0); dummy.scale.set(1, 0.25, 1); dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      const t = hi > lo ? (v - lo) / (hi - lo) : 1;
      mesh.setColorAt(i, tmpColor.setHSL(0.66 - 0.5 * t, 0.9, 0.5));
    });
    dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1);
    g.add(mesh);
    g.visible = flags.q;
  }

  // ------------------------------------------------------------------ risk heatmap + learned hazards
  function setRisk(d) {
    lastRisk = d;
    disposeGroup("riskHeat"); disposeGroup("riskLearned");
    if (!d || !d.risk || !d.risk.length || d.rows !== G) return;
    const heat = [], learned = [];
    for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
      const v = d.risk[r][c];
      if (v >= 0.05) heat.push([r, c, v]);
      if (d.learned[r][c] >= 0.25) learned.push([r, c, d.learned[r][c]]);
    }
    if (heat.length) {
      const g = newGroup("riskHeat");
      const m = new THREE.InstancedMesh(new THREE.BoxGeometry(0.96, 0.012, 0.96),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.6, depthWrite: false }), heat.length);
      heat.forEach(([r, c, v], i) => {
        dummy.position.set(c + 0.5, 0.035, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix();
        m.setMatrixAt(i, dummy.matrix);
        m.setColorAt(i, tmpColor.setHSL(0.33 * (1 - Math.min(1, v * 1.25)), 0.9, 0.48));
      });
      g.add(m);
      g.visible = flags.risk;
    }
    if (learned.length) {
      const g = newGroup("riskLearned");
      const m = new THREE.InstancedMesh(new THREE.BoxGeometry(0.8, 0.05, 0.8),
        new THREE.MeshBasicMaterial({ color: 0xe0408f, transparent: true, opacity: 0.85 }), learned.length);
      learned.forEach(([r, c, v], i) => {
        dummy.position.set(c + 0.5, 0.06, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.scale.set(0.5 + 0.5 * v, 1, 0.5 + 0.5 * v); dummy.updateMatrix();
        m.setMatrixAt(i, dummy.matrix);
      });
      dummy.scale.set(1, 1, 1);
      g.add(m);
    }
  }
  function setHidden(cells) {
    lastHidden = cells || [];
    disposeGroup("hidden");
    if (!lastHidden.length) return;
    const g = newGroup("hidden");
    const m = new THREE.InstancedMesh(new THREE.BoxGeometry(0.94, 0.02, 0.94),
      new THREE.MeshStandardMaterial({ color: 0x7fd3ff, roughness: 0.05, metalness: 0.6, transparent: true, opacity: 0.6 }), lastHidden.length);
    lastHidden.forEach(([r, c], i) => { dummy.position.set(c + 0.5, 0.025, r + 0.5); dummy.rotation.set(0, 0, 0); dummy.scale.set(1, 1, 1); dummy.updateMatrix(); m.setMatrixAt(i, dummy.matrix); });
    g.add(m);
    g.visible = flags.hidden;
  }

  // ------------------------------------------------------------------ camera control
  const orbit = { target: new THREE.Vector3(10, 0, 10), radius: 25, theta: 0.55, phi: 0.82 };
  let view = "orbit";
  function setView(v) { view = v; camera.up.set(0, 1, 0); if (v === "top") camera.up.set(0, 0, -1); }
  function updateCamera(dt) {
    if (view === "orbit") {
      const { target, radius, theta, phi } = orbit;
      camera.position.set(target.x + radius * Math.sin(phi) * Math.sin(theta), target.y + radius * Math.cos(phi),
        target.z + radius * Math.sin(phi) * Math.cos(theta));
      camera.lookAt(target);
    } else if (view === "top") {
      camera.position.set(G / 2, G * 1.35, G / 2 + 0.001);
      camera.lookAt(G / 2, 0, G / 2);
    } else {
      const k = 1 - Math.exp(-dt * 4);
      const want = new THREE.Vector3(roverPose.x - Math.cos(roverPose.th) * 2.4, 1.7, roverPose.z - Math.sin(roverPose.th) * 2.4);
      camera.position.lerp(want, k);
      camera.lookAt(roverPose.x + Math.cos(roverPose.th) * 1.5, 0.2, roverPose.z + Math.sin(roverPose.th) * 1.5);
    }
  }
  const dom = renderer.domElement;
  let drag = null;
  dom.addEventListener("contextmenu", e => e.preventDefault());
  dom.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, btn: e.button, shift: e.shiftKey }; dom.setPointerCapture(e.pointerId); });
  dom.addEventListener("pointermove", e => {
    if (!drag || view !== "orbit") return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.btn === 2 || drag.shift) {
      const s = orbit.radius / 600;
      const right = new THREE.Vector3(Math.cos(orbit.theta), 0, -Math.sin(orbit.theta));
      const fwd = new THREE.Vector3(-Math.sin(orbit.theta), 0, -Math.cos(orbit.theta));
      orbit.target.addScaledVector(right, -dx * s).addScaledVector(fwd, dy * s);
    } else {
      orbit.theta -= dx * 0.006;
      orbit.phi = Math.min(1.45, Math.max(0.12, orbit.phi - dy * 0.006));
    }
  });
  dom.addEventListener("pointerup", e => {
    if (drag && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 5 && drag.btn === 0 && clickCb && floorMesh) {
      const rect = dom.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(ndc, camera);
      const hit = ray.intersectObject(floorMesh)[0];
      if (hit) clickCb(Math.floor(hit.point.z), Math.floor(hit.point.x));
    }
    drag = null;
  });
  dom.addEventListener("wheel", e => { e.preventDefault(); orbit.radius = Math.min(G * 3, Math.max(3, orbit.radius * (1 + Math.sign(e.deltaY) * 0.1))); }, { passive: false });
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  function applyModeLook() {}
  function setMode(m) { mode = m; }
  function setFlags(f) {
    Object.assign(flags, f);
    if (groups.wave) groups.wave.visible = flags.wave;
    if (groups.path) groups.path.visible = flags.path;
    if (groups.policy) groups.policy.visible = flags.q;
    if (groups.riskHeat) groups.riskHeat.visible = flags.risk;
    if (groups.hidden) groups.hidden.visible = flags.hidden;
    sonarLines.forEach(l => (l.visible = flags.sonar));
  }

  // ------------------------------------------------------------------ render loop
  // report 3D problems on screen instead of failing silently
  let reported = false;
  function report(where, e) {
    console.error("3D " + where, e);
    if (reported) return;
    reported = true;
    const box = document.getElementById("three-error");
    if (box) { box.innerHTML = `<b>3D view problem in ${where}:</b> ${e && e.message ? e.message : e}<br>The simulation and panels keep working.`; box.classList.remove("hidden"); }
  }
  function safe(name, fn) { return (...args) => { try { return fn(...args); } catch (e) { report(name, e); } }; }

  let last = performance.now();
  function frame(now) {
    try { frameInner(now); } catch (e) { report("render loop", e); }
    requestAnimationFrame(frame);
  }
  function frameInner(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    const k = 1 - Math.exp(-dt * 14);
    roverPose.x += (roverPose.tx - roverPose.x) * k;
    roverPose.z += (roverPose.tz - roverPose.z) * k;
    let d = roverPose.tth - roverPose.th;
    d = Math.atan2(Math.sin(d), Math.cos(d));
    roverPose.th += d * k;
    rover.position.set(roverPose.x, 0, roverPose.z);
    rover.rotation.y = -roverPose.th;
    rover.userData.led.material.color.setHSL(0.52, 1, 0.45 + 0.25 * Math.sin(now / 200));
    sonarLines.forEach((line, i) => {
      const a = roverPose.th + line.userData.angle;
      const len = sonarCells[i];
      const p = line.geometry.attributes.position;
      p.setXYZ(0, roverPose.x, 0.13, roverPose.z);
      p.setXYZ(1, roverPose.x + Math.cos(a) * len, 0.13, roverPose.z + Math.sin(a) * len);
      p.needsUpdate = true;
      line.geometry.computeBoundingSphere();
    });
    if (wave) {
      const f = Math.min(1, (now - wave.t0) / wave.dur);
      wave.mesh.count = Math.max(1, Math.floor(f * wave.n));
      if (f >= 1) { if (wave.tube) wave.tube.visible = true; wave = null; }
    }
    if (groups.arena && groups.arena.userData.ring) {
      const s = 1 + 0.15 * Math.sin(now / 300);
      groups.arena.userData.ring.scale.set(s, s, s);
    }
    if (routeDash) routeDash.offset.x -= dt * 0.9;       // flowing route dashes
    roverGlow.material.opacity = 0.5 + 0.15 * Math.sin(now / 260);
    updateTrail(now);
    updateCamera(dt);
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  const api = { setArena, setObstacles, setRover, snapRover, setSonar, setPath, playSearch, clearSearch,
    setBelief, setPolicy, setRisk, setHidden, setView, setFlags, setMode };
  for (const k of Object.keys(api)) api[k] = safe(k, api[k]);
  api.onCellClick = (cb) => { clickCb = cb; };
  return api;
}
