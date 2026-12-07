# Vision-Guided Autonomous Maze Rover: 3D AI Edition

A fully software-based version of the project. The physical rover, maze and overhead camera
are simulated; **all the AI runs locally on your laptop** and decides how the rover moves.
You watch and control everything in a **3D view in the browser** (three.js).

| What | How it is done here |
|---|---|
| Overhead camera + OpenCV ArUco tracking | Simulated camera image (blur, noise) → real OpenCV ArUco detection → rover pose; colour classification → map + terrain |
| AI planning | **12 search algorithms** you can pick, plus **D\* Lite** replanning and a **Q-learning** agent |
| Wi-Fi UDP to ESP32 | Real UDP sockets between the "laptop" (AI) and the "rover firmware", with 8 ms delay + 1 % packet loss |
| Rover hardware | 2WD differential-drive physics with motor lag, 4 % wheel slip, slower on sand and mud, wall sliding |
| Ultrasonic sensors | 3 ray-cast sonars (front/left/right) with noise and missed echoes; emergency stop |
| Fuzzy wall-centering | Sugeno fuzzy controller in the rover firmware |
| Live benchmarking UI | 3D view + live metrics + "compare all algorithms" + run history |
| **Risk-aware planning (new)** | Safety-weight slider + risk heatmap; the rover **learns hidden hazards from its own experience** (wheel slip and wall scrapes) and every cost-aware algorithm avoids them |

## 1. Setup (Windows, once)

**Easiest: double-click `run.bat`.** It creates a private Python environment, installs the packages and the
3D library on the first run, and starts everything. The manual steps are below if you prefer them.

1. Install **Python 3.10 or newer** from python.org (tick *Add python.exe to PATH*).
2. In this folder run:
   ```
   pip install -r requirements.txt
   ```
3. *(Optional, recommended before the presentation)* save the 3D library so the demo works
   without internet:
   ```
   python get_three.py
   ```

## 2. Run

```
python server.py
```
Your browser opens **http://localhost:8000**. Stop with Ctrl+C.
Options: `--maze trap --size large --seed 42 --port 8000 --no-browser`.

## 3. Using the interface

**Left panel**
1. **Arena**: choose the maze type and size, optionally a seed (same seed = same maze, good for fair comparisons), then *Generate arena*.
2. **AI mode**
   - **Plan**: the camera sees the whole maze; the chosen algorithm plans the route; the plan is repaired when obstacles appear.
   - **Explore**: the maze is **unknown**. The camera only gives the rover's position (like GPS). The rover maps walls with its sonars (amber walls; dark tiles = unseen) and replans each time it finds a wall on its route.
   - **Q-learning**: a reinforcement-learning agent learns the maze by trial and error, then the rover drives the learned policy (arrows; colour = learned value). If the route gets blocked, it keeps learning from where it is.
3. **Search algorithm**: any of the 12 (grouped Uninformed / Informed / Dynamic / Local).
4. **Risk & learning**: *safety weight* slider (0 = shortest route; higher = keep away from walls, boxes, sand and mud),
   *learn risk from experience* switch, *hidden slick patches* (for newly generated arenas), *Forget learned risk*.
5. **Run**: Start / Pause / Reset, simulation speed 0.25× to 4×, *Obstacle on route*, *Clear obstacles*.
   **Click any floor tile in 3D** to add or remove a box.

**3D view**: drag = rotate, right-drag (or Shift+drag) = pan, wheel = zoom. Views: Orbit / Chase (follows the rover) / Top.
Toggles: search wave (cells in the order the algorithm expanded them), route, sonar beams, Q-policy arrows,
**risk heatmap** (green → red = risk of each tile; magenta squares = hazards the rover has learned), **reveal hidden slick** (shows where the secret low-grip patches really are).

**Right panel**: status, planner metrics (nodes expanded, replans, planning time), Wi-Fi command latency,
**replanning latency** (obstacle appears → new route reaches the rover; target < 100 ms), sonar readings,
terrain, **route safety score**, measured wheel slip, seconds spent on hidden slick, wall scrapes, and the live **camera feed exactly as the AI sees it** (green box = ArUco marker detected).

**Bottom drawer**
- **Compare all algorithms**: runs all 12 on the current arena: nodes expanded, frontier (memory), path length, cost, optimal or not, **safety %**, time. Click a row to replay that algorithm's search in 3D.
- **Run history**: every finished run (mode, arena, algorithm, time, distance, replans, total nodes expanded…). Use the same seed to compare A* vs D\* Lite in Explore mode, or search vs Q-learning.

## 4. Algorithms

| Group | Algorithm | Key idea | Optimal? |
|---|---|---|---|
| Uninformed | BFS | expands in rings | fewest steps (ignores terrain cost) |
| | DFS | one corridor at a time | no |
| | Uniform-Cost (Dijkstra) | cheapest-first | yes (any terrain cost) |
| | Iterative Deepening | DFS with growing depth limit | fewest steps, but repeats work |
| | Bidirectional BFS | search from both ends, meet in middle | fewest steps |
| Informed | Greedy Best-First | f = h | no |
| | A\* | f = g + h, Manhattan h (admissible, consistent) | yes |
| | Weighted A\* (w=2) | f = g + 2h | cost ≤ 2 × optimal |
| | A\* + AC-3 (CSP) | arc consistency removes dead ends, then A\* | yes |
| Dynamic | D\* Lite | backward incremental search; repairs instead of re-searching | yes |
| Local | Hill Climbing | always move closer to the goal; no memory | no (gets stuck) |
| | Simulated Annealing | random moves, uphill moves accepted with p = e^(−Δ/T) | no |
| Learning | Q-learning | Q(s,a) ← Q + α(r + γ·max Q(s′) − Q) | learns the optimal path |

**CSP formulation of AC-3** (`ai/search.py`): variables = free cells, domain {USEFUL, DEAD};
constraint = a USEFUL cell needs ≥ 2 USEFUL neighbours (start/goal ≥ 1). AC-3 propagates removals
through a queue. It removes all dead ends but never a cell of a simple start→goal path, so A\* stays optimal.

## 5. Maze types: each one shows a different algorithm's strength

Results from `python benchmark.py` (20 mazes per type × medium and large; files in `results/`).

| Maze | What it is | Winner | Key evidence |
|---|---|---|---|
| Perfect | one route, many dead ends | **A\*+AC-3** (known map), **D\* Lite** (unknown map) | AC-3 cuts A\*'s work by ~17 %; exploring unknown perfect mazes, D\* Lite needs **2.4× less** planning work than A\* |
| Braided | loops, several routes | **A\*** / Greedy | A\* expands 0.28× of BFS, optimal |
| Open field | scattered boxes | **Greedy / Weighted A\*** | Greedy expands only 0.17× of BFS (but path 17 % longer); A\* 0.24×, optimal |
| Weighted terrain | mud ×5, sand ×2 | **Uniform-Cost / A\*** | BFS's route costs **1.59×** optimal, Greedy's 1.83×; UCS and A\* always optimal |
| Heuristic trap | cup-shaped wall facing the start | **A\*** (robust) | Greedy loses its advantage (0.64× of BFS vs 0.17× in open field); **Hill Climbing fails 100 %**, Simulated Annealing 100 % |
| Rooms and doors | floor plan with doors | **Bidirectional BFS** (uninformed) / A\* | Bidirectional BFS 0.62× of BFS, same optimal path |

More findings:
- **Iterative Deepening** finds optimal-length paths with tiny memory but repeats work: 50 to 150× the expansions of BFS.
- **Local search** is cheap but unreliable: Hill Climbing succeeds in only 5 % of braided mazes and 0 % of perfect ones.
- **Q-learning** learns the optimal policy in about **80 to 190 episodes (under 1 s)** on medium mazes. Weighted terrain is the hardest: the cheapest path is not the shortest, so it converges less often.
- **D\* Lite vs A\* when exploring** (honest result): D\* Lite wins clearly in dead-end-heavy mazes (perfect: 797 vs 1,942 nodes). It roughly ties in braided mazes and rooms, and loses in open fields, where A\*'s searches are already tiny and repairing the old search costs more than starting fresh.

## 6. Novelty: risk-aware planning with an experience-learned risk map

**Idea.** Shortest is not the same as safe. Every tile gets a risk between 0 and 1 from two sources, and the planner adds it to the tile's cost:

```
cost'(tile) = terrain cost + w_safety · 10 · static risk + 12 · learned risk
```

- **Static risk** (known from the map): tight corridors and tiles hugging walls or boxes (scrape risk), plus sand and mud.
  The *safety weight* slider is `w_safety`.
- **Learned risk** (discovered while driving), with two sensors:
  - **Slip**: the wheel encoders say how far the rover *should* have moved, the overhead camera (ArUco) says how far it *really* moved.
    `slip = 1 − camera distance / encoder distance`. Slip that the terrain class does not already explain
    (the camera sees plain floor!) means a hidden hazard such as oil or loose gravel.
  - **Contact**: the rover's shock counter ticks when it scrapes a wall.
  Evidence is also spread to the four neighbouring tiles (hazards are spatially correlated), never into walls.
- **Hidden slick patches** (simulation only): each non-perfect arena gets up to 3 low-grip patches that look like normal floor to the
  camera. They sit on the cheapest route, but only where a detour exists. On a patch the rover has 40 % grip and gets random yaw kicks.
- **No planner changes needed**: UCS, A\*, Weighted A\*, A\* + AC-3, D\* Lite and the Q-learner all use costs, so all of them become
  risk-aware. BFS, DFS and Greedy ignore costs, so they stay blind to risk, which is itself a good thing to show. The A\* heuristic stays admissible
  (the added cost is never negative).

**Why it is interesting.** The same loop is what planetary rovers need: compare visual odometry with wheel odometry to detect slip, remember where the
ground was bad and plan around it. This project closes that loop with a laptop AI, a camera and a cheap rover, entirely in software, and measures the benefit.
It is a combination of known ideas (risk-weighted A\*, slip detection, learned traversability), not a new algorithm. Say so in the report.

**Measured** (`python benchmark_risk.py`, results in `results/D_*`):

| Run (A\*, 12 small arenas with hidden slick, 4 maze types × 3 seeds) | Time on slick | Wall scrapes | Run time |
|---|---|---|---|
| Baseline (learning off) | 20.0 s | 112 | 47.2 s |
| Lap 1: learning on, empty memory | 14.5 s | 38 | 41.1 s |
| **Lap 2: memory kept** | **0.7 s** | 57 | **40.4 s** |

All 36 runs reached the goal. Lap 1 already helps because the rover learns the first patch it meets and avoids the later ones.
Lap 2 is almost slick-free and about 14 % faster than the baseline, even though it drives about 17 % further (5.3 m → 6.2 m on average), because slick patches slow the rover so much.

Safety weight sweep (8 medium arenas per type, offline): the route safety score rises from 80 % to 88 % (open field), 80 % to 86 % (rooms) and 83 % to 88 % (trap maze)
for at most 1.3 % extra path length (6.4 % in the trap maze at the highest weight). Perfect mazes have exactly one route, so there is nothing to choose and the weight does nothing there; braided mazes gain about 1 point.
Most of the safety comes almost for free because many routes are equally short and the planner simply picks the safest one.

**Limits to mention honestly.**
1. It is a simulation. The slip estimate works because the camera and the encoders are accurate; real hardware needs calibration.
2. The first patch on a route is always met before it is known; the benefit is for the rest of the run and for repeat runs.
3. Slip cannot be measured while the rover is accelerating, braking or turning, so patches right at the start or goal are learned less reliably (placement avoids them).
4. With hidden slick the rover scrapes walls more often (yaw kicks). In arenas without hidden patches there were 0 wall bumps in all automated tests.
5. Inspiration for the safety-weight and heatmap idea: the NAVIRO project (github.com/kabishS/naviro). The code here is independent. Cite it in the report.

## 7. Measured system performance (simulation)
- Wi-Fi command latency: ≈ 10 ms (8 ms simulated + processing)
- **Replanning latency** (obstacle appears → new route at the rover): mean ≈ 73 ms, max 98 ms in tests (≤ 100 ms target)
- Vision: ≈ 6–12 ms per frame (ArUco pose error ≈ 0.02 cell, terrain classification 100 % correct in tests)
- Wall collisions in automated tests: 0 (arenas without hidden slick patches; with them, bumps happen only as a result of the patches, by design)

## 8. Architecture

```
 ┌──────────── laptop (ai/) ─────────────┐         UDP "Wi-Fi"        ┌──────── rover (sim/) ────────┐
 │ camera frame → vision.py (ArUco, map) │  cmd: pose + waypoint ───► │ rover.py firmware:           │
 │ brain.py: plan / explore / Q-learning │                            │  odometry + camera fusion    │
 │   search.py (12 algos), dstar_lite.py │ ◄── telemetry, sonar scans │  fuzzy.py controller         │
 │   qlearning.py                        │      emergency alerts      │  sonar safety stop           │
 └───────────────▲───────────────────────┘                            └──────────────┬───────────────┘
                 │ overhead camera image                                             │ wheel speeds
 ┌───────────────┴───────────────────────────────────────────────────────────────────▼───────────────┐
 │ world.py: arena, obstacles, physics (slip, mud, wall sliding), sonar ray casting, camera render   │
 └───────────────────────────────────────────────────────────────────────────────────────────────────┘
 server.py (Python standard library): REST + live stream (SSE) + camera stream → web/ (three.js 3D UI)
```

The AI never reads the simulator's internal state. It only gets camera images, UDP telemetry
and sonar scans, the same information it would get from real hardware.

## 9. Files

```
run.bat              double-click on Windows: sets up everything and starts the demo
server.py            runs simulation + AI + web server (python server.py --no-hazards for arenas without hidden slick)
benchmark.py         report benchmarks A-C (CSV + charts in results/)
benchmark_risk.py    report benchmark D: safety weight sweep + learning from experience
get_three.py         download three.js for offline use
ai/search.py         the 12 search algorithms + AC-3 + metrics
ai/dstar_lite.py     D* Lite incremental planner
ai/qlearning.py      tabular Q-learning agent
ai/mazes.py          the 6 maze/arena generators (+ descriptions)
ai/vision.py         ArUco pose + map/terrain classification from the camera image
ai/risk.py           static risk, slip + contact learning, risk-aware cost
ai/brain.py          the AI controller: plan / explore / Q-learning modes, path following
sim/world.py         physics, sensors, camera rendering
sim/rover.py         ESP32 firmware (UDP, odometry, sensor fusion, safety) + physics loop
sim/fuzzy.py         fuzzy wall-centering controller
sim/config.py        all parameters (noise, speeds, ports, latency)
web/                 index.html, style.css, app.js (UI), scene3d.js (three.js scene)
tests/smoke_test.py  automated end-to-end test of every mode (no browser needed)
results/             benchmark output
```

## 10. Demo script for the presentation (about 8 min)
1. **Trap, medium, seed 7, Plan, Greedy** → Start: the search wave rushes into the cup. Switch to **A\***, Reset, Start: optimal. Switch to **Hill Climbing**: it gets stuck in the cup.
2. **Compare all algorithms** on the same arena → table + chart; click rows to replay searches in 3D.
3. **Weighted terrain**: BFS vs Uniform-Cost. BFS drives through the mud (look at path *cost* and run time).
4. **Braided**: A\*, Start, then click boxes onto the route → replanning latency under 100 ms.
5. **Explore, perfect maze, seed 3**: A\* then D\* Lite (Reset between) → Run history shows total nodes expanded.
6. **Q-learning**: Train → learning curve + policy arrows → Start → block the route → it re-learns.
7. **Risk & learning (the novelty)**: Braided or Open arena, seed 4, Plan, A\*, *Risk heatmap* on, *Reveal hidden slick* on. Start: the rover drives onto a patch, the live slip reading jumps, a magenta tile appears and the route bends around it.
   Press Reset and Start again: lap 2 avoids the patches (compare *Slick s* in Run history). Then raise the safety weight to 2 and show the route moving away from the walls, and run *Compare all algorithms* to show that BFS and Greedy ignore risk (lower *Safety*).

## 11. Troubleshooting
- **Black 3D area / red box at top**: the browser could not load three.js. Connect to the internet or run `python get_three.py` once. If the red box names an error, the panels still work; send the message to the team member owning `scene3d.js`.
- **`module 'cv2' has no attribute 'aruco'`**: `pip uninstall opencv-python` then `pip install opencv-contrib-python`.
- **`run.bat` closes immediately**: open a Command Prompt in this folder and run it there to read the message (usually Python is not on PATH).
- **Port 8000 busy**: `python server.py --port 8080`.
- **Windows firewall pop-up**: allow Python on private networks (everything runs on 127.0.0.1).
- **Check everything works without a browser**: `python tests/smoke_test.py`.
