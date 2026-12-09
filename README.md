# Vision-Guided Autonomous Maze Rover: 3D AI Edition

- **Course:** Artificial Intelligence, Semester III, Instructor: Dr. Sohail Iqbal
- **Team:** Rehan Ahmed (553327), M Hassan (540896), M Abdullah Cheema (551210)
- **GitHub:** https://github.com/RCodes729/vision-guided-maze-rover
- **YouTube demo video:** `YOUTUBE_LINK_HERE`
- **Repository diagram (GitDiagram):** https://gitdiagram.com/RCodes729/vision-guided-maze-rover

A fully software-based version of the project. The physical rover, maze and overhead camera
are simulated; **all the AI runs locally on your laptop** and decides how the rover moves.
You watch and control everything in a **3D view in the browser** (three.js).

| What | How it is done here |
|---|---|
| Overhead camera + OpenCV ArUco tracking | Simulated camera image (blur, noise) → real OpenCV ArUco detection → rover pose; colour classification → map + terrain |
| AI planning | **13 search algorithms** you can pick (including the hybrid **ARIA\***), plus **D\* Lite** replanning and a **Q-learning** agent |
| Wi-Fi UDP to ESP32 | Real UDP sockets between the "laptop" (AI) and the "rover firmware", with 8 ms delay + 1 % packet loss |
| Rover hardware | 2WD differential-drive physics with motor lag, 4 % wheel slip, slower on sand and mud, wall sliding |
| Ultrasonic sensors | 3 ray-cast sonars (front/left/right) with noise and missed echoes; emergency stop |
| Fuzzy wall-centering | Sugeno fuzzy controller in the rover firmware |
| Live benchmarking UI | 3D view + live metrics + "compare all algorithms" + run history |
| **Risk-aware planning (new)** | Safety-weight slider + risk heatmap; the rover **learns hidden hazards from its own experience** (wheel slip and wall scrapes) and every cost-aware algorithm avoids them |

## Problem and target users

**Problem.** A robot has to drive through a grid map whose costs and obstacles change while it moves (a box appears on the route, sand and mud
slow it down), and some hazards are hidden (a low-grip patch looks like normal floor, so the wheels slip). The robot does not know its position
from the map alone: it is located by an overhead camera that tracks an ArUco marker. It must replan fast (target < 100 ms), stay safe and keep
learning from what it experiences.

**For whom.** Robotics students and teachers who want to compare search algorithms on the same maze, and developers of warehouse or delivery robots
and planetary-rover style navigation, where routes change, ground is uneven and slip has to be detected.

**Why it matters.** The cheapest route on paper is not always the best one to drive. Seeing how each algorithm behaves (nodes expanded, replanning time,
route cost, safety) helps to choose the right one, and the risk-learning loop shows how a rover can avoid ground it has already found to be bad.

**AI techniques used and why.**
- **Search** (13 algorithms): uninformed (BFS, DFS, Uniform-Cost, Iterative Deepening, Bidirectional BFS) as references, informed (Greedy, A\*, Weighted A\*) for fast routes on a known map,
  **D\* Lite** to repair a plan instead of searching again when the map changes, local search (Hill Climbing, Simulated Annealing) to show where it fails, and the hybrid ARIA\*.
- **Constraint satisfaction (AC-3)**: removes dead-end cells before the search, so the search has less to do.
- **Reinforcement learning (Q-learning)**: learns a route by trial and error, without being given a map model, and re-learns when the route is blocked.
- **Fuzzy control** (Sugeno): smooth wall-centering in the rover firmware, without a precise model of the robot.

**Data and environment.** There is no external dataset. Everything comes from our own simulator (`sim/`, `ai/mazes.py`): a physics model, sonars and a rendered camera image.
Mazes are generated from a seed, in 6 types (perfect, braided, open field, weighted terrain, heuristic trap, rooms and doors; section 5) and 3 sizes:
small (7 rooms per side), medium (10) and large (13), which gives a grid of 2n+1 cells per side (15, 21 and 27).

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
Your browser opens **http://localhost:8000**, a landing page (a scroll-driven 3D story of the project). Click **Launch simulator**
to open the simulator itself at **http://localhost:8000/app**. Stop with Ctrl+C.
Options: `--maze trap --size large --seed 42 --port 8000 --no-browser`.

## 3. Using the interface

(All of this is in the simulator at `/app`.)

**Left panel**
1. **Arena**: choose the maze type and size, optionally a seed (same seed = same maze, good for fair comparisons), then *Generate arena*.
2. **AI mode**
   - **Plan**: the camera sees the whole maze; the chosen algorithm plans the route; the plan is repaired when obstacles appear.
   - **Explore**: the maze is **unknown**. The camera only gives the rover's position (like GPS). The rover maps walls with its sonars (amber walls; dark tiles = unseen) and replans each time it finds a wall on its route.
   - **Q-learning**: a reinforcement-learning agent learns the maze by trial and error, then the rover drives the learned policy (arrows; colour = learned value). If the route gets blocked, it keeps learning from where it is.
3. **Search algorithm**: any of the 13 (grouped Uninformed / Informed / Dynamic / Hybrid / Local).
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
- **Compare all algorithms**: runs all 13 on the current arena: nodes expanded, frontier (memory), path length, cost, optimal or not, **safety %**, time. Click a row to replay that algorithm's search in 3D.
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
| Hybrid | ARIA\* (new, section 6b) | AC-3 pruning + incremental D\* Lite (with cost repair) or A\*, chosen per map | yes |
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
- **Q-learning** (`results/C_qlearning.csv`, 25 medium mazes: 5 per type for perfect, braided, weighted, rooms and open) learned the optimal policy in **24 of 25 mazes**, after 50 to 250 episodes (mean about 102, median 100) and 0.06 to 0.39 s of training (mean 0.20 s). The one failure is a weighted-terrain maze (seed 3000), which did not converge: there the cheapest path is not the shortest, so weighted terrain is the hardest case.
- **Live Q-learning training** runs in a helper process (`ai/qtrain.py`), so it does not compete with the simulation and the web server for the Python GIL. It trains in chunks and keeps refining (bounded) until the greedy route's cost is within 1.001 of the Uniform-Cost optimum.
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

## 6b. Hybrid algorithm: ARIA\* (Adaptive Risk-aware Incremental A\*)

ARIA\* (`ai/aria.py`, algorithm #13, group *Hybrid*) is one planner built from four parts. It keeps one persistent state, diffs the map, the costs and the rover position by itself on every call,
and returns a path that is **optimal for the current grid and cost** (same cost as Uniform-Cost Search; this is tested, see below).

| Part | What it does | Weakness of another algorithm it covers |
|---|---|---|
| 1. Maze analysis | numpy: dead-end ratio (free cells with exactly 1 free neighbour), openness (cells with ≥ 3 free neighbours), share of cells AC-3 pruned | none: gives the switch its inputs (shown in the plan note) |
| 2. AC-3 pruning, incremental | dead cells count as walls. New walls propagate the same AC-3 rule locally from their neighbours; an opened cell, or a start inside a pruned cell, triggers a full AC-3 run and only the differences go to the search | plain A\* wastes work in dead ends; A\*+AC-3 re-prunes from scratch at every replan |
| 3. D\* Lite with `update_costs()` | when the cost of entering a cell changes (learned risk!), only the neighbours of that cell are repaired. If a new cost is below the heuristic's minimum cost, the search is rebuilt (keeps h admissible) | D\* Lite as used in `brain.py` rebuilt everything whenever risk changed any cost |
| 4. Adaptive switch | pruned share ≥ 18 % → forward A\* (larger g first among equal f, from scratch, route reused while it provably stays optimal); otherwise the pruned incremental D\* Lite. Re-evaluated only after 10 % of the free cells changed | A\* is best when little is left after pruning; repair is best when the map keeps changing |

Why the path stays optimal: AC-3 never removes a cell of a simple start→goal path, and a pruning computed for one start stays valid for a new start unless that start is itself pruned (then AC-3 re-runs).
Blocking cells keeps it valid, opening cells does not (full re-run). D\* Lite is exact for an admissible heuristic. The goal-ward tie-break is only used in the A\* mode: in D\* Lite the second key must stay ascending, otherwise an
under-consistent state can be left unexpanded, so it is not safe there (explained in a comment in the code).

**Tests** (`python tests/test_aria.py`, also pytest-compatible; 12 tests): one-shot cost equals the UCS cost on 192 random arenas (6 kinds, small and medium, with and without hazards, with random risk costs);
2,310 incremental replans after random changes (cells blocked, also on the current route; cells opened; costs raised and lowered, also below the minimum; start moved along the route, teleported, set to the goal, or walled in and reconnected) all equal a fresh UCS, including "no path" cases;
the incremental AC-3 equals a full AC-3 run; repairing costs expands 0.80× the nodes of a rebuild.

**Measured** (`python benchmark_aria.py`, about 30 s, results in `results/E*`; 20 seeds × medium+large for E1, 8 seeds × medium+large for E2/E3, 30 events per dynamic run):

*E1, known map, one shot* (mean nodes expanded; ARIA\* ran in A\* mode because nothing changes afterwards). **Optimal in 240 of 240 runs** (so were A\*, A\*+AC-3 and D\* Lite).

| Maze | A\* | A\*+AC-3 | D\* Lite | ARIA\* |
|---|---|---|---|---|
| Perfect | 142.4 | 116.4 | 232.5 | **116.4** |
| Braided | 108.3 | 105.5 | 182.6 | **105.5** |
| Open field | 84.8 | 82.1 | 214.1 | **82.1** |
| Weighted terrain | 135.9 | 134.7 | 193.8 | **134.7** |
| Heuristic trap | 298.7 | 298.2 | **176.6** | 298.2 |
| Rooms and doors | 101.4 | 100.7 | 167.6 | **100.7** |

On a known map ARIA\* is just A\*+AC-3: 0.2 to 18 % fewer nodes than A\*, but about 3× the time of plain A\* (1.0 to 1.7 ms against 0.31 to 0.94 ms), because the pruning costs more than it saves on these small grids. In the trap maze D\* Lite expands fewer nodes.

*E2, dynamic* (obstacles appear on the route and disappear again, learned risk raises the cost of route cells; mean total nodes expanded per run, 2,650 replans plus 96 initial plans, all paths optimal):

| Maze | A\* from scratch | D\* Lite (rebuild on cost change) | ARIA\* | Mode chosen |
|---|---|---|---|---|
| Perfect | 5,336 | 2,945 | **1,362** | A\* + AC-3 |
| Braided | 5,297 | 2,763 | **2,171** | D\* Lite |
| Open field | 4,583 | 1,591 | **1,263** | D\* Lite |
| Weighted terrain | 5,991 | 2,693 | **2,123** | D\* Lite |
| Heuristic trap | 5,495 | 1,528 | **1,014** | D\* Lite |
| Rooms and doors | 5,371 | 1,972 | **1,737** | D\* Lite |
| **All runs** | 513,171 | 215,881 | **154,695** | |

ARIA\* does 3.3× less work than A\* from scratch and 28 % less than the D\* Lite of `brain.py`. Always using the D\* mode would have been 160,304 nodes, always using the A\* mode 394,875.

**Honest limits.**
- **Wall-clock time is not better.** In Python, D\* Lite costs about 5 to 7× more time per expanded node than A\* (heap with tuple keys, dictionaries, diffing the map). Over all E2 runs: A\* from scratch 1.59 s, D\* Lite 3.29 s, ARIA\* 3.00 s. ARIA\* is faster than A\* only on perfect mazes (6.9 against 14.6 ms per run, because there it uses the A\* mode on a nearly empty pruned maze). All times are still a few ms per replan (target < 100 ms). The saving is in nodes expanded, the metric used everywhere else in this project.
- On a known map with no later changes ARIA\* gives no real advantage over A\*+AC-3 and costs more time than A\*.
- **The switch thresholds come from data, and the data did not support the first idea.** I expected "open map with few dead ends → A\*". Measured: the open field, the trap and the rooms maze are open, yet incremental repair expands 2 to 5× fewer nodes there. The dead-end ratio (leaf cells) and the openness did not separate the cases (open fields and perfect mazes both have about 5 % leaf cells). What separates them is the share of cells AC-3 removes: perfect mazes lose 21 to 77 % (mean 50 %), all other types at most 15 % (mean 0.5 to 7 %). The threshold 18 % lies between the two groups (16 mazes of every type, A\* mode wins in 15 of 16 perfect mazes and in none of the others). Dead-end ratio and openness are still computed, exposed and shown in the note. The threshold has only been tried on these six generators and two sizes; other map families may need other values.
- In *Explore* mode the unknown map looks open at first, so ARIA\* starts in the D\* mode; the first run of the smoke test showed ARIA\* needing 868 nodes against 6,659 for D\* Lite on the same arena (one run, not a benchmark).

**Novelty (honest).** None of the parts is new: D\* Lite (Koenig & Likhachev, 2002), AC-3 (Mackworth, 1977), larger-g tie-breaking in A\*, and repairing a search after edge-cost changes is standard D\* Lite, and Anytime D\* (Likhachev et al., 2005) is the closest related work.
What is new is the combination: CSP dead-end pruning that is maintained incrementally and fed to the incremental search as cell updates, using the standard cost repair for the experience-learned risk map in the rover loop (so learning a hazard no longer rebuilds the plan), and a switch between a from-scratch and an incremental search that is chosen from measured data. Say this in the report as an engineering combination with measured results, not as a new algorithm.

## 7. Measured system performance (simulation)

**Baselines used for comparison.** For dynamic replanning the baseline is **A\* from scratch** (a new search at every change), against D\* Lite and ARIA\* (section 6b, table E2).
For risk learning the baseline is **learning off** (section 6, table D). Uniform-Cost Search gives the optimal cost that every other path is checked against.
All numbers below and in sections 5 to 6b come from our own simulator (`results/*.csv`).

- Wi-Fi command latency: ≈ 10 ms (8 ms simulated + processing)
- **Replanning latency** (obstacle appears → new route at the rover): mean ≈ 73 ms, max 98 ms in tests (≤ 100 ms target)
- Vision: ≈ 6–12 ms per frame (ArUco pose error ≈ 0.02 cell, terrain classification 100 % correct in tests)
- Wall collisions in automated tests: 0 (arenas without hidden slick patches; with them, bumps happen only as a result of the patches, by design)

## 8. Architecture

```
 ┌──────────── laptop (ai/) ─────────────┐         UDP "Wi-Fi"        ┌──────── rover (sim/) ────────┐
 │ camera frame → vision.py (ArUco, map) │  cmd: pose + waypoint ───► │ rover.py firmware:           │
 │ brain.py: plan / explore / Q-learning │                            │  odometry + camera fusion    │
 │   search.py (13 algos), dstar_lite.py │ ◄── telemetry, sonar scans │  fuzzy.py controller         │
 │   qlearning.py                        │      emergency alerts      │  sonar safety stop           │
 └───────────────▲───────────────────────┘                            └──────────────┬───────────────┘
                 │ overhead camera image                                             │ wheel speeds
 ┌───────────────┴───────────────────────────────────────────────────────────────────▼───────────────┐
 │ world.py: arena, obstacles, physics (slip, mud, wall sliding), sonar ray casting, camera render   │
 └───────────────────────────────────────────────────────────────────────────────────────────────────┘
 server.py (Python standard library): landing page at / , simulator at /app, REST + live stream (SSE) + camera stream → web/ (three.js 3D UI)
```

The AI never reads the simulator's internal state. It only gets camera images, UDP telemetry
and sonar scans, the same information it would get from real hardware.

## 8b. Limitations and future work

**Limitations**
- ARIA\* expands far fewer nodes, but it is **not faster in wall-clock time** in Python: about 3.0 s in total against 1.6 s for A\* from scratch over all dynamic runs (each replan still takes only milliseconds).
- On a fixed, known map ARIA\* is no better than A\* + AC-3.
- The 18 % switch threshold (A\* mode or D\* Lite mode) was tuned only on our 6 maze types; other map families may need other values.
- Simulation only. Real hardware would need slip calibration (camera and encoder accuracy).
- The first hidden slick patch on a route is always driven onto before it is learned.
- Q-learning did not converge on 1 of 25 test mazes (a weighted-terrain maze, where the cheapest path is not the shortest).
- In Explore mode the rover can get boxed in by false sonar walls under heavy lag.

**Future work**
- Run on a real ESP32 rover with the overhead camera.
- A compiled (C/C++ or similar) D\* Lite core, so that fewer expanded nodes also means less time.
- Moving obstacles.

## 9. Files

```
run.bat              double-click on Windows: sets up everything and starts the demo
server.py            runs simulation + AI + web server (python server.py --no-hazards for arenas without hidden slick)
benchmark.py         report benchmarks A-C (CSV + charts in results/)
benchmark_risk.py    report benchmark D: safety weight sweep + learning from experience
benchmark_aria.py    report benchmark E: ARIA* vs A*, A*+AC-3, D* Lite (known map, dynamic, mode choice)
get_three.py         download three.js for offline use
LICENSE              MIT License
ai/search.py         the 13 search algorithms + AC-3 + metrics
ai/dstar_lite.py     D* Lite incremental planner
ai/aria.py           ARIA* hybrid planner (AC-3 pruning + D* Lite with cost repair + A*, adaptive switch)
ai/qlearning.py      tabular Q-learning agent
ai/qtrain.py         Q-learning training in a helper process (python -m ai.qtrain); refines until greedy cost <= 1.001 x UCS optimum
ai/mazes.py          the 6 maze/arena generators (+ descriptions)
ai/vision.py         ArUco pose + map/terrain classification from the camera image
ai/risk.py           static risk, slip + contact learning, risk-aware cost
ai/brain.py          the AI controller: plan / explore / Q-learning modes, path following
sim/world.py         physics, sensors, camera rendering
sim/rover.py         ESP32 firmware (UDP, odometry, sensor fusion, safety) + physics loop
sim/fuzzy.py         fuzzy wall-centering controller
sim/config.py        all parameters (noise, speeds, ports, latency)
web/                 landing.html, landing.css, landing.js (landing page at /), hero3d.js (landing 3D hero), theme.css (shared look)
                     index.html, style.css, app.js (simulator UI at /app), scene3d.js (three.js scene)
tests/smoke_test.py  automated end-to-end test of every mode (no browser needed)
tests/test_aria.py   ARIA* correctness: optimal vs Uniform-Cost on random arenas and after random changes (pytest or plain python)
tests/test_ports.py  exclusive UDP ports, two servers side by side, clear message when ports are taken
tests/test_web.py    landing page, /app and static assets are served
tests/test_qlearn.py Q-learning: policy quality, re-learning after a block, helper process equals in-process training, cancel, no orphan process
results/             benchmark output
```

## 9b. Running the tests

```
python tests/smoke_test.py     # end-to-end test of every mode, no browser needed (uses UDP ports 5205/5206)
python tests/test_aria.py      # ARIA* correctness
python tests/test_ports.py     # UDP port handling
python tests/test_web.py       # landing page + /app + assets
python tests/test_qlearn.py    # Q-learning and the training helper process
```
The four `test_*.py` files also work with `pytest tests/`.

## 10. Demo script for the presentation (about 8 min)
0. Open **http://localhost:8000**, scroll through the landing page, then click **Launch simulator** (http://localhost:8000/app).
1. **Trap, medium, seed 7, Plan, Greedy** → Start: the search wave rushes into the cup. Switch to **A\***, Reset, Start: optimal. Switch to **Hill Climbing**: it gets stuck in the cup.
2. **Compare all algorithms** on the same arena → table + chart; click rows to replay searches in 3D.
3. **Weighted terrain**: BFS vs Uniform-Cost. BFS drives through the mud (look at path *cost* and run time).
4. **Braided**: A\*, Start, then click boxes onto the route → replanning latency under 100 ms.
5. **Explore, perfect maze, seed 3**: A\* then D\* Lite (Reset between) → Run history shows total nodes expanded.
6. **Q-learning**: Train → learning curve + policy arrows → Start → block the route → it re-learns.
7. **ARIA\* (hybrid)**: Braided or Rooms arena, seed 3, Plan, ARIA\*: the purple cells are what AC-3 pruned. Click boxes onto the route, then move the safety weight slider (this changes costs: ARIA\* repairs instead of rebuilding). Run history shows the nodes expanded and the planning note says which mode ARIA\* chose. Then *Compare all algorithms*: ARIA\* has the same optimal cost as A\*.
8. **Risk & learning (the novelty)**: Braided or Open arena, seed 4, Plan, A\*, *Risk heatmap* on, *Reveal hidden slick* on. Start: the rover drives onto a patch, the live slip reading jumps, a magenta tile appears and the route bends around it.
   Press Reset and Start again: lap 2 avoids the patches (compare *Slick s* in Run history). Then raise the safety weight to 2 and show the route moving away from the walls, and run *Compare all algorithms* to show that BFS and Greedy ignore risk (lower *Safety*).

## 11. Troubleshooting
- **http://localhost:8000 shows the landing page, not the simulator**: that is intended. Click *Launch simulator* or open http://localhost:8000/app directly (use your port if you changed it).
- **Black 3D area / red box at top**: the browser could not load three.js. Connect to the internet or run `python get_three.py` once. If the red box names an error, the panels still work; send the message to the team member owning `scene3d.js` (or `hero3d.js` if the box is on the landing page).
- **`module 'cv2' has no attribute 'aruco'`**: `pip uninstall opencv-python` then `pip install opencv-contrib-python`.
- **`run.bat` closes immediately**: open a Command Prompt in this folder and run it there to read the message (usually Python is not on PATH).
- **"UDP port 5105 is already in use - is another Maze Rover window open?"**: a second copy is running (the rover and the AI talk over UDP ports 5105/5106, and the program refuses to share them, otherwise the rover would not move). Close the other window, or start the second one with its own ports: `python server.py --port 8001 --cmd-port 5205 --telem-port 5206`. `tests/smoke_test.py` already uses 5205/5206, so it can run while the demo is open. The same flags exist as the environment variables `MAZE_CMD_PORT` / `MAZE_TELEM_PORT`.
- **Port 8000 busy**: `python server.py --port 8080`.
- **Windows firewall pop-up**: allow Python on private networks (everything runs on 127.0.0.1).
- **Check everything works without a browser**: `python tests/smoke_test.py`.

## Team contributions

| Member | Student ID | Contribution |
|---|---|---|
| Rehan Ahmed | 553327 | ARIA\* hybrid planner and D\* Lite (ai/aria.py, ai/dstar_lite.py), risk-aware planning and learning from experience (ai/risk.py), AI control loop and ArUco vision (ai/brain.py, ai/vision.py), server and system architecture, benchmarks D-E |
| M Hassan | 540896 | Classic search algorithms and metrics: BFS, DFS, Uniform-Cost, Iterative Deepening, Bidirectional BFS, Greedy, A\*, Weighted A\*, A\* + AC-3, Hill Climbing, Simulated Annealing (ai/search.py), maze generator with 6 maze types (ai/mazes.py), benchmarks A-C and charts (benchmark.py) |
| M Abdullah Cheema | 551210 | Simulator: world, rover physics, sonar and UDP link (sim/), fuzzy wall-centering controller (sim/fuzzy.py), Q-learning agent (ai/qlearning.py, ai/qtrain.py), 3D web UI and landing page (web/), tests (tests/) |

Every member understands the complete project.

## References and acknowledgements

**Papers**
- Hart, P. E., Nilsson, N. J., Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths (A\*). IEEE Trans. Systems Science and Cybernetics. doi:10.1109/TSSC.1968.300136
- Koenig, S., Likhachev, M. (2002). D\* Lite. Proc. AAAI-02, pp. 476-483.
- Mackworth, A. K. (1977). Consistency in networks of relations (AC-3). Artificial Intelligence 8(1). doi:10.1016/0004-3702(77)90007-8
- Watkins, C. J. C. H., Dayan, P. (1992). Q-learning. Machine Learning 8. doi:10.1007/BF00992698
- Likhachev, M., Ferguson, D., Gordon, G., Stentz, A., Thrun, S. (2005). Anytime Dynamic A\*. Proc. ICAPS, pp. 262-271.
- Maimone, M., Cheng, Y., Matthies, L. (2007). Two years of visual odometry on the Mars Exploration Rovers. Journal of Field Robotics. doi:10.1002/rob.20184
- Garrido-Jurado, S., Munoz-Salinas, R., Madrid-Cuevas, F. J., Marin-Jimenez, M. J. (2014). Automatic generation and detection of highly reliable fiducial markers under occlusion (ArUco). Pattern Recognition. doi:10.1016/j.patcog.2014.01.005
- Wurman, P. R., D'Andrea, R., Mountz, M. (2008). Coordinating hundreds of cooperative, autonomous vehicles in warehouses. AI Magazine 29(1). doi:10.1609/aimag.v29i1.2082
- Inspiration for the safety-weight and heatmap idea: the NAVIRO project (github.com/kabishS/naviro). Our code is independent.

**Libraries (used as-is, not modified)**
- **three.js** r160 (MIT License), used for the 3D views. `get_three.py` downloads `three.module.js` from `https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js` into `web/vendor/`; the page falls back to the same CDN URL if the file is missing.
- **OpenCV / opencv-contrib-python** (Apache License 2.0): ArUco detection and image processing.
- **NumPy** (BSD 3-Clause License).
- **Matplotlib** (Matplotlib License, BSD-style): benchmark charts.
- No other third-party code, fonts or images are used: the web pages use the system font stack, the icons and noise textures are inline SVG, and the charts in `results/` are made by our own benchmark scripts.

**Our own contribution.** The simulator, all planners (including ARIA\*), risk learning, the web UI and the benchmarks were written by the team. The libraries above were used as-is.

## License

MIT License, see [LICENSE](LICENSE).
