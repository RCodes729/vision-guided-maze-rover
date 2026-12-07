"""D* Lite (Koenig & Likhachev, 2002) on a 4-connected grid with terrain costs.

Why it matters for the rover: when the rover discovers a new wall or an
obstacle appears, A* must search again from scratch, while D* Lite only
repairs the part of its previous search that the change affected. In the
"explore unknown maze" mode this cuts the total work dramatically.

The search runs BACKWARDS from the goal, so g(s) = cost-to-goal and the
rover can move (the start changes) without invalidating anything; the
key modifier km keeps the priority queue consistent as the start moves.
"""
import heapq

INF = float("inf")
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


class DStarLite:
    def __init__(self, grid, cost, start, goal):
        self.grid = grid.copy()          # the planner's BELIEF of the map
        self.cost = cost
        self.h_min = float(cost.min())
        self.start = start
        self.goal = goal
        self.last = start
        self.km = 0.0
        self.g = {}
        self.rhs = {goal: 0.0}
        self.U = []                      # heap of (k1, k2, cell)
        self.in_U = {}                   # cell -> key currently valid
        self._push(goal, self._key(goal))
        self.expanded = 0                # cumulative over all replans
        self.max_queue = 1
        self.reinserts = 0
        self.order = []                  # cells expanded in the last compute()

    # ---------------------------------------------------------- basics
    def h(self, a, b):
        return (abs(a[0] - b[0]) + abs(a[1] - b[1])) * self.h_min

    def _g(self, s):
        return self.g.get(s, INF)

    def _rhs(self, s):
        return self.rhs.get(s, INF)

    def _key(self, s):
        m = min(self._g(s), self._rhs(s))
        return (m + self.h(self.start, s) + self.km, m)

    def _push(self, s, k):
        self.in_U[s] = k
        heapq.heappush(self.U, (k[0], k[1], s))

    def _nbrs(self, s):
        r, c = s
        H, W = self.grid.shape
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                yield (nr, nc)

    def c(self, a, b):
        """Cost of moving a -> b (enter b)."""
        if self.grid[a] or self.grid[b]:
            return INF
        return float(self.cost[b])

    def _top_key(self):
        while self.U:
            k1, k2, s = self.U[0]
            if self.in_U.get(s) == (k1, k2):
                return (k1, k2)
            heapq.heappop(self.U)          # stale entry
        return (INF, INF)

    def _update_vertex(self, u):
        if u != self.goal:
            best = INF
            for s in self._nbrs(u):
                v = self.c(u, s) + self._g(s)
                if v < best:
                    best = v
            self.rhs[u] = best
        self.in_U.pop(u, None)
        if self._g(u) != self._rhs(u):
            self._push(u, self._key(u))

    # ---------------------------------------------------------- main loop
    def compute(self, max_expansions=2_000_000):
        self.order = []
        n = 0
        while (self._top_key() < self._key(self.start)) or (self._rhs(self.start) != self._g(self.start)):
            if not self.U or n > max_expansions:
                break
            self.max_queue = max(self.max_queue, len(self.in_U))
            k1, k2, u = heapq.heappop(self.U)
            if self.in_U.get(u) != (k1, k2):
                continue
            del self.in_U[u]
            k_new = self._key(u)
            if (k1, k2) < k_new:
                self._push(u, k_new)      # only a priority correction, not an expansion
                self.reinserts += 1
                continue
            n += 1
            self.expanded += 1
            self.order.append(u)
            if self._g(u) > self._rhs(u):
                self.g[u] = self._rhs(u)
                for p in self._nbrs(u):
                    self._update_vertex(p)
            else:
                self.g[u] = INF
                self._update_vertex(u)
                for p in self._nbrs(u):
                    self._update_vertex(p)
        return n

    # ---------------------------------------------------------- dynamics
    def move_start(self, new_start):
        if new_start == self.start:
            return
        self.km += self.h(self.last, new_start)
        self.last = new_start
        self.start = new_start

    def update_cells(self, changes):
        """changes: iterable of ((r, c), new_value) for cells whose blocked
        state changed. Call compute() afterwards."""
        changed = False
        for cell, val in changes:
            if self.grid[cell] == val:
                continue
            self.grid[cell] = val
            changed = True
            self._update_vertex(cell)
            for p in self._nbrs(cell):
                self._update_vertex(p)
        return changed

    def path(self, max_len=100000):
        if self._g(self.start) == INF and self._rhs(self.start) == INF:
            return []
        s = self.start
        out = [s]
        seen = {s}
        while s != self.goal and len(out) < max_len:
            best, best_v = None, INF
            for n in self._nbrs(s):
                v = self.c(s, n) + self._g(n)
                if v < best_v:
                    best, best_v = n, v
            if best is None or best_v == INF or best in seen:
                return []
            s = best
            seen.add(s)
            out.append(s)
        return out
