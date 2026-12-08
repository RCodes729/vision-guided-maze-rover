"""Tabular Q-learning agent (reinforcement learning).

The agent learns to drive through the maze by trial and error in a fast
grid "digital twin" of the arena, then the physical (simulated) rover drives
the learned greedy policy.

  State   : the cell (row, col) the rover is in
  Actions : 0 = North, 1 = East, 2 = South, 3 = West
  Reward  : -terrain cost per move, -5 for bumping into a wall (rover stays),
            +100 for reaching the goal (episode ends)
  Update  : Q(s,a) += alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
  Policy  : epsilon-greedy while training, epsilon decays from 1.0 to 0.02
"""
import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


class QLearner:
    def __init__(self, grid, cost, start, goal, alpha=0.4, gamma=0.97, seed=0):
        self.grid, self.cost, self.start, self.goal = grid, cost, start, goal
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)
        H, W = grid.shape
        self.Q = np.zeros((H, W, 4), np.float64)
        # transition + reward tables (deterministic environment)
        self.next = np.zeros((H, W, 4, 2), np.int32)
        self.reward = np.zeros((H, W, 4))
        for r in range(H):
            for c in range(W):
                for a, (dr, dc) in enumerate(MOVES):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0:
                        self.next[r, c, a] = (nr, nc)
                        self.reward[r, c, a] = 100.0 if (nr, nc) == goal else -float(cost[nr, nc])
                    else:
                        self.next[r, c, a] = (r, c)
                        self.reward[r, c, a] = -5.0
        self.n_free = int((grid == 0).sum())
        self.max_steps = 6 * self.n_free
        self.episode = 0
        self.history = []            # per episode: (steps, total_reward, reached)
        self.epsilon = 1.0

    def train(self, episodes, eps_start=1.0, eps_end=0.02, phase_total=None, phase_done=0):
        """Run `episodes` more episodes. Epsilon decays linearly from eps_start
        to eps_end over the first 70 % of a training phase of `phase_total`
        episodes, of which `phase_done` are already done (chunked training).

        The inner loop works on plain Python lists and pre-drawn random numbers:
        it is ~4x faster than indexing numpy scalars one step at a time."""
        total = phase_total or episodes
        H, W = self.grid.shape
        Qs = self.Q.reshape(-1, 4).tolist()
        nxt = (self.next[..., 0] * W + self.next[..., 1]).reshape(-1, 4).tolist()
        rew = self.reward.reshape(-1, 4).tolist()
        goal = self.goal[0] * W + self.goal[1]
        s0 = self.start[0] * W + self.start[1]
        alpha, gamma, rng, max_steps = self.alpha, self.gamma, self.rng, self.max_steps
        for i in range(episodes):
            frac = (phase_done + i) / (0.7 * total)
            eps = self.epsilon = max(eps_end, eps_start * (1.0 - frac))
            u = rng.random((max_steps, 2)).tolist()
            s = s0
            ret, steps, reached = 0.0, 0, False
            while steps < max_steps:
                u1, u2 = u[steps]
                row = Qs[s]
                if u1 < eps:
                    a = int(u2 * 4)
                else:
                    m = max(row)
                    if row.count(m) == 1:
                        a = row.index(m)
                    else:
                        ties = [k for k in range(4) if row[k] == m]
                        a = ties[int(u2 * len(ties))]
                n = nxt[s][a]
                rw = rew[s][a]
                if n == goal:
                    row[a] += alpha * (rw - row[a])
                    ret += rw
                    steps += 1
                    reached = True
                    break
                row[a] += alpha * (rw + gamma * max(Qs[n]) - row[a])
                ret += rw
                steps += 1
                s = n
            self.episode += 1
            self.history.append((steps, round(ret, 1), reached))
        self.Q[:] = np.asarray(Qs, np.float64).reshape(H, W, 4)
        return self.history[-episodes:]

    def greedy_path(self):
        r, c = self.start
        path = [(r, c)]
        seen = {(r, c)}
        for _ in range(self.max_steps):
            if (r, c) == self.goal:
                return path, True
            a = int(np.argmax(self.Q[r, c]))
            nr, nc = (int(v) for v in self.next[r, c, a])
            if (nr, nc) in seen:          # policy loops / bumps -> not converged yet
                return path, False
            r, c = nr, nc
            seen.add((r, c))
            path.append((r, c))
        return path, (r, c) == self.goal

    def policy_view(self):
        """For the 3D view: best action and value per free cell."""
        V = self.Q.max(axis=2)
        A = self.Q.argmax(axis=2)
        visited = np.abs(self.Q).sum(axis=2) > 0
        cells = []
        for r in range(self.grid.shape[0]):
            for c in range(self.grid.shape[1]):
                if self.grid[r, c] == 0 and visited[r, c]:
                    cells.append([r, c, int(A[r, c]), round(float(V[r, c]), 1)])
        return cells
