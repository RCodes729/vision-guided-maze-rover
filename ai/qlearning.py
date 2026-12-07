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
        episodes, of which `phase_done` are already done (chunked training)."""
        total = phase_total or episodes
        Q, nxt, rew, rng = self.Q, self.next, self.reward, self.rng
        gr, gc = self.goal
        for i in range(episodes):
            frac = (phase_done + i) / (0.7 * total)
            self.epsilon = max(eps_end, eps_start * (1.0 - frac))
            r, c = self.start
            ret, steps, reached = 0.0, 0, False
            while steps < self.max_steps:
                if rng.random() < self.epsilon:
                    a = int(rng.integers(4))
                else:
                    q = Q[r, c]
                    a = int(rng.choice(np.flatnonzero(q == q.max())))
                nr, nc = nxt[r, c, a]
                rw = rew[r, c, a]
                done = (nr == gr and nc == gc)
                target = rw if done else rw + self.gamma * Q[nr, nc].max()
                Q[r, c, a] += self.alpha * (target - Q[r, c, a])
                ret += rw
                steps += 1
                r, c = nr, nc
                if done:
                    reached = True
                    break
            self.episode += 1
            self.history.append((steps, round(ret, 1), reached))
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
