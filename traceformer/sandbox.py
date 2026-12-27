"""沙盒虚拟世界 —— 类人训练（可控沙盒里的虚拟世界）。

设计：小网格世界（agent / 目标 / 障碍 / 奖励），agent 只通过「感官」看局部、通过动作与环境交互：

- 感官：以 agent 为中心的 3×3 邻域 + 朝左/右/上/下的墙（像人一样只能看到附近）
- 内在动机：好奇（去没去过的地方）+ 外奖（吃到目标 +1）—— 类人探索
- 记忆：短期轨迹（L1，最近 k 步）+ 长期经验（Q 表）
- 学习：Q-learning（TD，epsilon-greedy 探索）
- 安全：动作/边界都在沙盒内（不可能影响真实世界）

用法::

    from traceformer.sandbox import SandboxWorld, SandboxAgent, run_training
    stats = run_training(episodes=300, seed=0)
    print(stats["final_success_rate"])
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

__all__ = ["SandboxWorld", "SandboxAgent", "run_training"]

ACTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))   # 上 下 左 右


class SandboxWorld:
    """3 个动作区（上/下/左/右）格子世界；目标 + 随机障碍。"""

    def __init__(self, size: int = 7, max_steps: int = 80, seed: int = 0,
                 n_obstacles: int = 6):
        self.size = int(size)
        self.max_steps = int(max_steps)
        self.rng = random.Random(seed)
        self.n_obstacles = int(n_obstacles)

    def reset(self):
        s = self.size
        cells = [(x, y) for x in range(s) for y in range(s)]
        self.agent = self.rng.choice(cells)
        self.goal = self.rng.choice([c for c in cells if c != self.agent])
        obs = set()
        while len(obs) < self.n_obstacles:
            c = self.rng.choice(cells)
            if c not in (self.agent, self.goal):
                obs.add(c)
        self.obstacles = obs
        self.step_count = 0
        self.visited = {self.agent}
        return self.observe()

    def observe(self):
        ax, ay = self.agent
        s = self.size
        # 3×3 邻域：0 空 / 1 障碍 / 2 目标 / 3 自己
        grid = []
        for dy in (-1, 0, 1):
            row = []
            for dx in (-1, 0, 1):
                x, y = ax + dx, ay + dy
                if not (0 <= x < s and 0 <= y < s):
                    row.append(1)
                elif (x, y) == self.agent:
                    row.append(3)
                elif (x, y) == self.goal:
                    row.append(2)
                elif (x, y) in self.obstacles:
                    row.append(1)
                else:
                    row.append(0)
            grid.append(tuple(row))
        # 相对位置（dx/dy 的符号）
        rel = (2 if self.goal[0] > ax else (0 if self.goal[0] < ax else 1),
               2 if self.goal[1] > ay else (0 if self.goal[1] < ay else 1))
        return (tuple(map(tuple, grid)), rel)

    def step(self, action: int):
        ax, ay = self.agent
        dx, dy = ACTIONS[action]
        nx, ny = ax + dx, ay + dy
        s = self.size
        if 0 <= nx < s and 0 <= ny < s and (nx, ny) not in self.obstacles:
            self.agent = (nx, ny)
        self.step_count += 1
        r = -0.01
        done = False
        if self.agent == self.goal:
            r = 1.0
            done = True
        elif self.agent not in self.visited:
            r += 0.02          # 好奇奖励：第一次去的地方
        self.visited.add(self.agent)
        if self.step_count >= self.max_steps:
            done = True
        return self.observe(), r, done


@dataclass
class AgentStats:
    episodes: int = 0
    success: int = 0
    avg_steps: float = 0.0
    history: list = field(default_factory=list)


class SandboxAgent:
    """Q-learning agent：短期记忆（L1 轨迹）+ 长期 Q 表。"""

    def __init__(self, n_actions: int = 4, alpha: float = 0.2, gamma: float = 0.95,
                 eps: float = 0.3, eps_min: float = 0.02, memory_len: int = 16):
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.eps_min = eps_min
        self.q: dict = {}
        self.short_memory: deque = deque(maxlen=memory_len)

    def _qv(self, state):
        if state not in self.q:
            self.q[state] = [0.0] * 4
        return self.q[state]

    def act(self, state, rng: random.Random) -> int:
        if rng.random() < self.eps:
            return rng.randrange(4)
        q = self._qv(state)
        return max(range(4), key=lambda a: q[a])

    def learn(self, s, a, r, s2, done: bool):
        q = self._qv(s)
        target = r if done else r + self.gamma * max(self._qv(s2))
        q[a] += self.alpha * (target - q[a])
        self.short_memory.append((s, a, r))


def run_training(episodes: int = 300, size: int = 7, max_steps: int = 80,
                 seed: int = 0) -> dict:
    """在沙盒里训练 agent（Q-learning），返回成功曲线。"""
    world = SandboxWorld(size=size, max_steps=max_steps, seed=seed)
    agent = SandboxAgent()
    rng = random.Random(seed + 1)
    hist = []
    steps_list = []
    for ep in range(episodes):
        obs = world.reset()
        done = False
        ep_steps = 0
        while not done:
            a = agent.act(obs, rng)
            obs2, r, done = world.step(a)
            agent.learn(obs, a, r, obs2, done)
            obs = obs2
            ep_steps += 1
        hist.append(ep_steps)
        steps_list.append(ep_steps)
        agent.eps = max(agent.eps_min, agent.eps * 0.995)

    # 成功率：末尾 30 局里，步数 < max_steps 的占比（进入目标）
    tail = hist[-min(30, len(hist)):]
    success = sum(1 for h in tail if h < max_steps) / max(1, len(tail))
    return {"episodes": episodes, "final_success_rate": round(success, 3),
            "avg_steps_last": round(sum(tail) / max(1, len(tail)), 1),
            "history": hist, "q_size": len(agent.q)}
