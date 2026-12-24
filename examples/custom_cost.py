"""Train a controller from a cost function you write yourself.

No labels and no built-in loss: a point mass starts somewhere random, a neural
network chooses an acceleration at every step, and the cost says what "good"
means (end near the goal, stay out of a no-go circle, don't waste effort).
gradlab differentiates the whole 20-step rollout end to end.

This is the same idea as a SimView goal: the scenario is yours, the cost is
yours, and the library only supplies the gradient.

    python examples/custom_cost.py
"""

import numpy as np

from gradlab import Tensor, concat, nn, optim

GOAL = np.array([[1.0, 1.0]])
OBSTACLE, RADIUS = np.array([[0.0, 0.0]]), 0.35
STEPS, DT = 20, 0.1
rng = np.random.default_rng(0)

policy = nn.mlp([4, 32, 32, 2], activation="tanh", seed=0)  # (pos, vel) -> accel
opt = optim.Adam(policy.parameters(), lr=0.01)



def rollout(start: np.ndarray):
    pos, vel = Tensor(start), Tensor(np.zeros_like(start))
    effort, danger = 0.0, 0.0
    for _ in range(STEPS):

        accel = policy(concat([pos, vel], axis=1)).tanh() * 2.0
        vel = vel + accel * DT
        pos = pos + vel * DT
        effort = effort + (accel**2).sum(axis=1).mean()
        d2 = ((pos - OBSTACLE) ** 2).sum(axis=1)
        danger = danger + (RADIUS**2 - d2).relu().mean()  # only counts inside the circle
    return pos, vel, effort, danger



def cost(start: np.ndarray) -> Tensor:
    pos, vel, effort, danger = rollout(start)
    miss = ((pos - GOAL) ** 2).sum(axis=1).mean()
    stop = (vel**2).sum(axis=1).mean()
    return miss + 0.1 * stop + 0.001 * effort + 20.0 * danger



def starts(n: int) -> np.ndarray:
    return rng.uniform(-1.0, -0.5, size=(n, 2))

test = starts(256)
print(f"before training: cost {cost(test).item():.3f}")
for it in range(400):
    opt.zero_grad()
    c = cost(starts(64))
    c.backward()
    opt.step()
    if it % 100 == 0:
        print(f"iter {it:3d}  cost {c.item():.3f}")
pos, _, _, danger = rollout(test)
miss = np.sqrt(((pos.data - GOAL) ** 2).sum(axis=1))
print(f"after training:  cost {cost(test).item():.3f}, median distance to goal {np.median(miss):.3f}, "
      f"obstacle penalty {danger.item():.4f}")
