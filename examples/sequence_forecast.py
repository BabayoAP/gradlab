"""Forecast the next value of a noisy repeating signal with a GRU, against simple baselines.

The signal mixes a daily-style cycle and a slower one, like temperatures or
website traffic. A model is only worth it if it beats "same as last step" and
"same as one cycle ago", so both baselines are printed beside it.

    python examples/sequence_forecast.py
"""

import numpy as np

from gradlab import Tensor, losses, nn, no_grad, optim

rng = np.random.default_rng(0)
t = np.arange(3000)
series = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.15, t.size)
WINDOW, PERIOD = 48, 24
split = 2400  # train on the past, test on the future


def windows(lo, hi):
    idx = np.arange(lo + WINDOW, hi)
    X = np.stack([series[i - WINDOW : i] for i in idx])[..., None]
    return X, series[idx][:, None], idx


Xtr, ytr, _ = windows(0, split)
Xte, yte, idx_te = windows(split, len(series))

gru, head = nn.GRU(1, 24, rng=rng), nn.Linear(24, 1, rng=rng)
params = gru.parameters() + head.parameters()
opt = optim.Adam(params, lr=0.01)
for epoch in range(6):
    order = rng.permutation(len(Xtr))
    for start in range(0, len(order), 64):
        b = order[start : start + 64]
        opt.zero_grad()
        loss = losses.mse(head(gru(Tensor(Xtr[b]))[:, -1, :]), ytr[b])
        loss.backward()
        opt.step()
    print(f"epoch {epoch}  train mse {loss.item():.4f}")

with no_grad():
    pred = head(gru(Tensor(Xte))[:, -1, :]).data

rmse = lambda p: float(np.sqrt(np.mean((p - yte) ** 2)))
print(f"\ntest RMSE on the last {len(yte)} steps (noise floor 0.15):")
print(f"  same as last step     {rmse(series[idx_te - 1][:, None]):.3f}")
print(f"  same as one cycle ago {rmse(series[idx_te - PERIOD][:, None]):.3f}")
print(f"  GRU (24 units)        {rmse(pred):.3f}")
