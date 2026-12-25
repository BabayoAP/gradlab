"""A small training loop and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .data import batches
from .nn import Module
from .optim import Optimizer
from .tensor import Tensor, no_grad

LossFn = Callable[[Tensor, np.ndarray], Tensor]


class Schedule(Protocol):
    def step(self) -> None: ...


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_metric: list[float] = field(default_factory=list)

    @property
    def best_epoch(self) -> int:
        series = self.val_loss or self.train_loss
        return int(np.argmin(series))


def accuracy(model: Module, X: np.ndarray, y: np.ndarray) -> float:
    return float((predict_classes(model, X) == y).mean())


def predict_classes(model: Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with no_grad():
        logits = model(Tensor(X)).data
    model.train()
    return logits.argmax(axis=1) if logits.shape[1] > 1 else (logits[:, 0] > 0).astype(np.int64)


def evaluate_loss(model: Module, loss_fn: LossFn, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with no_grad():
        loss = loss_fn(model(Tensor(X)), y).item()
    model.train()
    return loss


def fit(
    model: Module,
    loss_fn: LossFn,
    opt: Optimizer,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 100,
    batch_size: int = 64,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    metric: Callable[[Module, np.ndarray, np.ndarray], float] | None = None,
    schedule: Schedule | None = None,
    clip_norm: float | None = None,
    patience: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> History:
    """Mini-batch training with optional validation, clipping and early stopping.

    With ``patience`` set, training stops once validation loss has not improved
    for that many epochs, and the best weights are restored.
    """
    rng = np.random.default_rng(seed)
    hist = History()
    best_state, best_loss, since_best = None, np.inf, 0
    for epoch in range(epochs):
        total, count = 0.0, 0
        for xb, yb in batches(X, y, batch_size, rng=rng):
            opt.zero_grad()
            loss = loss_fn(model(Tensor(xb)), yb)
            loss.backward()
            if clip_norm is not None:
                clip_grad_norm(opt.params, clip_norm)
            if schedule is not None:
                schedule.step()
            opt.step()
            total += loss.item() * len(xb)
            count += len(xb)
        hist.train_loss.append(total / count)
        if val is not None:
            vl = evaluate_loss(model, loss_fn, *val)
            hist.val_loss.append(vl)
            if metric is not None:
                hist.val_metric.append(metric(model, *val))
            if patience is not None:
                if vl < best_loss - 1e-9:
                    best_loss, since_best, best_state = vl, 0, model.state_dict()
                else:
                    since_best += 1
                    if since_best >= patience:
                        break
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            msg = f"epoch {epoch:4d}  train {hist.train_loss[-1]:.4f}"
            if hist.val_loss:
                msg += f"  val {hist.val_loss[-1]:.4f}"
            if hist.val_metric:
                msg += f"  metric {hist.val_metric[-1]:.3f}"
            print(msg)
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def clip_grad_norm(params: list, max_norm: float) -> float:
    """Scale all gradients so their combined L2 norm is at most ``max_norm``."""
    grads = [p.grad for p in params if p.grad is not None]
    norm = float(np.sqrt(sum((g * g).sum() for g in grads)))
    if norm > max_norm:
        for p in params:
            if p.grad is not None:
                p.grad *= max_norm / (norm + 1e-12)
    return norm
