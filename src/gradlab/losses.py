"""Loss functions. Each takes tensors and returns a scalar tensor.

Any function you write out of Tensor operations is a valid loss too: the
autograd engine differentiates it for you. See ``examples/custom_cost.py``.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor, logsumexp


def mse(pred: Tensor, target: object) -> Tensor:
    return ((pred - target) ** 2).mean()


def mae(pred: Tensor, target: object) -> Tensor:
    return (pred - target).abs().mean()


def huber(pred: Tensor, target: object, delta: float = 1.0) -> Tensor:
    """Quadratic near zero, linear beyond ``delta``. Robust to outliers."""
    err = (pred - target).abs()
    inside = (err.data <= delta).astype(np.float64)  # which branch each element is on
    quadratic = 0.5 * err**2
    linear = delta * err - 0.5 * delta**2
    return (quadratic * inside + linear * (1.0 - inside)).mean()


def cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """Softmax cross-entropy. ``logits``: (N, C). ``labels``: (N,) ints."""
    labels = np.asarray(labels, dtype=np.int64)
    n = logits.shape[0]
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    picked = log_probs[np.arange(n), labels]
    return -picked.mean()


def binary_cross_entropy_with_logits(logits: Tensor, targets: object) -> Tensor:
    """Stable BCE written as softplus(z) - z*y, so its gradient is sigmoid(z) - y."""
    y = np.asarray(targets, dtype=np.float64).reshape(logits.shape)
    return (logits.softplus() - logits * y).mean()


def l2_penalty(params: list[Tensor], weight: float) -> Tensor:
    total: Tensor | float = 0.0
    for p in params:
        total = total + (p**2).sum()
    return total * weight  # type: ignore[return-value]
