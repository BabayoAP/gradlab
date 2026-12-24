"""Check autograd gradients against central finite differences."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .tensor import Tensor


def numerical_grad(f: Callable[[], Tensor], x: Tensor, eps: float = 1e-6) -> np.ndarray:
    g = np.zeros_like(x.data)
    it = np.nditer(x.data, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x.data[i]
        x.data[i] = old + eps
        hi = f().item()
        x.data[i] = old - eps
        lo = f().item()
        x.data[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def gradcheck(f: Callable[[], Tensor], inputs: list[Tensor], atol: float = 1e-5, rtol: float = 1e-4) -> bool:
    """Return True when analytic and numeric gradients agree for every input.

    ``f`` takes no arguments and closes over ``inputs``; it must return a scalar.
    """
    for x in inputs:
        x.grad = None
    f().backward()
    analytic = [x.grad.copy() if x.grad is not None else np.zeros_like(x.data) for x in inputs]
    for x, a in zip(inputs, analytic):
        n = numerical_grad(f, x)
        if not np.allclose(a, n, atol=atol, rtol=rtol):
            worst = float(np.max(np.abs(a - n)))
            raise AssertionError(f"gradient mismatch (max abs diff {worst:.2e})\nanalytic:\n{a}\nnumeric:\n{n}")
    return True
