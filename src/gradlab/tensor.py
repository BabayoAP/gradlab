"""Reverse-mode automatic differentiation on NumPy arrays.

A ``Tensor`` wraps an ``np.ndarray`` and remembers how it was made. Calling
``backward()`` on a scalar result walks that record in reverse topological
order and fills ``.grad`` on every tensor that needs one.

Broadcasting is supported: when an op broadcasts an input to a larger shape,
the gradient flowing back is summed over the broadcast axes (``_unbroadcast``).
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

ArrayLike = "Tensor | np.ndarray | float | int | Sequence"

_grad_enabled = True


class no_grad:
    """Context manager that turns off graph building (for evaluation)."""

    def __enter__(self) -> None:
        global _grad_enabled
        self._prev = _grad_enabled
        _grad_enabled = False

    def __exit__(self, *exc: object) -> None:
        global _grad_enabled
        _grad_enabled = self._prev


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape``, undoing NumPy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _as_array(x: object) -> np.ndarray:
    if isinstance(x, Tensor):
        return x.data
    return np.asarray(x, dtype=np.float64)


class Tensor:
    """An n-dimensional array that records the operations applied to it."""

    __array_priority__ = 100  # make ndarray @ Tensor defer to Tensor.__rmatmul__

    def __init__(
        self,
        data: object,
        requires_grad: bool = False,
        _parents: Iterable["Tensor"] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._backward: Callable[[], None] = lambda: None
        self._parents = tuple(_parents) if _grad_enabled else ()
        self._op = _op

    # ------------------------------------------------------------------ basics
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    def item(self) -> float:
        return float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data.copy()

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy())

    def zero_grad(self) -> None:
        self.grad = None

    def __repr__(self) -> str:
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{flag})"

    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------ graph helper
    @staticmethod
    def _wrap(x: object) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data: np.ndarray, parents: Sequence["Tensor"], op: str) -> "Tensor":
        needs = _grad_enabled and any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=needs, _parents=parents if needs else (), _op=op)

    def _accumulate(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g = _unbroadcast(g, self.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    # ------------------------------------------------------------- arithmetic
    def __add__(self, other: object) -> "Tensor":
        other = self._wrap(other)
        out = self._make(self.data + other.data, (self, other), "add")

        def _backward() -> None:
            self._accumulate(out.grad)
            other._accumulate(out.grad)

        out._backward = _backward
        return out

    __radd__ = __add__

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: object) -> "Tensor":
        return self + (-self._wrap(other))

    def __rsub__(self, other: object) -> "Tensor":
        return self._wrap(other) + (-self)

    def __mul__(self, other: object) -> "Tensor":
        other = self._wrap(other)
        out = self._make(self.data * other.data, (self, other), "mul")

        def _backward() -> None:
            self._accumulate(out.grad * other.data)
            other._accumulate(out.grad * self.data)

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> "Tensor":
        return self * self._wrap(other) ** -1.0

    def __rtruediv__(self, other: object) -> "Tensor":
        return self._wrap(other) * self**-1.0

    def __pow__(self, exponent: float) -> "Tensor":
        if isinstance(exponent, Tensor):
            raise TypeError("only constant exponents are supported; use exp/log for x**y")
        p = float(exponent)
        out = self._make(self.data**p, (self,), f"pow{p:g}")

        def _backward() -> None:
            self._accumulate(out.grad * p * self.data ** (p - 1.0))

        out._backward = _backward
        return out

    def __matmul__(self, other: object) -> "Tensor":
        other = self._wrap(other)
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul supports 2-D tensors only")
        out = self._make(self.data @ other.data, (self, other), "matmul")

        def _backward() -> None:
            self._accumulate(out.grad @ other.data.T)
            other._accumulate(self.data.T @ out.grad)

        out._backward = _backward
        return out

    def __rmatmul__(self, other: object) -> "Tensor":
        return self._wrap(other) @ self

    # -------------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted(a % self.ndim for a in axes):
                    g = np.expand_dims(g, ax)
            self._accumulate(np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            n = self.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            n = int(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        m = self.data.max(axis=axis, keepdims=True)
        out = self._make(np.asarray(self.data.max(axis=axis, keepdims=keepdims)), (self,), "max")

        def _backward() -> None:
            mask = (self.data == m).astype(np.float64)
            mask /= mask.sum(axis=axis, keepdims=True)  # split ties evenly
            g = out.grad if keepdims or axis is None else np.expand_dims(out.grad, axis)
            self._accumulate(mask * g)

        out._backward = _backward
        return out

    # ------------------------------------------------------------ elementwise
    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        out = self._make(e, (self,), "exp")

        def _backward() -> None:
            self._accumulate(out.grad * e)

        out._backward = _backward
        return out

    def log(self) -> "Tensor":
        out = self._make(np.log(self.data), (self,), "log")

        def _backward() -> None:
            self._accumulate(out.grad / self.data)

        out._backward = _backward
        return out

    def relu(self) -> "Tensor":
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            self._accumulate(out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def _backward() -> None:
            self._accumulate(out.grad * (1.0 - t**2))

        out._backward = _backward
        return out

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        out = self._make(s, (self,), "sigmoid")

        def _backward() -> None:
            self._accumulate(out.grad * s * (1.0 - s))

        out._backward = _backward
        return out

    def softplus(self) -> "Tensor":
        """log(1 + exp(x)), computed without overflow."""
        out = self._make(np.logaddexp(0.0, self.data), (self,), "softplus")

        def _backward() -> None:
            self._accumulate(out.grad / (1.0 + np.exp(-np.clip(self.data, -500, 500))))

        out._backward = _backward
        return out

    def abs(self) -> "Tensor":
        out = self._make(np.abs(self.data), (self,), "abs")

        def _backward() -> None:
            self._accumulate(out.grad * np.sign(self.data))

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ shape
    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._make(self.data.reshape(shape), (self,), "reshape")

        def _backward() -> None:
            self._accumulate(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    @property
    def T(self) -> "Tensor":
        out = self._make(self.data.T, (self,), "T")

        def _backward() -> None:
            self._accumulate(out.grad.T)

        out._backward = _backward
        return out

    def __getitem__(self, idx: object) -> "Tensor":
        out = self._make(self.data[idx], (self,), "getitem")

        def _backward() -> None:
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)
            self._accumulate(g)

        out._backward = _backward
        return out

    # --------------------------------------------------------------- backward
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Backpropagate from this tensor through the graph that produced it."""
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be given for a non-scalar tensor")
            grad = np.ones_like(self.data)

        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative DFS so deep graphs don't hit the recursion limit
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))

        self.grad = np.asarray(grad, dtype=np.float64) + (0.0 if self.grad is None else self.grad)
        for node in reversed(order):
            if node.grad is not None:
                node._backward()


def tensor(data: object, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def logsumexp(x: Tensor, axis: int = -1, keepdims: bool = False) -> Tensor:
    """Numerically stable log(sum(exp(x))) along ``axis``."""
    shift = Tensor(x.data.max(axis=axis, keepdims=True))  # constant: no gradient needed
    out = (x - shift).exp().sum(axis=axis, keepdims=True).log() + shift
    if not keepdims:
        out = out.reshape(tuple(s for i, s in enumerate(out.shape) if i != axis % x.ndim))
    return out


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return (x - logsumexp(x, axis=axis, keepdims=True)).exp()


def concat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    tensors = [Tensor._wrap(t) for t in tensors]
    data = np.concatenate([t.data for t in tensors], axis=axis)
    needs = _grad_enabled and any(t.requires_grad for t in tensors)
    out = Tensor(data, requires_grad=needs, _parents=tensors if needs else (), _op="concat")
    bounds = np.cumsum([0] + [t.shape[axis] for t in tensors])

    def _backward() -> None:
        for t, lo, hi in zip(tensors, bounds[:-1], bounds[1:]):
            sl = [slice(None)] * data.ndim
            sl[axis] = slice(lo, hi)
            t._accumulate(out.grad[tuple(sl)])

    out._backward = _backward
    return out


# ---------------------------------------------------------------- convolution
def _windows(x: np.ndarray, kh: int, kw: int, stride: int) -> np.ndarray:
    """View of every (kh, kw) window: shape (N, C, H_out, W_out, kh, kw). No copy."""
    n, c, h, w = x.shape
    ho, wo = (h - kh) // stride + 1, (w - kw) // stride + 1
    sn, sc, sh, sw = x.strides
    return np.lib.stride_tricks.as_strided(
        x, shape=(n, c, ho, wo, kh, kw), strides=(sn, sc, sh * stride, sw * stride, sh, sw), writeable=False
    )


def conv2d(x: Tensor, weight: Tensor, bias: Tensor | None = None, stride: int = 1, padding: int = 0) -> Tensor:
    """2-D convolution (cross-correlation, like PyTorch) via im2col.

    x: (N, C, H, W). weight: (F, C, kh, kw). bias: (F,). Returns (N, F, H_out, W_out).
    Every window is unrolled into a row so the whole layer is one matrix multiply.
    """
    f, c, kh, kw = weight.shape
    xp = np.pad(x.data, ((0, 0), (0, 0), (padding, padding), (padding, padding))) if padding else x.data
    win = _windows(xp, kh, kw, stride)
    n, _, ho, wo, _, _ = win.shape
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * kh * kw)
    wmat = weight.data.reshape(f, -1)
    out_data = (cols @ wmat.T).reshape(n, ho, wo, f).transpose(0, 3, 1, 2)
    parents = (x, weight) if bias is None else (x, weight, bias)
    if bias is not None:
        out_data = out_data + bias.data.reshape(1, f, 1, 1)
    needs = _grad_enabled and any(p.requires_grad for p in parents)
    out = Tensor(out_data, requires_grad=needs, _parents=parents if needs else (), _op="conv2d")

    def _backward() -> None:
        d = out.grad.transpose(0, 2, 3, 1).reshape(-1, f)  # (N*Ho*Wo, F)
        weight._accumulate((d.T @ cols).reshape(weight.shape))
        if bias is not None:
            bias._accumulate(d.sum(axis=0))
        if x.requires_grad:
            dcols = (d @ wmat).reshape(n, ho, wo, c, kh, kw)
            dxp = np.zeros_like(xp)
            for i in range(kh):  # scatter each kernel offset back to the pixels it read
                for j in range(kw):
                    dxp[:, :, i : i + stride * ho : stride, j : j + stride * wo : stride] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
            x._accumulate(dxp[:, :, padding : padding + x.shape[2], padding : padding + x.shape[3]] if padding else dxp)

    out._backward = _backward
    return out


def max_pool2d(x: Tensor, kernel: int = 2, stride: int | None = None) -> Tensor:
    """Max over each (kernel, kernel) window. The gradient goes to the max pixel."""
    stride = stride or kernel
    win = _windows(x.data, kernel, kernel, stride)
    n, c, ho, wo, _, _ = win.shape
    flat = win.reshape(n, c, ho, wo, kernel * kernel)
    arg = flat.argmax(axis=-1)
    out = x._make(np.take_along_axis(flat, arg[..., None], axis=-1)[..., 0], (x,), "maxpool")

    def _backward() -> None:
        dx = np.zeros_like(x.data)
        for k in range(kernel * kernel):
            i, j = divmod(k, kernel)
            hit = (arg == k) * out.grad
            dx[:, :, i : i + stride * ho : stride, j : j + stride * wo : stride] += hit
        x._accumulate(dx)

    out._backward = _backward
    return out
