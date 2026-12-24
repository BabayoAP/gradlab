"""Layers and models built on ``Tensor``."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .tensor import Tensor, conv2d, max_pool2d


class Parameter(Tensor):
    """A tensor the optimizer is allowed to change."""

    def __init__(self, data: object) -> None:
        super().__init__(data, requires_grad=True)


class Module:
    """Base class. Any attribute that is a Parameter or Module is tracked."""

    training = True

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        seen: set[int] = set()
        for p in self._walk():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        return params

    def _walk(self) -> Iterator[Parameter]:
        for value in vars(self).values():
            yield from _params_in(value)

    def modules(self) -> Iterator["Module"]:
        yield self
        for value in vars(self).values():
            if isinstance(value, Module):
                yield from value.modules()
            elif isinstance(value, (list, tuple)):
                for v in value:
                    if isinstance(v, Module):
                        yield from v.modules()

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def train(self, mode: bool = True) -> "Module":
        for m in self.modules():
            m.training = mode
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def num_parameters(self) -> int:
        return sum(p.size for p in self.parameters())

    def state_dict(self) -> dict[str, np.ndarray]:
        return {str(i): p.data.copy() for i, p in enumerate(self.parameters())}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(f"expected {len(params)} arrays, got {len(state)}")
        for i, p in enumerate(params):
            arr = np.asarray(state[str(i)], dtype=np.float64)
            if arr.shape != p.shape:
                raise ValueError(f"parameter {i}: shape {arr.shape} != {p.shape}")
            p.data = arr.copy()

    def save(self, path: str) -> None:
        np.savez(path, **self.state_dict())

    def load(self, path: str) -> None:
        with np.load(path) as f:
            self.load_state_dict({k: f[k] for k in f.files})

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


def _params_in(value: object) -> Iterator[Parameter]:
    if isinstance(value, Parameter):
        yield value
    elif isinstance(value, Module):
        yield from value._walk()
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _params_in(v)


class Linear(Module):
    """y = x W + b, with He (ReLU) or Xavier (tanh) style init."""

    def __init__(self, n_in: int, n_out: int, bias: bool = True, init: str = "he", rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        scale = np.sqrt(2.0 / n_in) if init == "he" else np.sqrt(1.0 / n_in)
        self.weight = Parameter(rng.normal(0.0, scale, size=(n_in, n_out)))
        self.bias = Parameter(np.zeros((1, n_out))) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight
        return y + self.bias if self.bias is not None else y

    def __repr__(self) -> str:
        n_in, n_out = self.weight.shape
        return f"Linear({n_in}, {n_out})"


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()

    def __repr__(self) -> str:
        return "ReLU()"


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()

    def __repr__(self) -> str:
        return "Tanh()"


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Dropout(Module):
    """Inverted dropout: active only while training."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p = p
        self.rng = rng or np.random.default_rng()

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * mask

    def __repr__(self) -> str:
        return f"Dropout({self.p})"


class Conv2d(Module):
    """2-D convolution over (N, C, H, W) inputs, He-initialised."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        fan_in = in_channels * kernel_size * kernel_size
        self.weight = Parameter(rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(out_channels, in_channels, kernel_size, kernel_size)))
        self.bias = Parameter(np.zeros(out_channels))
        self.stride, self.padding = stride, padding

    def forward(self, x: Tensor) -> Tensor:
        return conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)

    def __repr__(self) -> str:
        f, c, k, _ = self.weight.shape
        return f"Conv2d({c}, {f}, kernel_size={k}, stride={self.stride}, padding={self.padding})"


class MaxPool2d(Module):
    def __init__(self, kernel: int = 2, stride: int | None = None) -> None:
        self.kernel, self.stride = kernel, stride

    def forward(self, x: Tensor) -> Tensor:
        return max_pool2d(x, self.kernel, self.stride)

    def __repr__(self) -> str:
        return f"MaxPool2d({self.kernel})"


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], -1)

    def __repr__(self) -> str:
        return "Flatten()"


class LayerNorm(Module):
    """Normalise each row to zero mean and unit variance, then scale and shift."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.gamma = Parameter(np.ones((1, dim)))
        self.beta = Parameter(np.zeros((1, dim)))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mu = x.mean(axis=-1, keepdims=True)
        centered = x - mu
        var = (centered**2).mean(axis=-1, keepdims=True)
        return centered * (var + self.eps) ** -0.5 * self.gamma + self.beta

    def __repr__(self) -> str:
        return f"LayerNorm({self.gamma.shape[1]})"


class GRUCell(Module):
    """One step of a gated recurrent unit, built only from existing ops.

    z = sigmoid(x Wz + h Uz + bz)       how much to update
    r = sigmoid(x Wr + h Ur + br)       how much of the past to use
    n = tanh(x Wn + (r * h) Un + bn)    the candidate new state
    h' = (1 - z) * n + z * h
    No new derivative code was needed: autograd handles it.
    """

    def __init__(self, n_in: int, n_hidden: int, rng: np.random.Generator | None = None) -> None:
        rng = rng or np.random.default_rng()
        self.n_hidden = n_hidden
        self.x_z, self.x_r, self.x_n = (Linear(n_in, n_hidden, init="xavier", rng=rng) for _ in range(3))
        self.h_z, self.h_r, self.h_n = (Linear(n_hidden, n_hidden, bias=False, init="xavier", rng=rng) for _ in range(3))

    def forward(self, x: Tensor, h: Tensor | None = None) -> Tensor:  # type: ignore[override]
        if h is None:
            h = Tensor(np.zeros((x.shape[0], self.n_hidden)))
        z = (self.x_z(x) + self.h_z(h)).sigmoid()
        r = (self.x_r(x) + self.h_r(h)).sigmoid()
        n = (self.x_n(x) + self.h_n(r * h)).tanh()
        return (1.0 - z) * n + z * h

    def __call__(self, x: Tensor, h: Tensor | None = None) -> Tensor:  # type: ignore[override]
        return self.forward(x, h)

    def __repr__(self) -> str:
        return f"GRUCell({self.x_z.weight.shape[0]}, {self.n_hidden})"


class GRU(Module):
    """Run a GRUCell over a sequence (N, T, F) and return every hidden state (N, T, H)."""

    def __init__(self, n_in: int, n_hidden: int, rng: np.random.Generator | None = None) -> None:
        self.cell = GRUCell(n_in, n_hidden, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        from .tensor import concat

        h, outs = None, []
        for t in range(x.shape[1]):
            h = self.cell(x[:, t, :], h)
            outs.append(h.reshape(h.shape[0], 1, h.shape[1]))
        return concat(outs, axis=1)

    def __repr__(self) -> str:
        return f"GRU({self.cell.x_z.weight.shape[0]}, {self.cell.n_hidden})"


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def __repr__(self) -> str:
        inner = ",\n  ".join(repr(l) for l in self.layers)
        return f"Sequential(\n  {inner}\n)"


def mlp(sizes: list[int], activation: str = "relu", seed: int | None = None) -> Sequential:
    """Build a multilayer perceptron, e.g. ``mlp([2, 32, 32, 3])``."""
    rng = np.random.default_rng(seed)
    act = {"relu": ReLU, "tanh": Tanh, "sigmoid": Sigmoid}[activation]
    init = "he" if activation == "relu" else "xavier"
    layers: list[Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Linear(a, b, init=init, rng=rng))
        if i < len(sizes) - 2:
            layers.append(act())
    return Sequential(*layers)
