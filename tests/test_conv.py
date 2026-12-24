import numpy as np
import pytest

from gradlab import Tensor, conv2d, gradcheck, max_pool2d, nn, optim

rng = np.random.default_rng(7)


def naive_conv(x, w, b, stride, pad):
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    n, c, h, ww = x.shape
    f, _, kh, kw = w.shape
    ho, wo = (h - kh) // stride + 1, (ww - kw) // stride + 1
    out = np.zeros((n, f, ho, wo))
    for i in range(ho):
        for j in range(wo):
            patch = x[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


@pytest.mark.parametrize("stride,pad", [(1, 0), (1, 1), (2, 1), (2, 0)])
def test_conv_forward_matches_loops(stride, pad):
    x = rng.normal(size=(2, 3, 7, 6))
    w = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=4)
    got = conv2d(Tensor(x), Tensor(w), Tensor(b), stride=stride, padding=pad).data
    np.testing.assert_allclose(got, naive_conv(x, w, b, stride, pad), atol=1e-10)


@pytest.mark.parametrize("stride,pad", [(1, 1), (2, 1)])
def test_conv_gradcheck(stride, pad):
    x = Tensor(rng.normal(size=(2, 2, 5, 5)), requires_grad=True)
    w = Tensor(rng.normal(size=(3, 2, 3, 3)), requires_grad=True)
    b = Tensor(rng.normal(size=3), requires_grad=True)
    assert gradcheck(lambda: (conv2d(x, w, b, stride=stride, padding=pad) ** 2).sum(), [x, w, b])


def test_maxpool_forward_and_gradcheck():
    x = Tensor(rng.normal(size=(2, 3, 4, 6)), requires_grad=True)
    out = max_pool2d(x, 2)
    assert out.shape == (2, 3, 2, 3)
    np.testing.assert_allclose(out.data[0, 0, 0, 0], x.data[0, 0, :2, :2].max())
    assert gradcheck(lambda: (max_pool2d(x, 2) ** 2).sum(), [x])


def test_layernorm_normalises_and_gradchecks():
    ln = nn.LayerNorm(5)
    x = Tensor(rng.normal(3.0, 4.0, size=(4, 5)), requires_grad=True)
    y = ln(x).data
    np.testing.assert_allclose(y.mean(axis=1), 0, atol=1e-7)
    np.testing.assert_allclose(y.std(axis=1), 1, atol=1e-3)
    probe = Tensor(rng.normal(size=(4, 5)))  # fixed, so the function is the same on every call
    assert gradcheck(lambda: (ln(x) * probe).sum(), [x, ln.gamma, ln.beta])


def test_small_cnn_learns_bars():
    """Tell vertical from horizontal bars: needs spatial features."""
    def make(n):
        X = np.zeros((n, 1, 6, 6))
        y = rng.integers(0, 2, n)
        for k in range(n):
            pos = rng.integers(0, 6)
            if y[k]:
                X[k, 0, :, pos] = 1
            else:
                X[k, 0, pos, :] = 1
        return X + rng.normal(0, 0.1, X.shape), y

    from gradlab import accuracy, fit, losses

    X, y = make(200)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1, rng=rng), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(36, 2, rng=rng))
    fit(model, losses.cross_entropy, optim.Adam(model.parameters(), lr=0.02), X, y, epochs=15, batch_size=32)
    Xt, yt = make(100)
    assert accuracy(model, Xt, yt) > 0.95


def test_rmsprop_minimises_quadratic():
    p = nn.Parameter(np.array([5.0, -3.0]))
    opt = optim.RMSprop([p], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        loss = (p**2).sum()
        loss.backward()
        opt.step()
    assert np.all(np.abs(p.data) < 0.1)
