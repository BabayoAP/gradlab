import numpy as np
import pytest

from gradlab import Tensor, accuracy, fit, losses, nn, optim
from gradlab.data import Standardizer, make_moons, make_regression, make_spirals, train_test_split
from gradlab.train import clip_grad_norm


def test_sgd_solves_linear_regression():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    true_w = np.array([[2.0], [-1.0], [0.5]])
    y = X @ true_w + 0.3
    model = nn.Linear(3, 1, rng=rng)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    fit(model, losses.mse, opt, X, y, epochs=60, batch_size=32)
    np.testing.assert_allclose(model.weight.data, true_w, atol=1e-2)
    np.testing.assert_allclose(model.bias.data, [[0.3]], atol=1e-2)


def test_mlp_learns_spirals_that_a_linear_model_cannot():
    X, y = make_spirals(n_per_class=150, n_classes=3, noise=0.15, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, seed=1)

    linear = nn.Linear(2, 3, rng=np.random.default_rng(0))
    fit(linear, losses.cross_entropy, optim.Adam(linear.parameters(), lr=0.05), Xtr, ytr, epochs=100)
    assert accuracy(linear, Xte, yte) < 0.7

    model = nn.mlp([2, 64, 64, 3], seed=0)
    fit(model, losses.cross_entropy, optim.Adam(model.parameters(), lr=0.01), Xtr, ytr, epochs=300, batch_size=64)
    assert accuracy(model, Xte, yte) > 0.93


def test_moons_binary_with_bce():
    X, y = make_moons(400, noise=0.15, seed=2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=2)
    model = nn.mlp([2, 32, 1], activation="tanh", seed=0)
    loss = lambda p, t: losses.binary_cross_entropy_with_logits(p, t)
    fit(model, loss, optim.Adam(model.parameters(), lr=0.02), Xtr, ytr, epochs=200)
    assert accuracy(model, Xte, yte) > 0.95


def test_curve_fit_with_early_stopping_restores_best():
    X, y = make_regression(400, noise=0.1, seed=3)
    Xtr, Xval, ytr, yval = train_test_split(X, y, seed=3)
    model = nn.mlp([1, 64, 64, 1], activation="tanh", seed=0)
    opt = optim.Adam(model.parameters(), lr=0.01)
    hist = fit(model, losses.mse, opt, Xtr, ytr, epochs=400, val=(Xval, yval), patience=40)
    from gradlab.train import evaluate_loss

    final = evaluate_loss(model, losses.mse, Xval, yval)
    assert final == pytest.approx(min(hist.val_loss))
    assert final < 0.03  # noise variance is 0.01


def test_adamw_weight_decay_shrinks_unused_weights():
    p = nn.Parameter(np.ones(3))
    opt = optim.Adam([p], lr=0.1, weight_decay=0.5)
    for _ in range(50):
        p.grad = np.zeros(3)
        opt.step()
    assert np.all(np.abs(p.data) < 0.1)


def test_cosine_schedule_shape():
    p = nn.Parameter(np.ones(1))
    opt = optim.SGD([p], lr=1.0)
    sched = optim.CosineSchedule(opt, total_steps=100, warmup=10, min_lr=0.1)
    lrs = [sched.lr_at(i) for i in range(101)]
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[9] == pytest.approx(1.0)
    assert lrs[100] == pytest.approx(0.1)
    assert all(a >= b - 1e-12 for a, b in zip(lrs[10:], lrs[11:]))


def test_clip_grad_norm():
    a, b = nn.Parameter(np.zeros(2)), nn.Parameter(np.zeros(2))
    a.grad, b.grad = np.array([3.0, 0.0]), np.array([0.0, 4.0])
    norm = clip_grad_norm([a, b], 1.0)
    assert norm == pytest.approx(5.0)
    total = np.sqrt((a.grad**2).sum() + (b.grad**2).sum())
    assert total == pytest.approx(1.0)


def test_standardizer_uses_training_stats():
    X = np.array([[0.0, 5.0], [2.0, 5.0]])
    s = Standardizer().fit(X)
    np.testing.assert_allclose(s.transform(X), [[-1.0, 0.0], [1.0, 0.0]])


def test_custom_cost_function_trains():
    """The engine differentiates any cost you write, not just the built-ins."""
    rng = np.random.default_rng(0)
    policy = nn.mlp([2, 16, 2], activation="tanh", seed=0)
    opt = optim.Adam(policy.parameters(), lr=0.02)
    goal = np.array([[1.0, -1.0]])

    def cost() -> Tensor:
        start = Tensor(rng.normal(size=(32, 2)))
        end = start + policy(start)  # one step of a learned controller
        dist = ((end - goal) ** 2).sum(axis=1).mean()
        effort = (policy(start) ** 2).sum(axis=1).mean() * 0.01
        return dist + effort

    first = cost().item()
    for _ in range(300):
        opt.zero_grad()
        c = cost()
        c.backward()
        opt.step()
    assert c.item() < first * 0.1
