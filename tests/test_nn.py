import numpy as np
import pytest

from gradlab import Tensor, gradcheck, losses, nn


def test_mlp_shapes_and_parameter_count():
    model = nn.mlp([2, 8, 3], seed=0)
    out = model(Tensor(np.zeros((5, 2))))
    assert out.shape == (5, 3)
    assert model.num_parameters() == 2 * 8 + 8 + 8 * 3 + 3


def test_parameters_are_not_duplicated_when_shared():
    shared = nn.Linear(2, 2)
    model = nn.Sequential(shared, nn.ReLU(), shared)
    assert len(model.parameters()) == 2


def test_dropout_only_in_training():
    d = nn.Dropout(0.5, rng=np.random.default_rng(0))
    x = Tensor(np.ones((100, 10)))
    assert (d(x).data == 0).any()
    d.eval()
    np.testing.assert_array_equal(d(x).data, x.data)


def test_state_dict_round_trip(tmp_path):
    a = nn.mlp([3, 4, 2], seed=1)
    b = nn.mlp([3, 4, 2], seed=2)
    path = tmp_path / "w.npz"
    a.save(str(path))
    b.load(str(path))
    x = Tensor(np.random.default_rng(0).normal(size=(4, 3)))
    np.testing.assert_allclose(a(x).data, b(x).data)


def test_load_rejects_wrong_shape():
    a = nn.mlp([3, 4, 2], seed=1)
    b = nn.mlp([3, 5, 2], seed=1)
    with pytest.raises(ValueError):
        b.load_state_dict(a.state_dict())


@pytest.mark.parametrize(
    "loss",
    [
        lambda p, y: losses.mse(p, y),
        lambda p, y: losses.mae(p, y),
        lambda p, y: losses.huber(p, y, delta=0.5),
    ],
)
def test_regression_losses_gradcheck(loss):
    rng = np.random.default_rng(3)
    p = Tensor(rng.normal(size=(6, 1)), requires_grad=True)
    y = rng.normal(size=(6, 1))
    assert gradcheck(lambda: loss(p, y), [p])


def test_huber_matches_definition():
    p = Tensor(np.array([[0.2], [3.0]]))
    got = losses.huber(p, np.zeros((2, 1)), delta=1.0).item()
    want = (0.5 * 0.2**2 + (3.0 - 0.5)) / 2
    assert got == pytest.approx(want)


def test_cross_entropy_value_and_gradcheck():
    rng = np.random.default_rng(4)
    logits = Tensor(rng.normal(size=(5, 4)), requires_grad=True)
    labels = rng.integers(0, 4, size=5)
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    want = -logp[np.arange(5), labels].mean()
    assert losses.cross_entropy(logits, labels).item() == pytest.approx(want)
    assert gradcheck(lambda: losses.cross_entropy(logits, labels), [logits])


def test_bce_with_logits_matches_naive_and_is_stable():
    z = Tensor(np.array([[-2.0], [0.0], [3.0]]), requires_grad=True)
    y = np.array([0, 1, 1])
    s = 1 / (1 + np.exp(-z.data[:, 0]))
    naive = -(y * np.log(s) + (1 - y) * np.log(1 - s)).mean()
    assert losses.binary_cross_entropy_with_logits(z, y).item() == pytest.approx(naive)
    assert gradcheck(lambda: losses.binary_cross_entropy_with_logits(z, y), [z])
    big = Tensor(np.array([[800.0], [-800.0]]))
    assert np.isfinite(losses.binary_cross_entropy_with_logits(big, [0, 1]).item())
