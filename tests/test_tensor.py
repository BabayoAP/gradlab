import numpy as np
import pytest

from gradlab import Tensor, concat, gradcheck, logsumexp, no_grad, softmax

rng = np.random.default_rng(0)


def t(*shape, positive=False):
    data = rng.normal(size=shape)
    if positive:
        data = np.abs(data) + 0.5
    return Tensor(data, requires_grad=True)


@pytest.mark.parametrize(
    "name,fn,shapes,positive",
    [
        ("add", lambda a, b: (a + b).sum(), [(3, 4), (3, 4)], False),
        ("add_broadcast", lambda a, b: (a + b).sum(), [(3, 4), (1, 4)], False),
        ("sub_broadcast", lambda a, b: ((a - b) ** 2).sum(), [(3, 4), (4,)], False),
        ("mul", lambda a, b: (a * b).sum(), [(2, 5), (2, 5)], False),
        ("mul_broadcast", lambda a, b: (a * b).sum(), [(2, 5), (2, 1)], False),
        ("div", lambda a, b: (a / b).sum(), [(3,), (3,)], True),
        ("pow", lambda a: (a**3).sum(), [(4,)], False),
        ("sqrt", lambda a: (a**0.5).sum(), [(4,)], True),
        ("matmul", lambda a, b: (a @ b).sum(), [(3, 4), (4, 2)], False),
        ("matmul_chain", lambda a, b: ((a @ b).tanh() ** 2).mean(), [(5, 3), (3, 3)], False),
        ("exp", lambda a: a.exp().sum(), [(3, 3)], False),
        ("log", lambda a: a.log().sum(), [(3, 3)], True),
        ("tanh", lambda a: a.tanh().sum(), [(6,)], False),
        ("sigmoid", lambda a: a.sigmoid().sum(), [(6,)], False),
        ("relu", lambda a: (a.relu() * a).sum(), [(10,)], False),
        ("abs", lambda a: a.abs().sum(), [(10,)], False),
        ("softplus", lambda a: a.softplus().sum(), [(10,)], False),
        ("sum_axis", lambda a: (a.sum(axis=0) ** 2).sum(), [(3, 4)], False),
        ("sum_axis_keep", lambda a: (a.sum(axis=1, keepdims=True) * a).sum(), [(3, 4)], False),
        ("mean_axis", lambda a: (a.mean(axis=1) ** 2).sum(), [(3, 4)], False),
        ("max_axis", lambda a: a.max(axis=1).sum(), [(3, 4)], False),
        ("max_all", lambda a: a.max() * 2.0, [(3, 4)], False),
        ("reshape", lambda a: (a.reshape(2, 6) ** 2).sum(), [(3, 4)], False),
        ("transpose", lambda a, b: (a.T @ b).sum(), [(4, 3), (4, 2)], False),
        ("getitem", lambda a: (a[1:, ::2] ** 2).sum(), [(3, 4)], False),
        ("fancy_index", lambda a: a[np.array([0, 0, 2]), np.array([1, 1, 3])].sum(), [(3, 4)], False),
        ("logsumexp", lambda a: logsumexp(a, axis=1).sum(), [(4, 5)], False),
        ("softmax", lambda a: (softmax(a, axis=1) ** 2).sum(), [(4, 5)], False),
        ("concat", lambda a, b: (concat([a, b], axis=1) ** 2).sum(), [(2, 3), (2, 2)], False),
        ("reuse", lambda a: (a * a * a + a).sum(), [(3,)], False),
    ],
)
def test_gradients_match_finite_differences(name, fn, shapes, positive):
    inputs = [t(*s, positive=positive) for s in shapes]
    assert gradcheck(lambda: fn(*inputs), inputs)


def test_scalar_ops_with_python_numbers():
    a = Tensor([1.0, 2.0], requires_grad=True)
    y = (2 - a) * 3 + 1 / a
    y.sum().backward()
    np.testing.assert_allclose(a.grad, [-3 - 1.0, -3 - 0.25])


def test_backward_requires_scalar():
    a = Tensor(np.ones(3), requires_grad=True)
    with pytest.raises(RuntimeError):
        (a * 2).backward()


def test_backward_without_grad_raises():
    with pytest.raises(RuntimeError):
        Tensor(1.0).backward()


def test_no_grad_builds_no_graph():
    a = Tensor([1.0], requires_grad=True)
    with no_grad():
        b = a * 2
    assert not b.requires_grad and b._parents == ()


def test_gradients_accumulate_across_backward_calls():
    a = Tensor([3.0], requires_grad=True)
    (a * 2).sum().backward()
    (a * 2).sum().backward()
    np.testing.assert_allclose(a.grad, [4.0])


def test_deep_graph_does_not_hit_recursion_limit():
    a = Tensor([1.0], requires_grad=True)
    x = a
    for _ in range(5000):
        x = x * 1.0001
    x.sum().backward()
    assert np.isfinite(a.grad).all()


def test_logsumexp_is_stable_for_large_values():
    a = Tensor([[1000.0, 1000.0]], requires_grad=True)
    out = logsumexp(a, axis=1)
    np.testing.assert_allclose(out.data, [1000.0 + np.log(2)])
    out.sum().backward()
    np.testing.assert_allclose(a.grad, [[0.5, 0.5]])
