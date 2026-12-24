import numpy as np

from gradlab import Tensor, gradcheck, losses, nn, optim

rng = np.random.default_rng(11)


def test_gru_shapes_and_gradcheck():
    gru = nn.GRU(2, 3, rng=rng)
    x = Tensor(rng.normal(size=(2, 4, 2)), requires_grad=True)
    out = gru(x)
    assert out.shape == (2, 4, 3)
    probe = Tensor(rng.normal(size=(2, 4, 3)))
    params = gru.parameters()
    assert len(params) == 3 * 2 + 3  # three input layers with bias, three hidden without
    assert gradcheck(lambda: (gru(x) * probe).sum(), [x, *params])


def test_gru_remembers_first_input():
    """Output the first value of a sequence after 8 steps of noise: needs memory."""
    gru = nn.GRU(1, 16, rng=rng)
    head = nn.Linear(16, 1, rng=rng)
    params = gru.parameters() + head.parameters()
    opt = optim.Adam(params, lr=0.02)

    def batch(n):
        x = rng.normal(0, 0.3, size=(n, 8, 1))
        x[:, 0, 0] = rng.choice([-1.0, 1.0], size=n)
        return x, x[:, 0, :].copy()

    for _ in range(250):
        xb, yb = batch(32)
        opt.zero_grad()
        loss = losses.mse(head(gru(Tensor(xb))[:, -1, :]), yb)
        loss.backward()
        opt.step()
    xt, yt = batch(200)
    pred = head(gru(Tensor(xt))[:, -1, :]).data
    assert (np.sign(pred) == yt).mean() > 0.95
