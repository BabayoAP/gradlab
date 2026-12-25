# gradlab

A tiny deep learning library built from scratch in NumPy, with no PyTorch or
TensorFlow underneath.

I built it with AI tools to assist, as a project to understand the fundamentals
of machine learning and how frameworks like PyTorch actually work. Every
framework has the same magic step: you compute a loss, call `.backward()`, and
somehow every weight knows which way to move. gradlab does that step with
nothing hidden, in about 1,100 lines of plain Python. It's small enough to read
in an afternoon, and it still trains real models.

If the ideas are new to you, start with [the guide](docs/HOW_IT_WORKS.md) or
the [notebook tour](notebooks/tour.ipynb), which runs everything step by step.

## What it can do

| Example | What happens | Result |
|---|---|---|
| `spirals.py` | Sort points from three tangled spirals, which a straight-line model can't do | 98.3% correct on test points |
| `digits.py` | Read 8x8 handwritten digits with a plain network | 97.6% on 449 digits it never saw |
| `digits_cnn.py` | Same digits with a small convolutional network | 98.0%, in a few seconds on a CPU |
| `sequence_forecast.py` | Predict the next value of a noisy repeating signal with a GRU | error 0.173, vs 0.277 for "same as last time" |
| `custom_cost.py` | Teach a moving dot to reach a goal and dodge an obstacle, using only a scoring function | lands a median 0.11 from the goal and avoids the obstacle from the starting area it trained on |

The last one is my favorite. There's no dataset at all. A single function
scores a whole 20-step trip (how close it ended up, whether it touched the
obstacle, how much effort it used), and gradlab works out how to improve the
network from that score alone.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q                            # 69 tests, a few seconds
python examples/spirals.py --plot    # needs matplotlib
python examples/custom_cost.py
pip install scikit-learn             # only used to load the digits dataset
python examples/digits_cnn.py
```

Using it looks a lot like PyTorch:

```python
from gradlab import fit, accuracy, nn, optim, losses
from gradlab.data import make_moons, train_test_split

X, y = make_moons(400, noise=0.15)
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = nn.mlp([2, 32, 32, 2], seed=0)
fit(model, losses.cross_entropy, optim.Adam(model.parameters(), lr=0.01), X_train, y_train, epochs=200)
print(accuracy(model, X_test, y_test))
```

And you can differentiate anything you can write with it:

```python
import numpy as np
from gradlab import Tensor

w = Tensor(np.array([1.0, -2.0]), requires_grad=True)
cost = ((w ** 2).sum() + w.exp().sum()).log()
cost.backward()
print(w.grad)
```

## What's in it

- **`tensor.py`:** the core. A `Tensor` remembers every operation done to it, and `backward()` walks that record in reverse to get gradients. It handles broadcasting, indexing, matrix multiply, convolution and pooling, plus the usual math functions.
- **`nn.py`:** layers. Linear, Conv2d, MaxPool2d, LayerNorm, GRU, Dropout, the common activations, and a `Sequential` container. Models can be saved and loaded.
- **`losses.py`:** MSE, MAE, Huber, cross-entropy and binary cross-entropy.
- **`optim.py`:** SGD with momentum, RMSprop, Adam and AdamW, and a cosine learning-rate schedule.
- **`train.py`:** a training loop with validation, gradient clipping and early stopping.
- **`gradcheck.py`:** checks every gradient against a brute-force numerical estimate.

## What building it taught me

- **Test every gradient.** Every operation's gradient is compared against a
  numerical estimate in the tests. That caught a real bug: the textbook way of
  writing binary cross-entropy gives the wrong gradient at exactly zero, so it
  now uses a smooth version that doesn't.
- **Broadcasting is where backprop gets tricky.** If a bias gets copied across
  64 rows going forward, its gradient has to be summed over those 64 rows going
  back. One helper (`_unbroadcast`) handles that for every operation.
- **Convolution is just a big matrix multiply** once you lay every image patch
  out as a row. The tests check it against a slow, obvious loop version.
- **The GRU needed no new calculus.** It's built entirely out of operations
  gradlab already had, so its gradients came for free.

## What's next

- A character-level text model using the GRU
- Batch normalization and residual blocks
- Making it faster without leaving NumPy

MIT licensed.
