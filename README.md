# gradlab

Automatic differentiation and neural networks written from scratch in NumPy:
no PyTorch, no TensorFlow, about 1,100 lines of library code (docstrings included) you can read in an
afternoon. New to the ideas? Start with [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)
and [notebooks/tour.ipynb](notebooks/tour.ipynb).

You write any function out of `Tensor` operations, call `.backward()`, and every
input gets its exact gradient. On top of that sit layers, losses, optimizers and
a training loop, enough to train real models:

| Example | What it shows | Result (seeded, CPU, seconds) |
|---|---|---|
| `examples/spirals.py` | 3-class spirals, a problem a linear model can't solve | 98.3% test accuracy, 4,547 parameters |
| `examples/digits.py` | 8x8 handwritten digits (UCI, 1,797 images), MLP | 97.6% test accuracy on 449 held-out images |
| `examples/digits_cnn.py` | the same digits with two convolution layers | 98.0% test accuracy, 4 seconds on a laptop CPU |
| `examples/sequence_forecast.py` | a GRU forecasting a noisy repeating signal, checked against two simple baselines | test RMSE 0.173 vs 0.277 for "same as last step" (noise floor 0.15) |
| `examples/custom_cost.py` | a controller trained only from a cost you write: reach a goal, avoid an obstacle, save effort, through a 20-step rollout | median miss 0.11, obstacle never entered |

## Why it exists

Frameworks hide the part that matters most: how a gradient actually gets from a
loss back to a weight. gradlab keeps every step visible, and every gradient is
checked against finite differences in the tests, so it doubles as a reference
for how backpropagation works.

The `custom_cost` example is the same idea SimView builds on: the scenario and
the goal are yours, written as a cost function, and the library only has to
supply the gradient.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q                           # 69 tests, about 4 seconds
python examples/spirals.py --plot   # needs matplotlib; writes examples/out/spirals.png
python examples/custom_cost.py
pip install scikit-learn && python examples/digits.py   # sklearn only loads the bundled dataset
python examples/digits_cnn.py
python examples/sequence_forecast.py
```

## Use it

```python
import numpy as np
from gradlab import Tensor, fit, accuracy, nn, optim, losses
from gradlab.data import make_moons, train_test_split

X, y = make_moons(400, noise=0.15)
Xtr, Xte, ytr, yte = train_test_split(X, y)

model = nn.mlp([2, 32, 32, 2], seed=0)
fit(model, losses.cross_entropy, optim.Adam(model.parameters(), lr=0.01), Xtr, ytr, epochs=200)
print(accuracy(model, Xte, yte))

# Or differentiate anything:
w = Tensor(np.array([1.0, -2.0]), requires_grad=True)
cost = ((w ** 2).sum() + w.exp().sum()).log()
cost.backward()
print(w.grad)
```

## What's inside

| Module | Contents |
|---|---|
| `tensor.py` | `Tensor` with reverse-mode autodiff and NumPy broadcasting: `+ - * / **`, `@`, `sum`, `mean`, `max`, `exp`, `log`, `relu`, `tanh`, `sigmoid`, `softplus`, `abs`, `reshape`, `.T`, indexing (including fancy indexing), `concat`, stable `logsumexp` and `softmax`, `conv2d` (im2col) and `max_pool2d`, `no_grad()`. Iterative backward pass, so 5,000-step graphs don't hit Python's recursion limit. |
| `nn.py` | `Module`, `Parameter`, `Linear` (He or Xavier init), `Conv2d`, `MaxPool2d`, `Flatten`, `LayerNorm`, `GRUCell` and `GRU`, `ReLU`, `Tanh`, `Sigmoid`, `Dropout`, `Sequential`, `mlp()`, save and load weights |
| `losses.py` | MSE, MAE, Huber, softmax cross-entropy, stable binary cross-entropy with logits, L2 penalty |
| `optim.py` | SGD (momentum, Nesterov, weight decay), RMSprop, Adam and AdamW, cosine schedule with warmup |
| `train.py` | `fit()` with mini-batches, validation, gradient clipping, early stopping that restores the best weights |
| `gradcheck.py` | compare analytic gradients against central finite differences |
| `data.py` | spirals, moons, a noisy curve, train/test split, standardizer, batching |

## Design notes

- Each op stores a closure that knows its own local derivative; `backward()`
  orders the graph topologically and runs those closures in reverse.
- When an op broadcasts, the gradient is summed back down to the input's shape
  (`_unbroadcast`), which is the step most hand-written backprop gets wrong.
- Binary cross-entropy is written as `softplus(z) - z*y` so its gradient is
  exactly `sigmoid(z) - y`, including at `z = 0`, where a `max(z, 0)` form
  gives the wrong answer. The gradient check caught this.
- Convolution unrolls each patch into a row (im2col) using a zero-copy
  strided view, so a whole layer is one matrix multiply. Its forward pass is
  tested against a plain loop implementation and its gradient against finite
  differences.
- The GRU is written only with existing operations (matmul, sigmoid, tanh,
  multiply), so it needed no new derivative code; its gradient through several
  time steps is still checked against finite differences.
- Matmul is 2-D only.

## Next steps

- A character-level text model with the GRU
- Batch normalisation and a residual block
- A tiny GPU-free speed pass: fuse `Linear + ReLU`, cache transposes
- Port `custom_cost.py`-style goals into SimView as a teaching mode
