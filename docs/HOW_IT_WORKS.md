# How gradlab works

I wrote this for anyone who knows a bit of calculus and Python but has never
looked inside a deep learning framework. It's the explanation I wish I'd had
when I started. Each section points at the file where that idea lives.

## 1. Training is "go downhill"

A neural network is a function with adjustable numbers in it (weights). A
**loss** is a single number that says how wrong the network is on some data.
Training repeats three steps:

1. Run the data through the network and compute the loss.
2. Work out, for every weight, which way to nudge it to make the loss smaller.
   That direction is the **gradient**: the derivative of the loss with
   respect to each weight.
3. Nudge every weight a little in that direction (the optimizer's job).

Step 2 is the hard part. Even a small network has thousands of weights, and
the loss depends on all of them through layer after layer. Doing those
derivatives by hand for every new model would take forever. **Automatic
differentiation** does it for you, for any function you can write.

## 2. Every operation knows its own derivative (`tensor.py`)

Take `y = (a * b) + a` with `a = 2`, `b = 3`. gradlab doesn't see a formula.
It sees two small steps and writes each one down as it runs:

```
c = a * b      # c = 6, made by "mul" from (a, b)
y = c + a      # y = 8, made by "add" from (c, a)
```

Each step stores a tiny rule for passing a gradient backwards:

- **add:** whatever gradient arrives at the output goes unchanged to both inputs.
- **mul:** the gradient to `a` is (incoming gradient) × `b`, and to `b` it's × `a`.

Calling `y.backward()` starts with dy/dy = 1 and walks the steps in reverse:

```
y -> c gets 1, a gets 1            (add rule)
c -> a gets 1 × b = 3, b gets 1 × a = 2   (mul rule)
total: dy/da = 1 + 3 = 4, dy/db = 2
```

Check by hand: y = ab + a, so dy/da = b + 1 = 4 and dy/db = a = 2. That
reverse walk is the **chain rule** applied mechanically, and it's the whole
trick behind backpropagation. Notice that `a` was used twice, so its
gradients from both uses add up. Forgetting to add them is a classic bug.

In the code, each operation (`__add__`, `__mul__`, `exp`, `relu`, `__matmul__`
and so on) builds its output `Tensor` and attaches a `_backward` closure with
that rule. `backward()` sorts the recorded steps so every output is handled
before its inputs (a topological sort), then runs the closures in order.

## 3. Shapes and broadcasting

Real data comes in arrays. Adding a bias of shape (1, 10) to a batch of shape
(64, 10) copies the bias across all 64 rows; NumPy calls this broadcasting.
Going backwards, all 64 rows' gradients have to be **summed** back into the
single bias row, because the same bias affected every row. `_unbroadcast`
does that sum for every operation, so layers never have to think about it.

## 4. How do we know the gradients are right? (`gradcheck.py`)

The definition of a derivative gives an independent check: nudge one input by
a tiny ε, rerun the function, and see how much the output moved:

    f'(x) ≈ (f(x + ε) − f(x − ε)) / 2ε

It's way too slow for training (one extra run per weight), but it's perfect
for tests. Every operation in gradlab gets checked this way, and it caught a
real bug for me: binary cross-entropy written the textbook way, with `max(z, 0)`,
has the wrong gradient at exactly z = 0. It's now written with `softplus`,
which is smooth, and the check passes.

## 5. Layers are just functions with weights (`nn.py`)

- **Linear:** `y = x W + b`. A matrix multiply and an add, so its gradient comes
  for free from the two rules above.
- **ReLU, tanh, sigmoid:** bend the line. Without them, stacking linear layers
  would still give one straight line, and the network couldn't learn spirals.
- **Conv2d:** slides a small filter over an image. gradlab unrolls every
  filter-sized patch into a row (called im2col), so a whole convolution
  becomes one big matrix multiply. Going back, it adds each row's gradient to
  the pixels that patch came from.
- **MaxPool2d:** keeps the biggest value in each 2×2 square. Only that winner
  gets a gradient, because only it affected the output.
- **LayerNorm:** rescales each example to mean 0 and spread 1, written entirely
  with existing operations, so it needed no new derivative code.
- **Dropout:** randomly zeroes units while training so the network can't lean
  on any one of them.
- **GRU:** a layer with memory for sequences. At each step it mixes the new
  input with what it remembered, using two gates (numbers between 0 and 1)
  that decide how much to update and how much of the past to use. It is
  written only with operations gradlab already had, so backpropagating through
  20 time steps needed no new derivative code at all.

## 6. Losses (`losses.py`)

- **MSE:** average squared error, for predicting numbers.
- **Cross-entropy:** for picking one class out of several. It uses
  `logsumexp`, which subtracts the largest value before exponentiating so
  `e^1000` never overflows.
- **Your own:** any expression built from tensors. `examples/custom_cost.py`
  simulates a moving point for 20 steps and scores the whole trip: distance
  to the goal, a penalty for entering an obstacle, and a small charge for
  effort. gradlab differentiates through all 20 steps.

## 7. Optimizers (`optim.py`)

- **SGD:** `w -= lr * grad`. Momentum keeps a running velocity so it rolls
  through small bumps.
- **RMSprop:** divides each step by the recent size of that weight's
  gradients, so steep and shallow directions move at similar speeds.
- **Adam:** momentum and RMSprop together, with a correction for the first few
  steps. AdamW also shrinks weights slightly each step (weight decay), which
  helps the model generalise.
- **Cosine schedule:** start with a short warm-up, then lower the learning
  rate smoothly so the last steps are careful ones.

## 8. Putting it together (`train.py`)

`fit()` shuffles the data into mini-batches, runs forward, `backward()`, and
`step()` for each batch, and records the loss. With a validation set and
`patience`, it stops when the validation loss hasn't improved for a while and
puts back the best weights, which is a simple guard against overfitting.

## What you can try

- `examples/spirals.py --plot` draws the regions the network carves out.
- Change `nn.mlp([2, 64, 64, 3])` to `[2, 3]` (no hidden layer) and watch
  spirals accuracy drop from about 98% to about 55%. That's why hidden layers
  and non-linearities matter.
- `notebooks/tour.ipynb` runs all of the above step by step, with outputs.
