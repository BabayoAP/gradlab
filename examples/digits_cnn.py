"""A small convolutional network on the 8x8 digits, compared with the MLP.

    pip install scikit-learn && python examples/digits_cnn.py
"""

import time

import numpy as np
from sklearn.datasets import load_digits

from gradlab import accuracy, fit, losses, nn, optim
from gradlab.data import train_test_split

X, y = load_digits(return_X_y=True)
X = (X / 16.0).reshape(-1, 1, 8, 8)  # pixel values are 0..16
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, seed=0)
rng = np.random.default_rng(0)

model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1, rng=rng), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 4 x 4
    nn.Conv2d(16, 32, 3, padding=1, rng=rng), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 2 x 2
    nn.Flatten(), nn.Linear(128, 10, rng=rng),
)
print(model)
print(f"{model.num_parameters()} parameters\n")
t0 = time.time()
fit(model, losses.cross_entropy, optim.Adam(model.parameters(), lr=3e-3), Xtr, ytr, epochs=25, batch_size=64,
    val=(Xte, yte), metric=accuracy, verbose=True)
print(f"\ntest accuracy {accuracy(model, Xte, yte):.3f} on {len(yte)} held-out images ({time.time() - t0:.0f}s on CPU)")
