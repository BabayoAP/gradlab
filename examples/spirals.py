"""Classify three interleaved spirals with a small MLP.

    python examples/spirals.py            # prints accuracy
    python examples/spirals.py --plot     # also saves examples/out/spirals.png (needs matplotlib)
"""

import argparse
import os

import numpy as np

from gradlab import accuracy, fit, losses, nn, optim
from gradlab.data import make_spirals, train_test_split
from gradlab.train import predict_classes

ap = argparse.ArgumentParser()
ap.add_argument("--plot", action="store_true")
ap.add_argument("--epochs", type=int, default=300)
args = ap.parse_args()

X, y = make_spirals(n_per_class=200, n_classes=3, noise=0.15, seed=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, seed=0)

model = nn.mlp([2, 64, 64, 3], seed=0)
opt = optim.Adam(model.parameters(), lr=0.01)
hist = fit(model, losses.cross_entropy, opt, Xtr, ytr, epochs=args.epochs, batch_size=64,
           val=(Xte, yte), metric=accuracy, verbose=True)
print(f"\n{model.num_parameters()} parameters, test accuracy {accuracy(model, Xte, yte):.3f}")

if args.plot:
    import matplotlib.pyplot as plt

    xx, yy = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-1.2, 1.2, 300))
    zz = predict_classes(model, np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    os.makedirs("examples/out", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    ax[0].contourf(xx, yy, zz, alpha=0.3, cmap="viridis")
    ax[0].scatter(X[:, 0], X[:, 1], c=y, s=8, cmap="viridis")
    ax[0].set_title("Decision regions")
    ax[1].plot(hist.train_loss, label="train loss")
    ax[1].plot(hist.val_loss, label="test loss")
    ax[1].legend()
    ax[1].set_title("Loss")
    fig.savefig("examples/out/spirals.png", dpi=120, bbox_inches="tight")
    print("saved examples/out/spirals.png")
