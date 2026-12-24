"""Handwritten digits (8x8, 1,797 images) with a from-scratch MLP.

Uses scikit-learn only to load its bundled copy of the UCI digits dataset
(no download): ``pip install scikit-learn``.

    python examples/digits.py
"""

import numpy as np
from sklearn.datasets import load_digits

from gradlab import accuracy, fit, losses, nn, optim
from gradlab.data import Standardizer, train_test_split
from gradlab.train import predict_classes

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, seed=0)
scaler = Standardizer().fit(Xtr)
Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

model = nn.Sequential(
    nn.Linear(64, 128, rng=np.random.default_rng(0)), nn.ReLU(), nn.Dropout(0.2, rng=np.random.default_rng(1)),
    nn.Linear(128, 10, rng=np.random.default_rng(2)),
)
opt = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
sched = optim.CosineSchedule(opt, total_steps=60 * int(np.ceil(len(Xtr) / 64)), warmup=20)
fit(model, losses.cross_entropy, opt, Xtr, ytr, epochs=60, batch_size=64, schedule=sched,
    val=(Xte, yte), metric=accuracy, verbose=True)

pred = predict_classes(model, Xte)
print(f"\ntest accuracy {np.mean(pred == yte):.3f} on {len(yte)} held-out images")
conf = np.zeros((10, 10), dtype=int)
np.add.at(conf, (yte, pred), 1)
print("confusion matrix (rows = true digit):")
print(conf)
