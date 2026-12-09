import sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from common import *

X, y, tr, va, te = load_split()
mu, sd = float(X[tr].mean()), float(X[tr].std())  # train-only stats: no leakage

which = sys.argv[1:] or ["logreg", "mlp", "simple_cnn", "bn_gap", "bn_gap_aug", "bn_gap_aug_ls"]

if "logreg" in which:
    t = time.time()
    lr = LogisticRegression(max_iter=300, C=0.1).fit((X[tr].reshape(len(tr), -1) - mu) / sd, y[tr])
    acc = lr.score((X[va].reshape(len(va), -1) - mu) / sd, y[va])
    print(f'{{"tag": "logreg", "best_val_acc": {acc:.4f}, "time": {time.time()-t:.1f}}}', flush=True)

cfgs = {
    "mlp": dict(name="mlp"),
    "simple_cnn": dict(name="simple_cnn"),
    "bn_gap": dict(name="bn_gap_cnn"),
    "bn_gap_aug": dict(name="bn_gap_cnn", aug=True),
    "bn_gap_aug_ls": dict(name="bn_gap_cnn", aug=True, _ls=0.1),
}
for tag in which:
    if tag not in cfgs:
        continue
    c = dict(cfgs[tag]); ls = c.pop("_ls", 0.0)
    set_seed()
    m = build(norm_mean=mu, norm_std=sd, **c)
    train(m, X, y, tr, va, epochs=30, ls=ls, tag=tag)
