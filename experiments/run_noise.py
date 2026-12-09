"""Out-of-fold (5-fold, training split only) predictions to flag suspicious labels."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from common import *

X, y, tr, va, te = load_split()
oof = np.zeros((len(X), len(CLASSES)), dtype="float32")
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for k, (a, b) in enumerate(skf.split(tr, y[tr])):
    ia, ib = tr[a], tr[b]
    mu, sd = float(X[ia].mean()), float(X[ia].std())
    set_seed(SEED + k)
    m = build("bn_gap_cnn", mu, sd, aug=True, width=24)
    train(m, X, y, ia, ib, epochs=15, ls=0.1, tag=f"oof_fold{k}")
    oof[ib] = m.predict(X[ib], verbose=0)
np.save(os.path.join(OUT, "oof_probs.npy"), oof)
p = oof[tr]
given = p[np.arange(len(tr)), y[tr]]
pred = p.argmax(1)
print("oof acc", (pred == y[tr]).mean())
for t in [0.05, 0.1, 0.2]:
    print(f"p(given label)<{t}: {(given < t).sum()}  ({(given < t).mean():.2%})")
