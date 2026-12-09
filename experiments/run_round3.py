"""Round 3: stronger, physically valid augmentation, a position-keeping head and a higher learning rate,
each a single change from the final model d2 (width 24, 3 stages x 2 convs, rot 0.04, noise 0.05, GAP, lr 1e-3).
Usage: python run_round3.py [seeds ...]   (default: 42 43; finished runs are skipped)
Writes results/r3_<tag>_s<seed>.json and ..._valpred.npy (validation predictions)."""
import sys
from common import *

CFGS = {   # tag: (model changes, training changes)
    "rot08":        (dict(rot=0.08), {}),             # rotation up to +-28.8 degrees instead of +-14.4
    "zoom10":       (dict(zoom=0.10), {}),            # + random zoom of +-10%
    "rot08_zoom10": (dict(rot=0.08, zoom=0.10), {}),  # both
    "flat":         (dict(head="flat"), {}),          # Flatten instead of global average pooling
    "lr2e3":        ({}, dict(lr=2e-3)),              # peak learning rate 2e-3 instead of 1e-3
}
seeds = [int(s) for s in sys.argv[1:]] or [42, 43]
X, y, tr, va, te = load_split()
mu, sd = float(X[tr].mean()), float(X[tr].std())
for seed in seeds:                                   # every configuration with one seed before the next seed
    for tag, (mcfg, tcfg) in CFGS.items():
        name = f"r3_{tag}_s{seed}"
        if os.path.exists(os.path.join(OUT, f"{name}.json")):
            print(name, "already done", flush=True); continue
        print(time.strftime("%H:%M:%S"), "training", name, flush=True)
        set_seed(seed)
        m = build("bn_gap_cnn", mu, sd, aug=True, width=24, **mcfg)
        train(m, X, y, tr, va, epochs=30, tag=name, **tcfg)
        np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))
