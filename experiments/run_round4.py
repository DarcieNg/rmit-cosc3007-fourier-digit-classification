"""Round 4: build on the Flatten head ("flat", best of round 3) with weight averaging, less dropout and a radius input channel.
Usage: python run_round4.py [seeds ...]   (default: 42 43; finished runs are skipped)
Writes results/r4_<tag>_s<seed>.json and ..._valpred.npy (validation predictions)."""
import sys
from common import *

CFGS = {   # tag: (model changes, training changes); all use the d2 backbone (width 24, 3 stages x 2 convs)
    "flat_ema":    (dict(head="flat"), dict(ema=True)),          # exponential moving average of the weights
    "flat_drop01": (dict(head="flat", drop=0.1), {}),            # dropout 0.1 instead of 0.3
    "coord_flat":  (dict(head="flat", coords=True), {}),         # + radius (= frequency) input channel (CoordConv)
}
seeds = [int(s) for s in sys.argv[1:]] or [42, 43]
X, y, tr, va, te = load_split()
mu, sd = float(X[tr].mean()), float(X[tr].std())
for seed in seeds:
    for tag, (mcfg, tcfg) in CFGS.items():
        name = f"r4_{tag}_s{seed}"
        if os.path.exists(os.path.join(OUT, f"{name}.json")):
            print(name, "already done", flush=True); continue
        print(time.strftime("%H:%M:%S"), "training", name, flush=True)
        set_seed(seed)
        m = build("bn_gap_cnn", mu, sd, aug=True, width=24, **mcfg)
        train(m, X, y, tr, va, epochs=30, tag=name, **tcfg)
        np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))
