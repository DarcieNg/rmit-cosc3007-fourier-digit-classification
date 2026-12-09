import sys
from common import *

X, y, tr, va, te = load_split()

cfgs = {
    "w16": dict(width=16),
    "w24": dict(width=24),
    "w24_sep": dict(width=24, sep=True),
    "w24_half": dict(width=24, half=True),
    "w24_clean": dict(width=24, _clean=True),
    "w24_drop0": dict(width=24, drop=0.0),
    "w32_rot_only": dict(width=32, noise=0),
    "w32_noise_only": dict(width=32, rot=0),
}
for tag in sys.argv[1:]:
    c = dict(cfgs[tag]); clean = c.pop("_clean", False)
    t = tr
    if clean:
        oof = np.load(os.path.join(OUT, "oof_probs.npy"))
        p_given = oof[tr, y[tr]]
        t = tr[p_given >= 0.05]
        print(f"clean: dropped {len(tr) - len(t)} of {len(tr)} training samples", flush=True)
    mu, sd = float(X[t].mean()), float(X[t].std())
    set_seed()
    m = build("bn_gap_cnn", mu, sd, aug=True, **c)
    train(m, X, y, t, va, epochs=30, tag=tag)
