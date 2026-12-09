"""Remove digit-1 images (elongation >= threshold) from the TRAINING split only; validation and test are unchanged.
Usage: python run_clean1.py            (both thresholds x seeds 42, 43, 44; finished runs are skipped)
Writes results/clean1_<t25|t20>_s<seed>.json (same format as train()) and ..._valpred.npy (validation predictions)."""
from common import *

THRESHOLDS = {"t25": 2.5, "t20": 2.0}
X, y, tr, va, te = load_split()
el = elongation(X)                                   # label-free, one number per image
for seed in (42, 43, 44):                            # seed 42 for both thresholds first
    for tag, thr in THRESHOLDS.items():
        name = f"clean1_{tag}_s{seed}"
        if os.path.exists(os.path.join(OUT, f"{name}.json")):
            print(name, "already done", flush=True); continue
        keep = tr[el[tr] < thr]                      # cleaning happens after the split, on the training split only
        print(time.strftime("%H:%M:%S"), f"training {name}: dropped {len(tr) - len(keep)} of {len(tr)} training images", flush=True)
        set_seed(seed)
        m = build("bn_gap_cnn", float(X[keep].mean()), float(X[keep].std()), aug=True, width=24)
        train(m, X, y, keep, va, epochs=30, tag=name)
        np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))
