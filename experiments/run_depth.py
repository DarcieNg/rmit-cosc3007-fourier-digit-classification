"""Depth ablation over several seeds. Usage: python run_depth.py all | w24 | w32 | <tag> <seed> [<tag> <seed> ...]
The split stays fixed (seed 42); the run seed only changes weight initialisation, augmentation and batch order."""
import sys
from common import *

CFGS = {   # all: BN + GAP CNN, width 24, rotation + noise augmentation, 30 epochs
    "s2": dict(stages=2, convs=2),   # two stages only
    "d1": dict(stages=3, convs=1),   # one conv per stage
    "d2": dict(stages=3, convs=2),   # current final model (w24)
    "d3": dict(stages=3, convs=3),   # three convs per stage
    "w32_d2": dict(width=32, stages=3, convs=2),   # = bn_gap_aug
    "w32_d3": dict(width=32, stages=3, convs=3),
}
X, y, tr, va, te = load_split()
mu, sd = float(X[tr].mean()), float(X[tr].std())
args = sys.argv[1:]
if args in (["all"], ["w24"], ["w32"]):   # seed 42 for every configuration first, then 43, then 44
    tags = [t for t in CFGS if args[0] == "all" or t.startswith("w32") == (args[0] == "w32")]
    args = [a for seed in ("42", "43", "44") for tag in tags for a in (tag, seed)]
for tag, seed in zip(args[::2], map(int, args[1::2])):
    if os.path.exists(os.path.join(OUT, f"depth_{tag}_s{seed}.json")):
        print(f"depth_{tag}_s{seed} already done", flush=True); continue
    print(time.strftime("%H:%M:%S"), f"training depth_{tag}_s{seed}", flush=True)
    set_seed(seed)
    m = build("bn_gap_cnn", mu, sd, aug=True, **{"width": 24, **CFGS[tag]})
    train(m, X, y, tr, va, epochs=int(os.environ.get("EPOCHS", 30)), tag=f"depth_{tag}_s{seed}")
