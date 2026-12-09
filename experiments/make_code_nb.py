"""Build full_notebook.ipynb: every piece of runnable code, ordered by purpose, with one-line headings.
Analysis cells are taken verbatim from full_experimental_notebook.ipynb; the shared code from common.py and
the run_*.py scripts is written out inline. Usage: python make_code_nb.py"""
import os, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
src = [c.source for c in nbf.read(os.path.join(HERE, "full_experimental_notebook.ipynb"), 4).cells if c.cell_type == "code"]


def take(i, must):
    assert must in src[i], f"code cell {i} changed: expected {must!r}"
    return src[i]


md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

# ------------------------------------------------------------------ Part 0
C += [md("# Full notebook — all runnable code\nCode only, grouped by purpose. Explanations live in `full_experimental_notebook.ipynb`."),
md("## 0. Setup\n### 0.1 Imports, run switches and environment"),
code('''import os, sys, json, time, random, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # hide TensorFlow start-up logs
import numpy as np, pandas as pd, scipy, sklearn
import matplotlib, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf, keras
from keras import layers
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from IPython.display import display

RUN_EXPERIMENTS = False   # True: retrain every experiment (~1.5 h on an Apple M1); False: read cached results/*.json
TRAIN_FINAL = False       # True: retrain the final model with train_final.py (= Cell 1 of the reduced notebook)
RUN_DEPTH = False         # True: run the missing depth / width runs of section 4.8 (~1.5-2 h in total on an M1)
RUN_BUDGET = False        # True: run the missing epoch / batch-size runs of section 4.9 (~50 min in total on an M1)
RUN_CLEAN1 = False        # True: run the missing "remove digit 1 from training" runs of section 4.10 (~40 min on an M1)
RUN_ROUND3 = False        # True: run the missing round-3 runs of section 4.11 (~1 h for two seeds on an M1)
RUN_ROUND4 = False        # True: run the missing round-4 runs of section 4.12 (~40 min for two seeds on an M1)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

for name, mod in [("Python", platform), ("TensorFlow", tf), ("Keras", keras), ("NumPy", np), ("pandas", pd),
                  ("SciPy", scipy), ("scikit-learn", sklearn), ("Matplotlib", matplotlib), ("seaborn", sns)]:
    print(f"{name:13s}", platform.python_version() if mod is platform else mod.__version__)
print("Devices:", [d.device_type for d in tf.config.list_physical_devices()], "|", platform.platform())'''),
md("### 0.2 Constants, paths and the train / validation / test split\nThe split is made once, here, before any cleaning. Later steps that remove data only touch `tr`."),
code('''SEED = 42
CLASSES = np.array(list("abcdefghk"))          # model output index -> letter label (same mapping as the submission)
ROOT = os.path.dirname(os.path.abspath("."))     # this notebook lives in A1/experiments
DATA = os.path.join(ROOT, "Deep_Learning_2026C_Project1", "student_dataset.npz")
OUT = os.path.join(ROOT, "experiments", "results")   # cached experiment results (*.json, oof_probs.npy)
SUB = os.path.join(ROOT, "submission")               # submitted model and reduced notebook
os.makedirs(OUT, exist_ok=True)


def set_seed(seed=SEED):
    """Fix every random number generator used by Python, NumPy and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)


def load_split(seed=SEED):
    """Load the dataset and make a stratified 80 / 10 / 10 split of indices."""
    d = np.load(DATA)
    X, y = d["images"].astype("float32"), np.searchsorted(CLASSES, d["labels"])
    idx = np.arange(len(X))
    tr, tmp = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)       # 80% train
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)  # 10% val (model selection), 10% test (used once)
    return X, y, tr, va, te


X, y, tr, va, te = load_split()
MU_TR, SD_TR = float(X[tr].mean()), float(X[tr].std())   # normalisation statistics from the training split only
print({"train": len(tr), "validation": len(va), "test": len(te)}, f"| train mean {MU_TR:.4f}, sd {SD_TR:.4f}")''')]

# ------------------------------------------------------------------ Part 1
C += [md("## 1. Dataset inspection"),
md("### 1.1 Labels and class balance"), code(take(1, "raw = np.load(DATA)")),
md("### 1.2 Pixel statistics, duplicates, NaN, blank images"), code(take(2, "duplicates:")),
md("### 1.3 Are the images Fourier magnitude spectra?"),
md("Ten random examples per class"), code(take(3, "Ten random examples per class")),
md("Point-symmetry test on all 30,000 images"), code(take(4, "rotated 180°")),
md("Which augmentations are valid for a spectrum (synthetic check)"), code(take(5, "from scipy.ndimage import rotate")),
md("Stroke orientation versus spectrum orientation"), code(take(6, "def dominant_angle")),
md("### 1.4 Reconstructing the source images (phase retrieval)"),
md("Phase-retrieval functions and choice of the log scale `L`"), code(take(7, "def phase_retrieval")),
md("Reconstructed digits per label"), code(take(8, "N_SHOW = 12")),
md("### 1.5 Data quality: irrelevant digit 1 and the 6/9 ambiguity"),
md("Elongation of the autocorrelation versus OOF accuracy *(needs `results/oof_probs.npy`, made in 4.3)*"), code(take(9, "def elongation")),
md("Reconstructions by elongation band"), code(take(10, "Reconstructions by elongation band")),
md("6 versus 9: identical spectra"), code(take(11, "k6 = "))]

# ------------------------------------------------------------------ Part 2
C += [md("## 2. Validation checks"),
md("### 2.1 Split sizes, class shares, no overlap"), code(take(12, "assert not (set(tr)")),
md("### 2.2 Near-duplicates between splits"), code(take(13, "def nearest_train")),
md("### 2.3 Statistical precision of a 3,000-image accuracy"), code(take(14, "SE (points)"))]

# ------------------------------------------------------------------ Part 3
C += [md("## 3. Model and training code"),
md("### 3.1 Model builder (all architectures used in the experiments)"),
code('''@keras.saving.register_keras_serializable(package="a1")
class AddRadius(layers.Layer):
    """CoordConv-style input (Liu et al., 2018): appends one constant channel holding each pixel's distance from the
    zero-frequency pixel (H//2, W//2), divided by H//2. In a spectrum, position is frequency, so every convolution
    can tell low from high frequencies. No trainable weights; must be defined before loading a model that uses it."""
    def build(self, input_shape):
        h, w = input_shape[1], input_shape[2]
        v, u = np.mgrid[:h, :w] - np.array([h // 2, w // 2])[:, None, None]
        self.radius = (np.hypot(v, u) / (h // 2)).astype("float32")[None, :, :, None]

    def call(self, x):
        r = keras.ops.convert_to_tensor(self.radius)
        return keras.ops.concatenate([x, keras.ops.tile(r, [keras.ops.shape(x)[0], 1, 1, 1])], axis=-1)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1] + (input_shape[-1] + 1,)


def conv_bn(x, f, k=3, sep=False):
    """Conv (no bias: BN supplies the shift) -> BatchNorm -> ReLU."""
    Conv = layers.SeparableConv2D if sep else layers.Conv2D
    x = Conv(f, k, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def build(name, norm_mean, norm_std, aug=False, width=32, drop=0.3, sep=False, half=False, rot=0.04, noise=0.05,
          stages=3, convs=2, zoom=0.0, head="gap", coords=False):
    """name: "mlp" | "simple_cnn" | "bn_gap_cnn". Normalisation (and augmentation) are layers inside the model,
    so the saved .keras file needs no external preprocessing."""
    inp = keras.Input((32, 32), name="image")
    x = layers.Reshape((32, 32, 1))(inp)
    x = layers.Normalization(mean=norm_mean, variance=norm_std ** 2)(x)
    if aug:   # spectrum-safe augmentation, active only in training: small rotations (+ zoom) + Gaussian noise (no shifts, no flips)
        if rot:
            x = layers.RandomRotation(rot, fill_mode="constant", fill_value=0.0)(x)
        if zoom:  # scaling the source digit scales its spectrum (inversely): a valid, label-preserving change
            x = layers.RandomZoom((-zoom, zoom), fill_mode="constant", fill_value=0.0)(x)
        if noise:
            x = layers.GaussianNoise(noise)(x)
    if coords:  # after augmentation, so the radius channel is never rotated, zoomed or noised
        x = AddRadius()(x)
    if half:  # point symmetry: rows 0..16 already hold all information
        x = layers.Cropping2D(((0, 15), (0, 0)))(x)
    if name == "mlp":
        x = layers.Flatten()(x)
        x = layers.Dense(256, activation="relu")(x); x = layers.Dropout(drop)(x)
        x = layers.Dense(128, activation="relu")(x); x = layers.Dropout(drop)(x)
    elif name == "simple_cnn":
        x = layers.Conv2D(32, 3, activation="relu", padding="same")(x); x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, activation="relu", padding="same")(x); x = layers.MaxPooling2D()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x); x = layers.Dropout(drop)(x)
    elif name == "bn_gap_cnn":   # `stages` x `convs` Conv-BN-ReLU; filters w, 2w, 4w, ...; max-pool after each stage
        for i in range(stages):
            for j in range(convs):
                x = conv_bn(x, width * 2 ** i, sep=sep and (i > 0 or j > 0))
            x = layers.MaxPooling2D()(x)
        # "gap": position-invariant average per channel; "flat": keeps where (= which frequency) each feature fires
        x = layers.GlobalAveragePooling2D()(x) if head == "gap" else layers.Flatten()(x)
        x = layers.Dropout(drop)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name=name)'''),
md("### 3.2 Training loop (AdamW + cosine decay) with timing and result caching"),
code('''def train(model, X, y, tr, va, epochs=40, lr=1e-3, bs=128, ls=0.0, wd=1e-4, tag="run", ema=False):
    """Train on X[tr], monitor X[va]; save parameters, accuracies, timings and history to results/<tag>.json."""
    steps = epochs * int(np.ceil(len(tr) / bs))
    model.compile(optimizer=keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(lr, steps), weight_decay=wd,
                                                   use_ema=ema, ema_momentum=0.99),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=ls), metrics=["accuracy"])
    Y = keras.utils.to_categorical(y, len(CLASSES))
    t0 = time.time()
    h = model.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), epochs=epochs, batch_size=bs, verbose=0)
    train_time = time.time() - t0
    # with EMA, fit() swaps in the averaged weights only at the end, so the history holds the raw weights' scores
    ema_val = float(model.evaluate(X[va], Y[va], verbose=0)[1]) if ema else None
    best = int(np.argmax(h.history["val_accuracy"]))
    xb = X[va][:1000]; model.predict(xb, verbose=0)          # inference time: 1,000 images, warm-up + median of 5
    ts = []
    for _ in range(5):
        t = time.perf_counter(); model.predict(xb, batch_size=256, verbose=0); ts.append(time.perf_counter() - t)
    res = dict(tag=tag, params=int(model.count_params()),
               trainable=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
               final_val_acc=ema_val if ema else float(h.history["val_accuracy"][-1]),
               raw_final_val_acc=float(h.history["val_accuracy"][-1]),
               best_val_acc=float(h.history["val_accuracy"][best]), best_epoch=best + 1,
               final_train_acc=float(h.history["accuracy"][-1]),
               train_time_s=round(train_time, 1), infer_ms_per_1000=round(1000 * float(np.median(ts)), 1),
               history={k: [float(v) for v in vs] for k, vs in h.history.items()})
    with open(os.path.join(OUT, f"{tag}.json"), "w") as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}), flush=True)
    return res'''),
md("### 3.3 Final architecture summary"), code(take(15, "final_model.summary"))]

# ------------------------------------------------------------------ Part 4
C += [md("## 4. Experiments"),
md("### 4.1 Experiment definitions\nBaselines from simplest to strongest, then two rounds of improvements on the BN + GAP CNN."),
code('''EXPERIMENTS = {
    # baseline ladder (logistic regression is run separately with scikit-learn)
    "mlp":            ("baseline", dict(name="mlp")),
    "simple_cnn":     ("baseline", dict(name="simple_cnn")),
    # round 1: architecture and regularisation, width 32
    "bn_gap":         ("round 1",  dict(name="bn_gap_cnn")),
    "bn_gap_aug":     ("round 1",  dict(name="bn_gap_cnn", aug=True)),
    "bn_gap_aug_ls":  ("round 1",  dict(name="bn_gap_cnn", aug=True, ls=0.1)),
    # round 2: efficiency, half-spectrum input, label cleaning, augmentation ablation
    "w16":            ("round 2",  dict(name="bn_gap_cnn", aug=True, width=16)),
    "w24":            ("round 2",  dict(name="bn_gap_cnn", aug=True, width=24)),
    "w24_sep":        ("round 2",  dict(name="bn_gap_cnn", aug=True, width=24, sep=True)),
    "w24_half":       ("round 2",  dict(name="bn_gap_cnn", aug=True, width=24, half=True)),
    "w24_clean":      ("round 2",  dict(name="bn_gap_cnn", aug=True, width=24, clean=True)),
    "w32_rot_only":   ("round 2",  dict(name="bn_gap_cnn", aug=True, width=32, noise=0)),
    "w32_noise_only": ("round 2",  dict(name="bn_gap_cnn", aug=True, width=32, rot=0)),
}


def run_logreg():
    """Classical baseline: multinomial logistic regression on standardised pixels."""
    t = time.time()
    lr = LogisticRegression(max_iter=300, C=0.1).fit((X[tr].reshape(len(tr), -1) - MU_TR) / SD_TR, y[tr])
    acc = float(lr.score((X[va].reshape(len(va), -1) - MU_TR) / SD_TR, y[va]))
    json.dump(dict(tag="logreg", best_val_acc=acc, final_val_acc=acc, train_time_s=round(time.time() - t, 1)),
              open(os.path.join(OUT, "logreg.json"), "w"))


def run_experiment(tag, epochs=30):
    cfg = dict(EXPERIMENTS[tag][1]); ls = cfg.pop("ls", 0.0); clean = cfg.pop("clean", False)
    t = tr
    if clean:   # drop training images whose given label has OOF probability < 0.05 (training split only)
        oof = np.load(os.path.join(OUT, "oof_probs.npy"))
        t = tr[oof[tr, y[tr]] >= 0.05]
        print(f"clean: dropped {len(tr) - len(t)} of {len(tr)} training images")
    set_seed()
    train(build(norm_mean=float(X[t].mean()), norm_std=float(X[t].std()), **cfg), X, y, t, va, epochs=epochs, ls=ls, tag=tag)'''),
md("### 4.2 Out-of-fold predictions for label-noise analysis (5-fold, training split only)"),
code('''def run_oof():
    """Every training image is predicted by a model that never saw it; saves results/oof_probs.npy."""
    oof = np.zeros((len(X), len(CLASSES)), dtype="float32")
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr])):
        ia, ib = tr[a], tr[b]
        set_seed(SEED + k)
        m = build("bn_gap_cnn", float(X[ia].mean()), float(X[ia].std()), aug=True, width=24)
        train(m, X, y, ia, ib, epochs=15, ls=0.1, tag=f"oof_fold{k}")
        oof[ib] = m.predict(X[ib], verbose=0)
    np.save(os.path.join(OUT, "oof_probs.npy"), oof)'''),
md("### 4.3 Run everything (only when `RUN_EXPERIMENTS = True`)"),
code('''if RUN_EXPERIMENTS:
    run_logreg()
    for tag in ["mlp", "simple_cnn", "bn_gap", "bn_gap_aug", "bn_gap_aug_ls"]:
        run_experiment(tag)
    run_oof()                                   # needed by w24_clean and by sections 1.5 / 4.6
    for tag in ["w24", "w16", "w24_half", "w24_sep", "w24_clean", "w32_rot_only", "w32_noise_only"]:
        run_experiment(tag)
print("cached results:", sorted(f[:-5] for f in os.listdir(OUT) if f.endswith(".json")))'''),
md("### 4.4 Results table"),
code('''rows = []
for tag, (group, _) in {"logreg": ("baseline", None), **EXPERIMENTS}.items():
    path = os.path.join(OUT, f"{tag}.json")
    if tag == "logreg" and not os.path.exists(path):   # older runs printed this value instead of saving it
        r = dict(final_val_acc=0.6947)
    else:
        r = json.load(open(path))
    rows.append({"tag": tag, "group": group, "params": r.get("trainable"), "best val": r.get("best_val_acc"),
                 "final val": r["final_val_acc"], "final train": r.get("final_train_acc"),
                 "train s": r.get("train_time_s"), "infer ms/1k": r.get("infer_ms_per_1000")})
res = pd.DataFrame(rows).set_index("tag")
res.style.format({"params": "{:,.0f}", "train s": "{:.0f}", "infer ms/1k": "{:.0f}"}, precision=3, na_rep="–")'''),
md("### 4.5 Learning curves and the efficiency–accuracy trade-off"),
code(take(17, "def curves")), code(take(18, "Efficiency–accuracy trade-off")),
md("### 4.6 Label-noise analysis from the OOF predictions"), code(take(19, "OOF accuracy")),
md("### 4.7 Augmentation ablation: rotation versus noise"), code(take(20, "rotation + noise"))]

C += [md("### 4.8 Depth and width ablation over several seeds\nSame augmentation and 30 epochs; the width and the number of stages and convolutions per stage change. "
         "The split stays fixed; the seed changes weight initialisation, augmentation and batch order."),
md("Configurations"),
code('''DEPTHS = {                                   # width x (stages, convs per stage), smallest first
    "s2":     dict(width=24, stages=2, convs=2),   # two stages only
    "d1":     dict(width=24, stages=3, convs=1),   # one convolution per stage
    "d2":     dict(width=24, stages=3, convs=2),   # current final model (= w24)
    "d3":     dict(width=24, stages=3, convs=3),   # three convolutions per stage
    "w32_d2": dict(width=32, stages=3, convs=2),   # best single-seed run so far (= bn_gap_aug)
    "w32_d3": dict(width=32, stages=3, convs=3),   # wider and deeper
}
DEPTH_SEEDS = [42, 43, 44]

for tag, cfg in DEPTHS.items():              # parameter count without training
    m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, **cfg)
    print(f"{tag}: {cfg}  trainable params {sum(int(np.prod(w.shape)) for w in m.trainable_weights):,}")'''),
md("Run the missing runs (only when `RUN_DEPTH = True`); finished runs are skipped, so the cell can be resumed"),
code('''if RUN_DEPTH:
    for tag in DEPTHS:                       # small models first
        for seed in DEPTH_SEEDS:
            name = f"depth_{tag}_s{seed}"
            if os.path.exists(os.path.join(OUT, f"{name}.json")):
                print(name, "already done"); continue
            print(time.strftime("%H:%M:%S"), "training", name, flush=True)
            set_seed(seed)
            train(build("bn_gap_cnn", MU_TR, SD_TR, aug=True, **DEPTHS[tag]), X, y, tr, va, epochs=30, tag=name)'''),
md("Results: mean ± SD over seeds"),
code('''rows = []
for tag in DEPTHS:
    for seed in DEPTH_SEEDS:
        path = os.path.join(OUT, f"depth_{tag}_s{seed}.json")
        if os.path.exists(path):
            r = json.load(open(path))
            rows.append(dict(depth=tag, seed=seed, params=r["trainable"], val=r["final_val_acc"],
                             train=r["final_train_acc"], train_s=r["train_time_s"], infer_ms_1k=r["infer_ms_per_1000"]))
depth_runs = pd.DataFrame(rows)
if depth_runs.empty:
    print("No depth-ablation results yet: set RUN_DEPTH = True and run the cell above.")
else:
    depth = depth_runs.groupby("depth", sort=False).agg(
        seeds=("seed", "count"), params=("params", "first"), val_mean=("val", "mean"), val_sd=("val", "std"),
        train_mean=("train", "mean"), train_s=("train_s", "mean"), infer_ms_1k=("infer_ms_1k", "median"))
    depth["val_se"] = depth.val_sd / np.sqrt(depth.seeds)   # standard error of the mean over seeds
    display(depth.style.format({"params": "{:,.0f}", "train_s": "{:.0f}", "infer_ms_1k": "{:.0f}"}, precision=4))
    print("Note: the seed-42 runs and s2 seed 43 shared the CPU with another job, so their train / inference times are not reliable; "
          "inference time of the final candidates is re-measured separately.")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(depth.params / 1e3, depth.val_mean, yerr=depth.val_sd, fmt="o", capsize=4)
    for tag, r in depth.iterrows():
        ax.annotate(tag, (r.params / 1e3, r.val_mean), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.scatter(depth_runs.params / 1e3, depth_runs.val, s=8, color="gray", alpha=.6, label="single seed")
    ax.set_xscale("log"); ax.set_xlabel("trainable parameters (k, log scale)"); ax.set_ylabel("validation accuracy")
    ax.set_title("Depth ablation: mean ± SD over seeds"); ax.legend(fontsize=7); plt.show()''')]

C += [md("### 4.9 Training budget: number of epochs and batch size\nFinal architecture (width 24, 3 stages x 2 convs, augmentation). "
         "One factor changes at a time around the current setting (30 epochs, batch 128). "
         "The cosine learning-rate schedule spans the whole run, so every epoch count is a separate full run."),
md("Configurations"),
code('''BUDGETS = {                                  # (epochs, batch size); learning rate fixed at 1e-3
    "e15_b128": dict(epochs=15, bs=128),
    "e30_b128": dict(epochs=30, bs=128),     # current setting
    "e50_b128": dict(epochs=50, bs=128),
    "e80_b128": dict(epochs=80, bs=128),
    "e30_b64":  dict(epochs=30, bs=64),
    "e30_b256": dict(epochs=30, bs=256),
}
BUDGET_SEEDS = [42]                          # add 43, 44 for a more reliable comparison (time x3)'''),
md("Run the missing runs (only when `RUN_BUDGET = True`); finished runs are skipped"),
code('''if RUN_BUDGET:
    for tag, cfg in BUDGETS.items():
        for seed in BUDGET_SEEDS:
            name = f"budget_{tag}_s{seed}"
            if os.path.exists(os.path.join(OUT, f"{name}.json")):
                print(name, "already done"); continue
            print(time.strftime("%H:%M:%S"), "training", name, flush=True)
            set_seed(seed)
            train(build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24), X, y, tr, va, tag=name, **cfg)'''),
md("Results"),
code('''def budget_result(tag, seed):
    """Mac/GPU run first; else the resumable CPU run (run_budget_cpu.py); for e30_b128 the identical depth run d2."""
    for fname, source in [(f"budget_{tag}_s{seed}.json", "Mac GPU"), (f"budget_{tag}_s{seed}_cpu.json", "VM CPU"),
                          (f"depth_d2_s{seed}.json" if tag == "e30_b128" else None, "Mac GPU (= depth d2)")]:
        if fname and os.path.exists(os.path.join(OUT, fname)):
            return json.load(open(os.path.join(OUT, fname))), source
    return None, None


rows = []
for tag, cfg in BUDGETS.items():
    for seed in BUDGET_SEEDS:
        r, source = budget_result(tag, seed)
        if r is not None:
            rows.append(dict(run=tag, seed=seed, source=source, **cfg, final_val=r["final_val_acc"], best_val=r["best_val_acc"],
                             best_epoch=r["best_epoch"], final_train=r["final_train_acc"], train_s=r["train_time_s"],
                             history=r["history"]))
budget_runs = pd.DataFrame(rows)
if budget_runs.empty:
    print("No training-budget results yet: set RUN_BUDGET = True and run the cell above.")
else:
    budget = budget_runs.groupby("run", sort=False).agg(
        epochs=("epochs", "first"), bs=("bs", "first"), source=("source", "first"), seeds=("seed", "count"), final_val=("final_val", "mean"),
        best_val=("best_val", "mean"), final_train=("final_train", "mean"), train_s=("train_s", "mean"))
    display(budget.style.format({"train_s": "{:.0f}"}, precision=4))

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    for _, r in budget_runs[budget_runs.seed == BUDGET_SEEDS[0]].iterrows():
        ax[0].plot(r.history["val_accuracy"], label=r.run)
    ax[0].set(title="Validation accuracy per epoch", xlabel="epoch"); ax[0].legend(fontsize=7)
    ax[1].scatter(budget.train_s / 60, budget.final_val)
    for tag, r in budget.iterrows():
        ax[1].annotate(tag, (r.train_s / 60, r.final_val), textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax[1].set(title="Accuracy versus training time (CPU and GPU times are not comparable)", xlabel="training time (min)",
              ylabel="final validation accuracy")
    plt.tight_layout(); plt.show()''')]

C += [md("### 4.10 Removing the irrelevant digit-1 images from the training split\nImages with elongation at or above a threshold (section 1.5) "
         "are dropped from the training split only, after splitting. Validation and test keep them, as the instructor's set will. "
         "Final architecture (d2), 3 seeds, compared pairwise with the depth-ablation runs of d2 (same seeds)."),
md("Thresholds and how many training images each removes *(uses `elongation()` and `L_BEST` from section 1.5)*"),
code('''CLEAN1 = {"t25": 2.5, "t20": 2.0}           # 2.5: almost only 1s; 2.0: also removes some elongated valid digits
CLEAN1_SEEDS = [42, 43, 44]
elong_all = elongation(X.astype("float64"), L_BEST)      # label-free, one number per image
for tag, thr in CLEAN1.items():
    print(f"{tag}: elongation >= {thr} -> drop {int((elong_all[tr] >= thr).sum()):,} of {len(tr):,} training images "
          f"({(elong_all[tr] >= thr).mean():.1%}); validation images in that range (kept): {int((elong_all[va] >= thr).sum())}")'''),
md("Run the missing runs (only when `RUN_CLEAN1 = True`); finished runs are skipped"),
code('''if RUN_CLEAN1:
    for seed in CLEAN1_SEEDS:
        for tag, thr in CLEAN1.items():
            name = f"clean1_{tag}_s{seed}"
            if os.path.exists(os.path.join(OUT, f"{name}.json")):
                print(name, "already done"); continue
            keep = tr[elong_all[tr] < thr]                   # training split only
            print(time.strftime("%H:%M:%S"), f"training {name}: dropped {len(tr) - len(keep)} of {len(tr)}", flush=True)
            set_seed(seed)
            m = build("bn_gap_cnn", float(X[keep].mean()), float(X[keep].std()), aug=True, width=24)
            train(m, X, y, keep, va, epochs=30, tag=name)
            np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))'''),
md("Results: overall accuracy (paired with d2) and accuracy by image group on the validation split"),
code('''def val_acc(run, seed):
    path = os.path.join(OUT, f"{run}_s{seed}.json")
    return json.load(open(path))["final_val_acc"] if os.path.exists(path) else np.nan

pairs = pd.DataFrame({tag: {seed: 100 * (val_acc(f"clean1_{tag}", seed) - val_acc("depth_d2", seed)) for seed in CLEAN1_SEEDS}
                      for tag in CLEAN1}).rename_axis("seed")
overall = pd.DataFrame({"d2 (no cleaning)": [val_acc("depth_d2", s) for s in CLEAN1_SEEDS],
                        **{tag: [val_acc(f"clean1_{tag}", s) for s in CLEAN1_SEEDS] for tag in CLEAN1}}, index=CLEAN1_SEEDS)
print("Validation accuracy per seed:"); display(overall.round(4))
print("Difference to d2 with the same seed (points):"); display(pairs.round(2).T.assign(mean=pairs.mean().round(2), sd=pairs.std().round(2)))

# where does accuracy change? groups by elongation on the validation split
ev = elong_all[va]
groups = {"digit 1 (>= 2.5)": ev >= 2.5, "mixed (2.0-2.5)": (ev >= 2.0) & (ev < 2.5), "clean digits (< 2.0)": ev < 2.0, "all": ev >= 0}
base_model = keras.models.load_model(next(os.path.join(SUB, f) for f in os.listdir(SUB) if f.endswith("_project1_model.keras")))
preds = {"d2, seed 42 (submitted model)": base_model.predict(X[va], verbose=0).argmax(1)}
for tag in CLEAN1:
    for seed in CLEAN1_SEEDS:
        path = os.path.join(OUT, f"clean1_{tag}_s{seed}_valpred.npy")
        if os.path.exists(path):
            preds[f"{tag}, seed {seed}"] = np.load(path)
by_group = pd.DataFrame({name: {g: np.mean(p[m] == y[va][m]) for g, m in groups.items()} for name, p in preds.items()}).T
by_group.columns = [f"{g} (n={int(m.sum())})" for g, m in groups.items()]
print("Validation accuracy by image group:"); display(by_group.round(3))''')]

C += [md("### 4.11 Round 3: stronger valid augmentation, position-keeping head, learning rate\nEach run makes one change to the final model d2 "
         "(width 24, 3 stages x 2 convs, rotation 0.04, noise 0.05, GAP, peak learning rate 1e-3). Compared pairwise with d2 (same seed)."),
md("Configurations"),
code('''ROUND3 = {   # tag: (model changes, training changes)
    "rot08":        (dict(rot=0.08), {}),             # rotation up to +-28.8 degrees instead of +-14.4
    "zoom10":       (dict(zoom=0.10), {}),            # + random zoom of +-10% (scaling the digit scales its spectrum)
    "rot08_zoom10": (dict(rot=0.08, zoom=0.10), {}),  # both
    "flat":         (dict(head="flat"), {}),          # Flatten instead of global average pooling: keeps frequency position
    "lr2e3":        ({}, dict(lr=2e-3)),              # peak learning rate 2e-3 instead of 1e-3
}
ROUND3_SEEDS = [42, 43]                               # add 44 for the promising ones
for tag, (mcfg, _) in ROUND3.items():
    m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24, **mcfg)
    print(f"{tag:13s} trainable params {sum(int(np.prod(w.shape)) for w in m.trainable_weights):,}")'''),
md("Run the missing runs (only when `RUN_ROUND3 = True`); finished runs are skipped"),
code('''if RUN_ROUND3:
    for seed in ROUND3_SEEDS:
        for tag, (mcfg, tcfg) in ROUND3.items():
            name = f"r3_{tag}_s{seed}"
            if os.path.exists(os.path.join(OUT, f"{name}.json")):
                print(name, "already done"); continue
            print(time.strftime("%H:%M:%S"), "training", name, flush=True)
            set_seed(seed)
            m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24, **mcfg)
            train(m, X, y, tr, va, epochs=30, tag=name, **tcfg)
            np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))'''),
md("Results: paired differences with d2 and accuracy by image group *(groups use `elong_all` from 4.10)*"),
code('''def r3(tag, seed, key="final_val_acc"):
    path = os.path.join(OUT, f"r3_{tag}_s{seed}.json")
    return json.load(open(path))[key] if os.path.exists(path) else np.nan

d2 = {s: json.load(open(os.path.join(OUT, f"depth_d2_s{s}.json")))["final_val_acc"] for s in ROUND3_SEEDS}
diff = pd.DataFrame({tag: {s: 100 * (r3(tag, s) - d2[s]) for s in ROUND3_SEEDS} for tag in ROUND3}).T
summary3 = pd.DataFrame({"val acc (mean)": {t: np.nanmean([r3(t, s) for s in ROUND3_SEEDS]) for t in ROUND3},
                         "train acc (mean)": {t: np.nanmean([r3(t, s, "final_train_acc") for s in ROUND3_SEEDS]) for t in ROUND3}})
summary3 = summary3.join(diff.add_prefix("diff vs d2, seed ")).assign(**{"mean diff (points)": diff.mean(1)})
summary3.loc["d2 (reference)", "val acc (mean)"] = np.mean(list(d2.values()))
display(summary3.round(3))

ev = elong_all[va]
groups3 = {"digit 1 (>= 2.5)": ev >= 2.5, "mixed (2.0-2.5)": (ev >= 2.0) & (ev < 2.5), "clean digits (< 2.0)": ev < 2.0}
p3 = {f"{t}, seed {s}": np.load(os.path.join(OUT, f"r3_{t}_s{s}_valpred.npy"))
      for t in ROUND3 for s in ROUND3_SEEDS if os.path.exists(os.path.join(OUT, f"r3_{t}_s{s}_valpred.npy"))}
if "base_model" not in globals():
    base_model = keras.models.load_model(next(os.path.join(SUB, f) for f in os.listdir(SUB) if f.endswith("_project1_model.keras")))
p3 = {"d2, seed 42 (submitted model)": base_model.predict(X[va], verbose=0).argmax(1), **p3}
by_group3 = pd.DataFrame({n: {g: np.mean(p[m] == y[va][m]) for g, m in groups3.items()} for n, p in p3.items()}).T
by_group3.columns = [f"{g} (n={int(m.sum())})" for g, m in groups3.items()]
print("Validation accuracy by image group:"); display(by_group3.round(3))''')]

C += [md("### 4.12 Round 4: building on the Flatten head\nWeight averaging (EMA), less dropout, and a radius input channel (CoordConv). "
         "Compared pairwise with d2 and with `flat` from round 3 (same seed)."),
md("Configurations"),
code('''ROUND4 = {   # tag: (model changes, training changes); d2 backbone
    "flat_ema":    (dict(head="flat"), dict(ema=True)),          # exponential moving average of the weights (momentum 0.99)
    "flat_drop01": (dict(head="flat", drop=0.1), {}),            # dropout 0.1 instead of 0.3
    "coord_flat":  (dict(head="flat", coords=True), {}),         # + radius (= frequency) input channel
}
ROUND4_SEEDS = [42, 43]
for tag, (mcfg, _) in ROUND4.items():
    m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24, **mcfg)
    print(f"{tag:12s} trainable params {sum(int(np.prod(w.shape)) for w in m.trainable_weights):,}")'''),
md("Run the missing runs (only when `RUN_ROUND4 = True`); finished runs are skipped"),
code('''if RUN_ROUND4:
    for seed in ROUND4_SEEDS:
        for tag, (mcfg, tcfg) in ROUND4.items():
            name = f"r4_{tag}_s{seed}"
            if os.path.exists(os.path.join(OUT, f"{name}.json")):
                print(name, "already done"); continue
            print(time.strftime("%H:%M:%S"), "training", name, flush=True)
            set_seed(seed)
            m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24, **mcfg)
            train(m, X, y, tr, va, epochs=30, tag=name, **tcfg)
            np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))'''),
md("Results: paired differences with d2 and flat, and accuracy by image group *(groups use `elong_all` from 4.10)*"),
code('''def res_json(prefix, tag, seed):
    path = os.path.join(OUT, f"{prefix}{tag}_s{seed}.json")
    return json.load(open(path)) if os.path.exists(path) else None

rows = {}
for tag in ROUND4:
    for s in ROUND4_SEEDS:
        r, d2r, fl = res_json("r4_", tag, s), res_json("depth_", "d2", s), res_json("r3_", "flat", s)
        if r:
            rows[f"{tag}, seed {s}"] = {"val acc": r["final_val_acc"], "train acc": r["final_train_acc"],
                                        "params": r["trainable"],
                                        "diff vs d2 (points)": 100 * (r["final_val_acc"] - d2r["final_val_acc"]) if d2r else np.nan,
                                        "diff vs flat (points)": 100 * (r["final_val_acc"] - fl["final_val_acc"]) if fl else np.nan}
if rows:
    display(pd.DataFrame(rows).T.style.format({"params": "{:,.0f}"}, precision=4))
    ev = elong_all[va]
    groups4 = {"digit 1 (>= 2.5)": ev >= 2.5, "mixed (2.0-2.5)": (ev >= 2.0) & (ev < 2.5), "clean digits (< 2.0)": ev < 2.0}
    p4 = {}
    for prefix, tags in (("r3_", ["flat"]), ("r4_", list(ROUND4))):
        for t in tags:
            for s in ROUND4_SEEDS:
                path = os.path.join(OUT, f"{prefix}{t}_s{s}_valpred.npy")
                if os.path.exists(path):
                    p4[f"{t}, seed {s}"] = np.load(path)
    by_group4 = pd.DataFrame({n: {g: np.mean(p[m] == y[va][m]) for g, m in groups4.items()} for n, p in p4.items()}).T
    by_group4.columns = [f"{g} (n={int(m.sum())})" for g, m in groups4.items()]
    print("Validation accuracy by image group:"); display(by_group4.round(3))
else:
    print("No round-4 results yet: set RUN_ROUND4 = True and run the cell above.")''')]

# ------------------------------------------------------------------ Part 5
C += [md("## 5. Final model\nSame steps as the submission: train (reduced-notebook Cell 1), load the saved `.keras` file (Cell 2), predict letters (Cell 3)."),
md("### 5.1 Train (only when `TRAIN_FINAL = True`) and load the saved model"),
code('''MODEL_PATH = next(os.path.join(SUB, f) for f in os.listdir(SUB) if f.endswith("_project1_model.keras"))
if TRAIN_FINAL:   # runs Cell 1 of the reduced notebook verbatim, saves the .keras file and results/final.json
    os.system(f"{sys.executable} train_final.py")
model = keras.models.load_model(MODEL_PATH)
fin = json.load(open(os.path.join(OUT, "final.json")))
print(os.path.basename(MODEL_PATH), "|", {k: v for k, v in fin.items() if k != "history"})'''),
md("### 5.2 Prediction function (identical to the submission)"),
code('''def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    """(N, 32, 32) float32 in [0, 1] -> (N,) letter labels. Preprocessing is inside the model; inference mode only."""
    X32x32 = np.asarray(X32x32, dtype="float32").reshape(-1, 32, 32)
    probs = model.predict(X32x32, batch_size=512, verbose=0)
    return CLASSES[np.argmax(probs, axis=1)]'''),
md("## 6. Evaluation and error analysis"),
md("### 6.1 Validation report and the held-out test score"),
code('''p_va = model.predict(X[va], verbose=0).argmax(1)
print(classification_report(y[va], p_va, target_names=CLASSES, digits=3))
print(f"Held-out TEST accuracy (evaluated once): {np.mean(predict_fn(X[te]) == CLASSES[y[te]]):.4f}")'''),
md("### 6.2 Confusion matrix, learning curve and misclassified images"), code(take(22, "Validation confusion matrix")),
md("### 6.3 Inference time"), code(take(23, "Inference timing"))]

nb = nbf.v4.new_notebook(); nb.cells = C
prev_path = os.path.join(HERE, "full_notebook.ipynb")      # keep outputs of cells whose code did not change
if os.path.exists(prev_path):
    prev = {c.source: c for c in nbf.read(prev_path, 4).cells if c.cell_type == "code"}
    for c in C:
        if c.cell_type == "code" and c.source in prev:
            c.outputs = prev[c.source].outputs
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "full_notebook.ipynb"))
print("wrote full_notebook.ipynb:", sum(c.cell_type == "code" for c in C), "code cells")
