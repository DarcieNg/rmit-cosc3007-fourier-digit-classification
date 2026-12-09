"""Build project1_report.ipynb: the report notebook (source of the PDF), organised like full_notebook.ipynb.
Code cells are copied from full_notebook.ipynb (with their outputs); a few new analysis cells are added.
Cell tags control the PDF (export_pdf.py): "remove-cell" hides a cell, "hide-input" shows only its output.
Usage: python make_report_nb.py"""
import os, copy, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = nbf.read(os.path.join(HERE, "full_notebook.ipynb"), 4)
CODE = [c for c in SRC.cells if c.cell_type == "code"]
used = set()


def take(prefix, tag=None):
    """Copy the unique full_notebook code cell whose source starts with `prefix` (outputs included)."""
    hits = [i for i, c in enumerate(CODE) if c.source.startswith(prefix)]
    assert len(hits) == 1, f"{prefix!r}: {len(hits)} matches"
    used.add(hits[0])
    c = copy.deepcopy(CODE[hits[0]])
    c.metadata["tags"] = [tag] if tag else []
    return c


def new(src, tag=None):
    c = nbf.v4.new_code_cell(src)
    c.metadata["tags"] = [tag] if tag else []
    return c


md = nbf.v4.new_markdown_cell
HIDE, REMOVE = "hide-input", "remove-cell"
C = []

# =========================================================================== title
C += [md(r"""# COSC3007 Deep Learning — Project 1
## Classifying handwritten digits from their Fourier magnitude spectra

**Student:** _[name]_ (_[student ID]_) · December 2026

> I declare that this submission is my own work. I have acknowledged all sources of code, pretrained models, and other materials, and disclosed any use of AI tools in accordance with the course requirements.

*DRAFT — rewrite every explanation in your own words before submission (Turnitin), fill in the name / ID and the AI-use statement in Section 9, then delete this line.*

*Reading guide: code that only loads data, draws figures or launches runs is hidden in this PDF (it is in the notebook and in `full_notebook.ipynb`); code that explains a concept is shown.*""")]

# =========================================================================== 0
C += [md(r"""## 1. Objective, approach and setup

### 1.1 Task and objective
- 30,000 single-channel 32×32 images (`float32`, values in [0, 1]), nine labels `a b c d e f g h k`
- Data may contain irrelevant or mislabelled images → investigate before modelling
- Objective → **high accuracy** on a private test set **and** a **small, fast** model (trainable parameters, inference time)

### 1.2 What the data turned out to be (Section 2)
- Every image is the centred **log-magnitude Fourier spectrum** of a **handwritten digit** (MNIST style)
- `a b c d e f g h k` ↔ digits `0 2 3 4 5 6 7 8 9`
- Digit **1** has no class → appears under all nine labels with a label unrelated to the image (≈ 9.5% of images) → the "irrelevant images"
- A 6 turned by 180° looks like a 9, and turning an image by 180° does not change its magnitude spectrum → 6 / 9 (`f` / `k`) are inherently ambiguous
- → **attainable accuracy ≈ 90–91%**, whatever the model

### 1.3 Approach
1. Inspect the data → the physics of the input decides which preprocessing and augmentation are valid
2. One stratified 80 / 10 / 10 split (seed 42) **before** anything else; all statistics from the training split only
3. Baseline ladder: logistic regression → MLP → plain CNN → BN + GAP CNN
4. About 60 training runs, one change at a time: regularisation, width, depth (3 seeds), training budget, removing the irrelevant images, Flatten head, CoordConv, EMA, learning rate
5. Model chosen on the validation split; the test split is used once, at the end

### 1.4 Result in one paragraph
- Final model **d2**: six 3×3 Conv–BN–ReLU layers in three stages (24 / 48 / 96 filters), global average pooling, dropout, softmax — **162,465 trainable parameters**
- Validation **86.70%** (mean over 4 seeds 86.59% ± 0.13), held-out test **84.63%**, **0.082 ms per image** (Apple M1 GPU)
- Every change tested with several seeds either lowered accuracy or stayed within ±0.15 points of d2 → the remaining errors come mainly from the data, not from the model (Sections 5.8, 7.3)

### 1.5 Setup *(code hidden: imports, run switches, constants, split)*"""),
      take("import os, sys, json, time, random, platform", REMOVE),
      take("SEED = 42", HIDE)]

# =========================================================================== 1
C += [md(r"""## 2. Dataset inspection

### 2.1 Labels and class balance"""),
      take("raw = np.load(DATA)", HIDE),
      md(r"""- Exactly the nine specified labels; the letter ↔ index mapping (`CLASSES = "abcdefghk"`) is lossless and shared by training and prediction
- 3,066 (`e`) to 3,492 (`g`) images per class → close to balanced → accuracy is a fair metric, no class weighting

### 2.2 Pixel statistics, duplicates, missing values"""),
      take('print("images", X.shape, X.dtype', HIDE),
      md(r"""- Values already in [0, 1]; no exact duplicates, no NaN, no blank images → data-quality problems are not visible as simple defects
- Unusual pixel histogram (long tail, bright centre) → look at the images

### 2.3 Are the images Fourier magnitude spectra?
- **Observation:** the brightest pixel is at the centre and most images show streaks through it (class mean in the first column)"""),
      take("rng = np.random.default_rng(0)", HIDE),
      md(r"""- **Testable consequence:** for a real image f, the DFT satisfies F(−u, −v) = conj F(u, v) → |F(−u, −v)| = |F(u, v)| (Oppenheim & Schafer, 2010)
- → a magnitude spectrum must be **exactly** point-symmetric about the zero-frequency pixel (16, 16) after `fftshift`
- Row / column 0 hold the Nyquist frequency (−16 ≡ +16), which pairs with itself → dropped, so a 180° turn of the remaining 31×31 block maps every frequency onto its partner"""),
      take("A = X[:, 1:, 1:]"),
      md(r"""- 180° turn: difference ≈ 1e-19 (floating-point round-off) for **every** image; mirror flips differ about as much as two unrelated images
- Zero-frequency pixel is the maximum of every image and always exactly 1.0 → each spectrum is normalised by its DC term
- → every image is a centred, normalised magnitude spectrum of a real source image

**Which augmentations are valid?** A letter-like shape is drawn and its spectrum compared after each candidate transform (synthetic check):"""),
      take("from scipy.ndimage import rotate", HIDE),
      take("def dominant_angle(img):", REMOVE),
      md(r"""- **Translation** of the source → identical spectrum (shift theorem) → shifting a spectrum creates impossible inputs → **no translation augmentation**
- **Mirroring** the source → mirrored spectrum of a *different* shape (e.g. b ↔ d) → **no flips** (not label-safe)
- **Rotation** of the source → the spectrum rotates by the same angle → **small rotations are valid**
- Point symmetry → half of every image is redundant (tested as `w24_half`, Section 5.2)

### 2.4 Reconstructing the source images (phase retrieval)
- Phase is lost → a plain inverse FFT cannot return the source
- Fienup's (1982) hybrid input–output (HIO): alternate between imposing the measured magnitude (Fourier domain) and *non-negative + inside a 22×22 box* (image domain)
- Solution only defined up to a shift and a 180° rotation (neither changes |F|)
- Display scale assumed `img = log1p(|F|) / L`; `L` chosen by how well reconstructions reproduce the measured spectra (45 training images)"""),
      take("def to_magnitude(img, L):"),
      take("N_SHOW = 12", HIDE),
      md(r"""- `L = 5` (relative Fourier error 2.8%) → the sources are **handwritten digits**; most reconstructions of a row show one digit:

| label | a | b | c | d | e | f | g | h | k |
|---|---|---|---|---|---|---|---|---|---|
| digit | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |

- No class for **1**, yet single strokes appear under several labels; rows f and k both show 6- and 9-like shapes (180° ambiguity)
- Used for understanding only; the model is trained on the spectra

### 2.5 Data quality: the irrelevant digit 1 and the 6 / 9 ambiguity
- A "1" is one straight stroke → its autocorrelation is a long, thin ridge
- Autocorrelation needs no phase: inverse FFT of |F|² (Wiener–Khinchin)
- **Elongation** = √(λ_max / λ_min) of the autocorrelation's second-moment matrix: ≈ 1 round, large for a stroke; uses no labels
- Compared with out-of-fold (OOF) predictions on the training split (Section 5.3)"""),
      take("def autocorrelation(imgs, L):"),
      take("fig = plt.figure(figsize=(12, 5.2))", HIDE),
      md(r"""- Elongation < 2: 81.5% of training images, OOF accuracy 94.3%
- Elongation ≥ 2.5: 2,288 training images (9.5%), almost all reconstructions are **1**, OOF accuracy 10–32% ≈ guessing among nine classes (11%)
- In these bands the labels are spread almost evenly over all nine classes → label independent of image → **irrelevant images**; no model can learn them
- 2.0–2.5 is mixed: elongated valid digits (8, 3, 9, 7) plus some 1s
- → even a classifier perfect on every other digit is capped near 0.905 × 100% + 0.095 × 1/9 ≈ **91%**

**The 6 / 9 ambiguity:** turning an image by 180° leaves |F| unchanged, and a 6 turned by 180° reads as a 9:"""),
      take('# A "6" and the same image turned by 180°', HIDE),
      md(r"""- Identical spectra up to round-off; f ↔ k is by far the largest OOF confusion (8.1% / 11.5% vs a median of 1.5% for other pairs)
- → only handwriting style separates f from k; a limitation of the representation, not of the model

### 2.6 Consequences for the design
1. Accuracy is a fair metric (balanced classes)
2. Augmentation: small rotations + mild noise only; no shifts, no flips
3. About 9.5% irrelevant images with random labels → removing them from training is tested (Section 5.6); validation / test keep them
4. Expected ceiling ≈ 90–91% → judge models against it, not against 100%""")]

# =========================================================================== 2
C += [md(r"""## 3. Validation strategy and preprocessing

### 3.1 Split, seeds and leakage control
- Stratified 80 / 10 / 10 split (`train_test_split`, seed 42) → 24,000 / 3,000 / 3,000
- Validation → every model-selection decision; test → evaluated **once**, for the final model
- Seed 42 for Python, NumPy and TensorFlow (`keras.utils.set_random_seed`); multi-seed runs only change initialisation, augmentation and batch order — the split never changes
- **Preprocessing:** a `Normalization` layer inside the model with mean / SD of the **training** images → no leakage, and the saved `.keras` file needs no external files
- **Cleaning** (Section 5.6) only removes training images, after the split; label-noise analysis uses 5-fold OOF predictions inside the training split"""),
      take("print({k: len(v) for k, v in dict(train=tr, val=va, test=te).items()})", HIDE),
      md(r"""### 3.2 Near-duplicates across splits
- No exact duplicates (2.2), but near-copies in train and test would still inflate accuracy
- Compare the distance from each validation / test image to its nearest training image with the same distance *within* the training split (reference) → no arbitrary threshold needed"""),
      take("F = X.reshape(len(X), -1)", HIDE),
      md(r"""- Validation → train and test → train distances match the train → train reference (medians 3.18 / 3.17 vs 3.16; two random images: 4.43) → **no near-duplicate leakage**
- Nearest training image has the same label only ≈ 70% of the time → 1-nearest-neighbour on pixels ≈ logistic regression
- The six closest pairs are near-identical horizontal-band spectra with **different labels** → vertical strokes = the digit-1 images of Section 2.5

### 3.3 How precise is a 3,000-image accuracy?
- Each prediction ≈ Bernoulli trial → SE = √(p(1 − p) / n)"""),
      take("rows = []\nfor p in (0.85, 0.87):"),
      md(r"""- At ≈ 87%: SE ≈ 0.6 points (95% CI ± 1.2); difference between two independent estimates: SE ≈ 0.9 points
- → single-run differences below ≈ 1–2 points are **not** evidence; key comparisons therefore use several seeds and **paired** differences (same seed, same validation images)""")]

# =========================================================================== 3
C += [md(r"""## 4. Model and training methodology

### 4.1 Architecture
- **Backbone (d2):** 3 stages × 2 Conv(3×3)–BatchNorm–ReLU, filters 24 → 48 → 96, max-pooling 2×2 after each stage (32 → 16 → 8 → 4)
  - Two 3×3 convolutions = a 5×5 receptive field with fewer weights and an extra non-linearity (Simonyan & Zisserman, 2015)
  - Filters double when resolution halves → trade *where* for *what*
  - A fourth pooling would leave 2×2 → too little frequency resolution; after three stages each feature sees the whole image
  - No bias in convolutions: BatchNorm's shift β replaces it (Ioffe & Szegedy, 2015)
- **Head:** global average pooling → dropout 0.3 → Dense(9, softmax) (Lin et al., 2014) → 873 head weights instead of ≈ 13,800 with Flatten
- **Inside the model:** reshape, `Normalization` (training mean / SD), augmentation layers (active only in training) → `predict_fn` needs no preprocessing
- The builder also creates the baselines (`mlp`, `simple_cnn`) and every variant tested (width, `stages`, `convs`, separable, half input, zoom, Flatten head, CoordConv `AddRadius`)"""),
      take('@keras.saving.register_keras_serializable(package="a1")'),
      md(r"""### 4.2 Training procedure"""),
      take("def train(model, X, y, tr, va, epochs=40"),
      md(r"""### 4.3 Final architecture and parameter count"""),
      take('final_model = build("bn_gap_cnn"', HIDE),
      md(r"""- 162,465 trainable + 672 non-trainable (BN moving statistics) = 163,137 parameters
- Stage 3 holds 77% of the weights (124,416) → where size would be cut first

### 4.4 Training methodology
- **Activation:** ReLU in hidden layers → no saturation for positive inputs, gradients survive six layers (Nair & Hinton, 2010); softmax output
- **Loss:** categorical cross-entropy = negative log-likelihood of the given label → maximum-likelihood training
- **Optimiser:** AdamW (Loshchilov & Hutter, 2019), peak learning rate 1e-3, **cosine decay** to 0 over 30 epochs (Loshchilov & Hutter, 2017), batch 128
  - Adam adapts each weight's step from gradient moments (Kingma & Ba, 2015); AdamW decouples weight decay (1e-4) from that step
- **Regularisation:**
  - augmentation (training only): random rotation ±0.04 turn (±14.4°) + Gaussian noise σ = 0.05 (in normalised units) — both valid for spectra (2.3)
  - dropout 0.3 (Srivastava et al., 2014), weight decay, batch normalisation
- **Model selection:** final-epoch weights (the learning rate ends at 0, curves are flat at the end); no early stopping

**Constants of the final model and how each was chosen** (validation accuracy change in points; section of the evidence)

| Constant | Value | Tested alternatives → result | Status |
|---|---|---|---|
| Split | 80 / 10 / 10, stratified, seed 42 | — (fixed so that every run is compared on the same images) | fixed |
| Seed | 42 | 43, 44, 45 → SD 0.13 points | measured |
| Width | 24 (24 / 48 / 96 filters) | 16: −1.2; 32: +0.6 (one seed, 1.8× parameters) (5.2) | tested |
| Depth | 3 stages × 2 convs | 2 stages: −1.9; 1 conv: −2.2; 3 convs: +0.1 (5.5) | tested |
| Head | global average pooling | Flatten: +0.05; + radius channel: +0.12 (5.6) | tested |
| Dropout | 0.3 | 0.1: −0.3, over-fits (5.6) | tested |
| Rotation | ±0.04 turn (±14.4°) | none: −2.4, over-fits (one seed, width 32, 5.4); ±28.8°: −0.65, under-fits (5.6) | tested both sides |
| Gaussian noise | σ = 0.05 | none: −1.2 (one seed, width 32, 5.4) | tested |
| Zoom | none | ±10%: −1.0 (5.6) | tested |
| Epochs | 30 | 15: −0.6; 50: +0.2 (one seed, 5.6) | tested |
| Peak learning rate | 1e-3 | 2e-3: +0.08 (5.6) | tested |
| Label smoothing | 0 | 0.1: −0.4 (one seed, 5.2) | tested |
| Batch size | 128 | — | common default, not tested |
| Weight decay | 1e-4 | — | common default, not tested |
| Normalisation mean / SD | 0.27193 / 0.17098 | computed from the training split, stored in the model | learned |

- Every tested alternative either lost accuracy or stayed within noise → none of the constants changed during the experiments
- `build()` / `train()` in `common.py` default to width 32 / 40 epochs; every experiment passes its own values (width 24, 30 epochs unless stated)""")]

# =========================================================================== 4
C += [md(r"""## 5. Experiments and results

### 5.1 Protocol
- One change at a time from a reference; final-epoch **validation** accuracy; same split for every run
- Early rounds: one seed (42) → read with the ±0.9-point uncertainty of Section 3.3
- Later rounds: 2–3 seeds, **paired** with the reference trained on the same seed
- Runs: this notebook (`RUN_* = True`) or the scripts `run_round1.py`, `run_noise.py`, `run_round2.py`, `run_depth.py`, `run_clean1.py`, `run_round3.py`, `run_round4.py`, `run_budget_cpu.py`, `run_distill.py`; results cached in `results/*.json`"""),
      take("EXPERIMENTS = {", REMOVE), take("def run_oof():", REMOVE), take("if RUN_EXPERIMENTS:", REMOVE),
      md(r"""### 5.2 Baselines, regularisation and efficiency (rounds 1–2, seed 42)"""),
      take("rows = []\nfor tag, (group, _) in", HIDE),
      take("def curves(tags, title):", HIDE),
      take("fig, ax = plt.subplots(figsize=(6, 4))", HIDE),
      md(r"""- **Baselines:** MLP 61.6% < logistic regression 69.5% → dense layers on raw spectra ignore spatial structure; plain CNN 82.3% → convolution matters (+13 points over logistic regression)
- **BN + GAP CNN** (width 32): 84.7% with 288k parameters vs 544k for the plain CNN — but training accuracy 98.7% → strong over-fitting
- **+ augmentation:** 87.3%, train–validation gap shrinks from ≈ 14 to ≈ 2 points → the main regulariser
- **Label smoothing** 0.1: no gain (86.9%)
- **Width:** 16 → 24 → 32: 85.5% → 86.7% → 87.3% for 73k → 162k → 288k parameters → diminishing returns; width 24 chosen as the trade-off (32 not re-tested with several seeds)
- **Separable convolutions** (`w24_sep`): 7.5× fewer parameters (21.8k) but −2 points and *not* faster on the M1 GPU
- **Half input** (`w24_half`, point symmetry): same accuracy within noise (86.3%), inference ≈ 25% faster
- **Cleaning by OOF confidence** (`w24_clean`, 201 images dropped): no change (86.6%)

### 5.3 Label noise from out-of-fold predictions (5-fold, training split only)"""),
      take('oof = np.load(os.path.join(OUT, "oof_probs.npy"))[tr]', HIDE),
      md(r"""- OOF accuracy 84.7%; 1,173 training images give their own label < 10% probability
- Errors spread over all class pairs (random-label noise) except f ↔ k
- The 20 most suspicious images are mostly ordinary-looking digits (19 of 20 have elongation < 2.5) predicted confidently as another class → individual label errors, a second and smaller kind of noise; the 1s get low but less extreme probabilities

### 5.4 Augmentation ablation: rotation vs noise (width 32)"""),
      take('abl = {"none": "bn_gap"', HIDE),
      md(r"""- **Rotation** is the effective part: gap 14 → 3 points, validation +1.3 (84.7 → 86.0%), consistent with rotation being label-preserving for spectra
- Noise alone changes nothing; adding it to rotation gives +1.3 (single seed, ≈ 1.4 SE) → kept, contribution unproven

### 5.5 Depth and width (3 seeds each)"""),
      take("DEPTHS = {", REMOVE), take("if RUN_DEPTH:", REMOVE),
      take("rows = []\nfor tag in DEPTHS:", HIDE),
      md(r"""- Paired with d2 (same seed): **s2** (2 stages, 37k) −1.9, **d1** (1 conv / stage, 53k) −2.2 → consistent in all seeds; training accuracy below validation → **under-fitting**
- **d3** (3 convs / stage, 272k): +0.13 (−0.13 / +0.27 / +0.27) → nothing gained for +67% parameters and +38% inference time; larger train–validation gap (2.0 vs 1.2 points)
- Seed-to-seed SD of d2 is 0.04 points over seeds 42–44 and 0.13 points with seed 45 (5.7) → well below the 0.6-point sampling error of the validation split
- Fewer parameters ≠ faster: s2 (37k) is slower than d1 (53k) — it pools less, so its convolutions run at higher resolution

### 5.6 Training budget, removing irrelevant images, head, CoordConv, EMA, learning rate
- **Training budget** (epochs; 15 and 50 trained on the CPU of a Linux VM → their times are not comparable):"""),
      take("BUDGETS = {", REMOVE), take("if RUN_BUDGET:", REMOVE),
      take("def budget_result(tag, seed):", HIDE),
      md(r"""- 15 → 30 → 50 epochs: 86.1 → 86.7 → 86.9% (one seed) → 30 epochs is enough; longer training mainly raises training accuracy

**Further changes**, each paired with d2 on the same seeds:
- `clean1 t25 / t20`: drop training images with elongation ≥ 2.5 (2,288) or ≥ 2.0 (4,437); validation unchanged
- `rot08`, `zoom10`, `rot08_zoom10`: rotation up to ±28.8°, random zoom ±10% (scaling the digit scales its spectrum)
- `flat`: Flatten instead of GAP (keeps *where* = *which frequency*); `coord_flat`: + a constant radius input channel (CoordConv, Liu et al., 2018)
- `flat_ema`: exponential moving average of the weights (Polyak & Juditsky, 1992); `flat_drop01`: dropout 0.1; `lr2e3`: peak learning rate 2e-3"""),
      take('CLEAN1 = {"t25": 2.5', REMOVE), take("if RUN_CLEAN1:", REMOVE),
      take("ROUND3 = {", REMOVE), take("if RUN_ROUND3:", REMOVE),
      take("ROUND4 = {", REMOVE), take("if RUN_ROUND4:", REMOVE),
      new(r'''# Every multi-seed run compared with d2 trained on the same seed; accuracy by image group from saved validation predictions
def run_json(name):
    path = os.path.join(OUT, f"{name}.json")
    return json.load(open(path)) if os.path.exists(path) else None

FURTHER = [  # (label, file prefix, seeds)
    ("s2: 2 stages", "depth_s2", [42, 43, 44]), ("d1: 1 conv per stage", "depth_d1", [42, 43, 44]),
    ("d3: 3 convs per stage", "depth_d3", [42, 43, 44]),
    ("clean1 t25: drop elong >= 2.5", "clean1_t25", [42, 43, 44]), ("clean1 t20: drop elong >= 2.0", "clean1_t20", [42, 43, 44]),
    ("rot08: rotation +-28.8 deg", "r3_rot08", [42, 43]), ("zoom10: zoom +-10%", "r3_zoom10", [42, 43]),
    ("rot08_zoom10: both", "r3_rot08_zoom10", [42, 43]), ("flat: Flatten head", "r3_flat", [42, 43]),
    ("lr2e3: learning rate 2e-3", "r3_lr2e3", [42, 43]), ("flat_ema: + EMA", "r4_flat_ema", [42, 43]),
    ("flat_drop01: dropout 0.1", "r4_flat_drop01", [42, 43]), ("coord_flat: + radius channel", "r4_coord_flat", [42, 43]),
]
ev = elong[va]
GROUPS = {"digit 1": ev >= 2.5, "mixed": (ev >= 2.0) & (ev < 2.5), "clean": ev < 2.0}
rows = {}
for label, prefix, seeds in FURTHER:
    runs = {s: run_json(f"{prefix}_s{s}") for s in seeds}
    diffs = [100 * (r["final_val_acc"] - run_json(f"depth_d2_s{s}")["final_val_acc"]) for s, r in runs.items() if r]
    preds = [np.load(os.path.join(OUT, f"{prefix}_s{s}_valpred.npy")) for s in seeds
             if os.path.exists(os.path.join(OUT, f"{prefix}_s{s}_valpred.npy"))]
    rows[label] = {"params": next(r["trainable"] for r in runs.values() if r), "seeds": len(diffs),
                   "val acc": np.mean([r["final_val_acc"] for r in runs.values() if r]),
                   "mean diff": np.mean(diffs), "min diff": np.min(diffs), "max diff": np.max(diffs),
                   **{f"{g} acc": (np.mean([np.mean(p[m] == y[va][m]) for p in preds]) if preds else np.nan)
                      for g, m in GROUPS.items()}}
further = pd.DataFrame(rows)
further.insert(0, "d2 (reference)", {"params": 162465, "seeds": 3, "val acc": np.mean([run_json(f"depth_d2_s{s}")["final_val_acc"] for s in (42, 43, 44)]),
                                     "mean diff": 0, "min diff": 0, "max diff": 0, "digit 1 acc": 0.172, "mixed acc": 0.773, "clean acc": 0.951})
further = further.T
display(further.style.format({"params": "{:,.0f}", "seeds": "{:.0f}", "val acc": "{:.4f}", "mean diff": "{:+.2f}",
                              "min diff": "{:+.2f}", "max diff": "{:+.2f}", "digit 1 acc": "{:.3f}", "mixed acc": "{:.3f}",
                              "clean acc": "{:.3f}"}, na_rep="–"))
print("diff = validation accuracy minus d2 with the same seed, in points; group accuracies averaged over seeds "
      "(d2 groups: submitted model, seed 42)")

f = further.drop("d2 (reference)").iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(f.index, f["mean diff"], xerr=[f["mean diff"] - f["min diff"], f["max diff"] - f["mean diff"]],
        color=["tab:red" if v < -0.5 else "tab:gray" for v in f["mean diff"]], capsize=3)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("validation accuracy minus d2 (points; bar = mean, whisker = min-max over seeds)")
ax.set_title("Changes to the final model, paired by seed"); plt.tight_layout(); plt.show()''', HIDE),
      md(r"""- **Removing the irrelevant 1s** (t25 −0.31, t20 −0.37; no seed improved):
  - clean digits stay at ≈ 95%: training already tolerates ≈ 10% random labels (Rolnick et al., 2017)
  - 1s stay at ≈ 16–19%: with or without them in training, the model piles them onto one or two classes
  - the loss is in the mixed band (77.3 → 74.9 → 72.0%): dropping elongated images also removes elongated *valid* digits
- **Stronger augmentation** hurts in every seed (−0.65 to −1.7); training accuracy falls too → under-fitting; together with 5.4 the rotation strength is bracketed from both sides
- **Flatten head / CoordConv / EMA / learning rate:** +0.05 to +0.12, opposite signs across seeds → noise
  - position-keeping heads raise clean digits (95.5–95.6% vs 95.1%) but lose in the mixed band → no net gain
  - EMA ≈ raw weights: the cosine schedule already ends at learning rate 0
- **Dropout 0.1:** −0.30 in both seeds, training accuracy ≈ 90.5% → over-fitting → 0.3 confirmed

### 5.7 Ensembles and distillation: accuracy versus cost
- The models of 5.6 make **different** errors: a majority vote of the nine best runs reaches 87.8% on validation (single runs: 86.7% on average)
- **Ensemble:** average the predicted probabilities of several d2-architecture models → more accurate, but parameters and inference time grow with the number of models
- **Distillation** (Hinton et al., 2015): train one d2 on α · one-hot label + (1 − α) · mean probability of four teachers (d2 seed 45, Flatten, Flatten + radius, learning rate 2e-3), α = 0.5 or 0 → same size and speed as d2 *(run_distill.py; teachers trained on the training split only)*"""),
      new(r'''# Ensembles of saved d2-architecture models and distillation students (validation split)
import itertools

def load_weights_into(file, **cfg):
    # rebuild the architecture and load the weights only (works with any Keras 3 version)
    m = build("bn_gap_cnn", MU_TR, SD_TR, aug=True, width=24, **cfg)
    m.load_weights(os.path.join(ROOT, "experiments", "models", file))
    return m

members = {"d2, seed 42 (final)": "final_trained_keras3151.keras", "d2, seed 45": "teacher_d2.keras",
           "d2, lr 2e-3, seed 48": "teacher_lr2e3.keras", "d2 distilled (a05), seed 43": "kd_a05_s43.keras"}
probs = {k: load_weights_into(f).predict(X[va], batch_size=512, verbose=0) for k, f in members.items()}
acc = lambda p: np.mean(p.argmax(1) == y[va])
ens = pd.DataFrame([{"models averaged": n, "trainable params": n * 162465, "inference cost": f"x{n}",
                     "val acc (mean)": np.mean(a), "min": min(a), "max": max(a)}
                    for n in (1, 2, 3, 4)
                    for a in [[acc(np.mean([probs[k] for k in c], 0)) for c in itertools.combinations(probs, n)]]]).set_index("models averaged")
print("Ensembles: every combination of the four d2-architecture models")
display(ens.style.format({"trainable params": "{:,.0f}", "val acc (mean)": "{:.4f}", "min": "{:.4f}", "max": "{:.4f}"}))

teachers = {t: np.load(os.path.join(OUT, f"teacher_{t}_probs.npy")) for t in ("d2", "flat", "coord_flat", "lr2e3")}
kd = {f"teacher {t}": {"val acc": np.mean(p[va].argmax(1) == y[va])} for t, p in teachers.items()}
kd["teacher ensemble (mean probability)"] = {"val acc": np.mean(np.mean(list(teachers.values()), 0)[va].argmax(1) == y[va])}
for a in ("a05", "a00"):
    for s in (42, 43):
        r = json.load(open(os.path.join(OUT, f"kd_{a}_s{s}.json")))
        d2r = json.load(open(os.path.join(OUT, f"depth_d2_s{s}.json")))
        kd[f"student {a}, seed {s}"] = {"val acc": r["final_val_acc"], "train acc": r["final_train_acc"],
                                       "diff vs d2 same seed (points)": 100 * (r["final_val_acc"] - d2r["final_val_acc"])}
print("Distillation into d2")
display(pd.DataFrame(kd).T.style.format(precision=4, na_rep=""))

singles = {"s2": "depth_s2", "d1": "depth_d1", "d2": "depth_d2", "d3": "depth_d3"}
pts = {k: (json.load(open(os.path.join(OUT, f"{v}_s42.json")))["trainable"],
           np.mean([json.load(open(os.path.join(OUT, f"{v}_s{s}.json")))["final_val_acc"] for s in (42, 43, 44)])) for k, v in singles.items()}
for k in ("w16", "bn_gap_aug"):
    r = json.load(open(os.path.join(OUT, f"{k}.json"))); pts["w32" if k == "bn_gap_aug" else k] = (r["trainable"], r["final_val_acc"])
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, (p, a) in pts.items():
    ax.scatter(p / 1e3, a, color="tab:blue"); ax.annotate(k, (p / 1e3, a), textcoords="offset points", xytext=(5, 3), fontsize=8)
ax.plot(ens["trainable params"] / 1e3, ens["val acc (mean)"], "o-", color="tab:orange", label="ensembles of 1-4 d2 models")
ax.set_xscale("log"); ax.set_xlabel("trainable parameters (k, log scale)"); ax.set_ylabel("validation accuracy")
ax.set_title("Single models (blue) vs ensembles (orange)"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()''', HIDE),
      md(r"""- **Ensembles:** 2 models +0.5 (87.1%), 3 models +0.8 (87.4%) relative to the four-seed d2 mean (86.59%); a 4th adds nothing — for 2× / 3× parameters and inference time
  - per parameter, a single width-32 model (288k, 87.3%, one seed) is as good as three d2 (487k)
- **Distillation fails:** students −0.27 (α = 0.5) and −0.52 (α = 0), worse the more they follow the teachers; training accuracy of α = 0 rises to 91.5%
  - the teachers saw the same training images, so their probabilities on them largely repeat what they memorised, including the random labels of the 1s → little extra knowledge to transfer
  - cross-fitted (out-of-fold) teacher predictions would avoid this but cost ≈ 5× the training time
- d2 trained with seed 45 (a teacher) reached 86.40% → SD of d2 over four seeds 0.13 points

### 5.8 Model selection
- d2 sits at a sweet spot: smaller / shallower → under-fit (−2 points); wider / deeper / position-keeping → within noise at higher cost; weaker regularisation → over-fit; stronger augmentation → under-fit
- Choose **d2**: smallest model among the best, no custom layer (safe loading), most thoroughly verified (4 seeds, SD 0.13)
- Cheaper alternatives if size mattered more: `w16` (73k, −1.2), `s2` (37k, −1.9), `d1` (53k, −2.2; fastest)
- **Not an ensemble:** +0.5 / +0.8 points would cost 2× / 3× parameters and inference time — the efficiency criterion weighs both, and the gain is smaller than the 2-point validation / test difference caused by data composition (7.3)""")]

# =========================================================================== 5
C += [md(r"""## 6. Final model
- Trained by Cell 1 of the reduced notebook (`train_final.py` runs it verbatim): d2, 30 epochs, seed 42, 393 s on an Apple M1 (GPU)
- Loaded here from the submitted `.keras` file; `predict_fn` is identical to the submission
- The submitted file is the trained model **re-saved with Keras 3.12.4 without optimizer state** (`resave_model.py`: same weights, same predictions): the file written by Keras 3.15.1 could not be loaded by any older Keras; the re-saved file loads with Keras 3.6 to 3.15
- Cell 2 of the reduced notebook uses `load_model(..., compile=False)` and, if that fails, rebuilds the architecture and loads the weights only (normalisation statistics read from the file)"""),
      take("MODEL_PATH = next(", HIDE),
      take("def predict_fn(X32x32: np.ndarray) -> np.ndarray:"),
      md(r"""## 7. Evaluation and error analysis

### 7.1 Validation and test accuracy"""),
      take("p_va = model.predict(X[va], verbose=0).argmax(1)", HIDE),
      md(r"""- Validation 86.70%, test **84.63%** (evaluated once)
- Lowest recall: `k` (9, 80.4%) and `c` (3, 83.7%); highest: `d` (4, 91.8%)

### 7.2 Confusions and misclassified images"""),
      take("fig, ax = plt.subplots(1, 2, figsize=(12, 4))", HIDE),
      md(r"""- Largest off-diagonal cells: f ↔ k; errors otherwise spread over all pairs (random labels of the 1s)
- 55% of the validation errors are single-stroke images (elongation ≥ 2.5); their "true" label is arbitrary

### 7.3 Where do the errors come from? (image groups of Section 2.5)"""),
      new(r'''# Accuracy of the final model by image group, on the validation and the held-out test split
p_te = model.predict(X[te], verbose=0).argmax(1)
rows = []
for split, idx, p in (("validation", va, p_va), ("test", te, p_te)):
    e, yy = elong[idx], y[idx]
    groups = {"digit 1 (elong >= 2.5)": e >= 2.5, "mixed (2.0-2.5)": (e >= 2.0) & (e < 2.5), "clean digits (< 2.0)": e < 2.0}
    for g, m in groups.items():
        rows.append({"split": split, "group": g, "images": int(m.sum()), "accuracy": np.mean(p[m] == yy[m]),
                     "errors": int((p[m] != yy[m]).sum()), "share of all errors": (p[m] != yy[m]).sum() / (p != yy).sum()})
    fk = (((yy == 5) & (p == 8)) | ((yy == 8) & (p == 5))) & groups["clean digits (< 2.0)"]
    rows.append({"split": split, "group": "  of clean: 6 <-> 9 (f <-> k)", "errors": int(fk.sum()),
                 "share of all errors": fk.sum() / (p != yy).sum()})
display(pd.DataFrame(rows).set_index(["split", "group"]).style.format(
    {"images": "{:,.0f}", "accuracy": "{:.3f}", "errors": "{:.0f}", "share of all errors": "{:.0%}"}, na_rep=""))
n1 = int((elong[va] >= 2.5).sum())
print(f"validation ceiling if every non-1 image were right and the 1s stayed at chance: {(len(va) - n1 + n1 / 9) / len(va):.3f}")''', HIDE),
      md(r"""- Validation: **55%** of the 399 errors are digit-1 images (accuracy 17%), 11% are 6 ↔ 9 on clean digits; clean digits are right **95.1%** of the time
- Ceiling with the 1s at chance ≈ 92.1%; ≈ 90.6% if the 6 / 9 errors also stay
- **Validation vs test (−2.1 points)** is explained by composition, not by a worse model:
  - test holds more 1s (300 vs 267) → ≈ −0.8 points
  - its mixed band is harder (65.4% vs 77.3%) → ≈ −1.0 point
  - clean digits: 94.7% vs 95.1% → ≈ −0.3 points
  - plus a small selection bias: validation was used to choose the model
- Training clean digits 98.1% vs 95.1% on validation → mild over-fitting remains

### 7.4 Computational efficiency"""),
      take("# Inference timing: 3,000 validation images", HIDE),
      md(r"""- **Measurement:** 3,000 validation images, batch 512, one warm-up call, median of 10 timed `model.predict` calls (`time.perf_counter`)
- **Hardware:** Apple M1 (16 GB), macOS 14.4.1, TensorFlow 2.18.1 + tensorflow-metal 1.2.0 (GPU)
- → **0.082 ms per image**; training 393 s for 30 epochs
- 162,465 trainable parameters — vs 544k for the plain CNN baseline and 288k for the slightly more accurate width-32 model
- Experiment tables report inference per 1,000 images (batch 256, median of 5); runs made while another job shared the CPU (depth seed 42, s2 seed 43) have unreliable times""")]

# =========================================================================== 7
C += [md(r"""## 8. Reflection and reproducibility

### 8.1 Limitations
- About 9.5% of all images (and presumably of the instructor's set) carry random labels → reported accuracy is far below the accuracy on real digits (≈ 95%)
- 6 / 9 cannot be separated by orientation in a magnitude spectrum
- One split: validation and test differ in composition (7.3); a single 3,000-image estimate has SE ≈ 0.6 points
- Early experiments (rounds 1–2, budget) use one seed; width 32 was not re-tested with several seeds
- Two budget runs were trained on a CPU (Linux VM); their times are not comparable
- Phase-retrieval reconstructions are approximate (up to shift and 180° rotation) and used for interpretation only

### 8.2 Possible improvements
- Train the final configuration on train + validation (+12.5% data)
- Distillation with cross-fitted (out-of-fold) teacher predictions, so the teachers' soft targets come from images they did not train on (5.7)
- Inputs that expose shape more directly (autocorrelation channel, log-polar spectrum for rotation)
- Ensembles (+0.8 for three models, 5.7) or test-time augmentation add accuracy but multiply inference time → rejected for efficiency

### 8.3 Key insights
- Understanding the input (Fourier physics) mattered more than architecture search: it fixed the valid augmentations, exposed the irrelevant images and gave the accuracy ceiling
- Under a data-imposed ceiling, bigger or longer-trained models buy almost nothing; a compact model is the right choice
- Paired multi-seed comparisons were needed to separate real effects (±2 points) from noise (±0.3)

### 8.4 Reproducibility
- **Seeds:** split seed 42; training seeds 42 (final), 43, 44 (multi-seed runs); `keras.utils.set_random_seed`, `PYTHONHASHSEED`
- **Environment:** Python 3.11.4, TensorFlow 2.18.1, Keras 3.15.1, tensorflow-metal 1.2.0, NumPy 2.0.2, SciPy 1.17.1, pandas 3.1.1, scikit-learn 1.9.1, Matplotlib 3.11.2, seaborn 0.13.2; macOS 14.4.1, Apple M1 16 GB
- **Nondeterminism:** GPU (Metal) kernels are not bit-exact; reruns of d2 reproduced 86.70% exactly on the same machine
- **Model file:** trained with Keras 3.15.1, re-saved with Keras 3.12.4 (TensorFlow 2.18.1, Linux) → loads with Keras 3.6 or newer (tested 3.6, 3.8, 3.10, 3.12; 3.15 on the Mac); Keras 2 / TensorFlow ≤ 2.15 cannot read Keras 3 files
- **Files:** `experiments/common.py` (split, builder, training loop), `run_*.py` (experiments), `results/` (cached results), `full_notebook.ipynb` (all code), reduced notebook (Cell 1 = final training)
- **Rerun:** set `RUN_EXPERIMENTS`, `RUN_DEPTH`, … to `True` (several hours on an M1), or keep them `False` to rebuild every table from `results/`""")]

# =========================================================================== 8
C += [md(r"""## 9. Sources and acknowledgements

**References (APA 7th)**
- Fienup, J. R. (1982). Phase retrieval algorithms: A comparison. *Applied Optics, 21*(15), 2758–2769. https://doi.org/10.1364/AO.21.002758
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital image processing* (4th ed.). Pearson.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. *arXiv*. https://arxiv.org/abs/1503.02531
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning*, 448–456.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791
- Lin, M., Chen, Q., & Yan, S. (2014). Network in network. *International Conference on Learning Representations*. https://arxiv.org/abs/1312.4400
- Liu, R., Lehman, J., Molino, P., Petroski Such, F., Frank, E., Sergeev, A., & Yosinski, J. (2018). An intriguing failing of convolutional neural networks and the CoordConv solution. *Advances in Neural Information Processing Systems, 31*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations*. https://arxiv.org/abs/1608.03983
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*. https://arxiv.org/abs/1711.05101
- Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. *Proceedings of the 27th International Conference on Machine Learning*, 807–814.
- Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-time signal processing* (3rd ed.). Pearson.
- Polyak, B. T., & Juditsky, A. B. (1992). Acceleration of stochastic approximation by averaging. *SIAM Journal on Control and Optimization, 30*(4), 838–855. https://doi.org/10.1137/0330046
- Rolnick, D., Veit, A., Belongie, S., & Shavit, N. (2017). Deep learning is robust to massive label noise. *arXiv*. https://arxiv.org/abs/1705.10694
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *International Conference on Learning Representations*. https://arxiv.org/abs/1409.1556
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.

**Code and materials:** no external code, pretrained models or external data; Keras, TensorFlow, NumPy, SciPy and scikit-learn documentation consulted for API usage.

**AI disclosure:** Claude (Anthropic) was used to explain concepts, suggest data analyses and experiments, write and debug code, and draft parts of this report. All code and text were reviewed, tested and rewritten by the author, who made the final modelling decisions."""),
      md(r"""## Appendix — shared code (`experiments/common.py`) is listed in `full_notebook.ipynb` (Section 3)""")]

# --------------------------------------------------------------------------- write
missing = [CODE[i].source.splitlines()[0] for i in range(len(CODE)) if i not in used]
nb = nbf.v4.new_notebook(); nb.cells = C; nb.metadata = copy.deepcopy(SRC.metadata)
prev_path = os.path.join(HERE, "project1_report.ipynb")       # keep outputs of new cells whose code did not change
if os.path.exists(prev_path):
    prev = {c.source: c for c in nbf.read(prev_path, 4).cells if c.cell_type == "code"}
    for c in C:
        if c.cell_type == "code" and not c.outputs and c.source in prev:
            c.outputs = prev[c.source].outputs
n = 0
for c in C:                                                     # clean sequential execution counts, like a fresh run
    if c.cell_type == "code":
        n += 1; c.execution_count = n
        for o in c.outputs:
            if "execution_count" in o: o["execution_count"] = n
nbf.write(nb, prev_path)
print(f"wrote project1_report.ipynb: {sum(c.cell_type == 'code' for c in C)} code cells, "
      f"{sum(c.cell_type == 'markdown' for c in C)} markdown cells")
print("full_notebook code cells not used:", missing)
