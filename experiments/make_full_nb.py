"""Generate the full experimental notebook (source of the PDF report)."""
import os, nbformat as nbf
from nb_recon_cells import recon_cells

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C += [md("""# COSC3007 Deep Learning — Project 1: Classifying Frequency-Domain Pattern Images
**Student:** _[name, student ID]_

> I declare that this submission is my own work. I have acknowledged all sources of code, pretrained models, and other materials, and disclosed any use of AI tools in accordance with the course requirements.

*DRAFT — every prose section marked "Draft" must be rewritten in your own words before submission (Turnitin).*"""),
md("""## 1. Objective and Approach
**Draft.** The task is 9-class classification (`a b c d e f g h k`) of 30,000 single-channel 32×32 images, with possible irrelevant or mislabelled samples. Inspection (Section 2) shows that every image is a centred, point-symmetric magnitude spectrum, so the design treats the input as a frequency-domain signal rather than a natural image: augmentation is restricted to transformations that are valid in the frequency domain, and the point symmetry motivates testing a half-spectrum input. Model size is not assumed in advance: width and convolution type are chosen from ablation experiments that weigh validation accuracy against trainable parameters and inference time (Section 6). The selected width is a trade-off rather than the most accurate option: the widest variant tested is 0.6 points more accurate on validation but has 77% more parameters.

The final model is a compact CNN with six convolutional layers and one dense output layer (Conv-BN-ReLU blocks, global average pooling) with normalisation baked into the saved `.keras` file. It is selected against a logistic-regression, MLP, and plain-CNN baseline through ablations of width, augmentation, label smoothing, separable convolutions, half-spectrum cropping and label-noise filtering."""),
code("""import os, sys, json, time, platform
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # keep TensorFlow/Metal start-up logs out of the report
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf, keras, sklearn
from sklearn.metrics import confusion_matrix, classification_report
from common import *   # experiments/common.py: split, model builder, training loop (shown in the appendix)

RUN_EXPERIMENTS = False   # True re-trains every experiment (~1.5 h on an Apple M1); False loads cached results
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
X, y, tr, va, te = load_split()
print(f"Python {platform.python_version()} | TF {tf.__version__} | Keras {keras.__version__} | "
      f"NumPy {np.__version__} | scikit-learn {sklearn.__version__}")
print("Devices:", [d.device_type for d in tf.config.list_physical_devices()], "|", platform.platform())""")]

C += [md("## 2. Dataset Inspection"),
md("""### 2.1 Label check on the raw file
The specification states nine classes `{a, b, c, d, e, f, g, h, k}`. This is verified directly on the raw `labels` array (before any encoding), together with the integer mapping used by the model."""),
code("""raw = np.load(DATA)
print("fields:", raw.files, "| labels:", raw["labels"].shape, raw["labels"].dtype)
uniq, cnt = np.unique(raw["labels"], return_counts=True)
print(f"distinct labels: {len(uniq)} -> {' '.join(uniq)} | total images: {cnt.sum():,}")
print(pd.DataFrame([cnt, (cnt / cnt.sum()).round(3), np.searchsorted(CLASSES, uniq)],
                   index=["count", "share", "model index"], columns=uniq, dtype=object).to_string())

assert len(uniq) == 9 and set(uniq) == set(CLASSES), "label set differs from the specification"
assert (CLASSES[y] == raw["labels"]).all(), "letter <-> index mapping is not reversible"
print("OK: 9 classes as specified; mapping letter -> index -> letter is lossless")"""),
md("### 2.2 Image statistics"),
code("""print("images", X.shape, X.dtype, f"range [{X.min():.2f}, {X.max():.2f}]", f"mean {X.mean():.3f} sd {X.std():.3f}")
counts = pd.Series(CLASSES[y]).value_counts().sort_index()
fig, ax = plt.subplots(1, 3, figsize=(12, 3))
counts.plot.bar(ax=ax[0], color="steelblue"); ax[0].set_title("Class distribution"); ax[0].set_ylabel("images")
ax[1].hist(X.ravel(), bins=60, color="gray"); ax[1].set_yscale("log"); ax[1].set_title("Pixel values (log count)")
ax[2].hist(X.reshape(len(X), -1).mean(1), bins=60, color="gray"); ax[2].set_title("Per-image mean intensity")
plt.tight_layout(); plt.show()
flat = X.reshape(len(X), -1)
print("duplicates:", len(X) - len(np.unique(flat, axis=0)), "| NaN:", int(np.isnan(X).sum()),
      "| constant images:", int((flat.std(1) < 1e-3).sum()))"""),
md("""### 2.3 Evidence that the images are Fourier magnitude spectra
**Step 1 — Observation.** In the grid below (ten random images per class; first column: class mean), the brightest point lies at the centre in every image shown (Step 3 confirms this for all 30,000 images), and most images show bright streaks passing through the centre with ripple patterns around it; no object or stroke is directly recognisable. This centre-organised structure is characteristic of a centred (`fftshift`-ed) magnitude spectrum: the centre holds the zero-frequency (DC) term, an elongated stroke concentrates energy along a line through the centre perpendicular to it, and sharp-edged compact shapes produce oscillating side lobes, ring-shaped for round shapes (Gonzalez & Woods, 2018, Ch. 4). Two caveats apply. Because the DFT treats the image as periodic, an edge that reaches the image border also produces streaks along the horizontal and vertical axes, so axis-aligned streaks cannot be attributed to the source shape alone (tested at the end of Step 4). And visual resemblance is not proof. The observation is therefore only a hypothesis, tested in Steps 2–4."""),
code("""rng = np.random.default_rng(0)
fig, ax = plt.subplots(9, 11, figsize=(11, 9))
for i, c in enumerate(CLASSES):
    ids = rng.choice(np.where(y == i)[0], 10, replace=False)
    ax[i, 0].imshow(X[y == i].mean(0), cmap="magma"); ax[i, 0].set_ylabel(c, rotation=0, labelpad=10)
    for j, k in enumerate(ids):
        ax[i, j + 1].imshow(X[k], cmap="gray", vmin=0, vmax=1)
for a in ax.flat: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_title("class mean", fontsize=8); plt.suptitle("Ten random examples per class"); plt.tight_layout(); plt.show()"""),
md("""**Step 2 — A testable consequence.** For any real-valued image $f(x,y)$, the discrete Fourier transform (DFT) satisfies conjugate symmetry (Oppenheim & Schafer, 2010, Ch. 8; Gonzalez & Woods, 2018, Ch. 4),
$$F(-u,-v) = \\overline{F(u,v)} \;\\Rightarrow\; |F(-u,-v)| = |F(u,v)|,$$
so a magnitude spectrum must be **exactly point-symmetric** about the zero-frequency pixel — not approximately, but up to floating-point precision. After `fftshift` on a 32×32 grid, the zero frequency sits at index 16 and pixel $k$ pairs with pixel $32-k$. Row and column 0 (the Nyquist frequency) pair with themselves, so they are dropped before the comparison; on the remaining indices 1…31, reversing the array (`[::-1]`) is exactly the reflection through the centre.

Two predictions follow: (i) rotating each image by 180° reproduces it exactly, while a mirror flip does not; (ii) the zero-frequency pixel (16,16) is the maximum of every image. Prediction (ii) holds for any non-negative image by the triangle inequality: $|F(u,v)| = \\left|\\sum f(x,y)\\,e^{-i2\\pi(ux+vy)/N}\\right| \\le \\sum f(x,y) = F(0,0)$. The spectra in this notebook are computed with NumPy's FFT (Harris et al., 2020), an implementation of the fast Fourier transform (Cooley & Tukey, 1965)."""),
md("**Step 3 — Verification on all 30,000 images.**"),
code("""A = X[:, 1:, 1:]   # drop the self-paired Nyquist row/column
perm = np.random.default_rng(SEED).permutation(len(A))
diff = lambda B: np.abs(A - B).reshape(len(A), -1)
checks = {"rotated 180° (prediction: identical)": diff(A[:, ::-1, ::-1]),
          "mirrored left-right": diff(A[:, :, ::-1]),
          "mirrored top-bottom": diff(A[:, ::-1, :]),
          "a different random image (reference)": diff(A[perm])}
print(pd.DataFrame({"mean |difference|": {k: v.mean() for k, v in checks.items()},
                    "worst image (max)": {k: v.max() for k, v in checks.items()}}).to_string(float_format="{:.3g}".format))

peak = X.reshape(len(X), -1).argmax(1)
print(f"\\nbrightest pixel is (16,16) in {np.mean(peak == 16 * 32 + 16):.1%} of images;",
      f"value at (16,16): min {X[:, 16, 16].min()}, max {X[:, 16, 16].max()}")
assert checks["rotated 180° (prediction: identical)"].max() < 1e-6"""),
md("""Both predictions hold for **every** image: the 180° rotation differs from the original only at the level of floating-point round-off (~1e-19), whereas mirror flips differ about as much as two unrelated images do (~0.1). The data were therefore generated by a computation with exactly the symmetry of a real-signal Fourier magnitude; the centre value of exactly 1.0 indicates that each spectrum was normalised by its DC term. The bright outer ripples suggest an additional log-type compression, the standard way to display a spectrum whose dynamic range is too large for linear display (Gonzalez & Woods, 2018, Ch. 4), and the source images are plausibly characters (the class names are letters, without *i* and *j*) — these two points are reasonable inferences, not proven facts."""),
md("""**Step 4 — What this implies for augmentation (synthetic check).** The source images are not available, so a letter-like shape is drawn, its spectrum is computed in the same way, and the three candidate augmentations are applied *to the source*. The Fourier shift theorem predicts that translation changes only the phase (identical magnitude); the rotation theorem predicts the spectrum rotates by the same angle; a mirror image gives a mirrored spectrum (Gonzalez & Woods, 2018, Ch. 4). The same two properties are the basis of FFT-based image registration, where the magnitude spectrum is used precisely because it is unaffected by translation and rotates with the image (Reddy & Chatterji, 1996). Positional information therefore lives in the phase, which this dataset discards (Oppenheim & Lim, 1981). Rotation uses `scipy.ndimage.rotate` (Virtanen et al., 2020)."""),
code("""from scipy.ndimage import rotate

def spectrum(img):
    s = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img))))
    return s / s.max()

yy, xx = np.mgrid[:32, :32]
r = np.hypot(yy - 19, xx - 15)
src = (((xx >= 9) & (xx <= 11) & (yy >= 6) & (yy <= 25)) | ((r >= 5) & (r <= 7) & (xx >= 10))).astype(float)  # a "b"
variants = {"source shape": src,
            "translated (3, -4)": np.roll(src, (3, -4), axis=(0, 1)),
            "rotated 30°": rotate(src, 30, reshape=False, order=1),
            "mirrored": src[:, ::-1]}
S = {k: spectrum(v) for k, v in variants.items()}

fig, ax = plt.subplots(2, 5, figsize=(12, 5))
for j, (k, v) in enumerate(variants.items()):
    ax[0, j].imshow(v, cmap="gray"); ax[0, j].set_title(k, fontsize=8)
    ax[1, j].imshow(S[k], cmap="gray", vmin=0, vmax=1); ax[1, j].set_title("its spectrum", fontsize=8)
ax[0, 4].axis("off"); ax[0, 4].text(0.5, 0.5, "source unknown", ha="center", va="center")
ax[1, 4].imshow(X[y == 1][0], cmap="gray", vmin=0, vmax=1); ax[1, 4].set_title("dataset image, class b", fontsize=8)
for a in ax.flat: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()

d = lambda P, Q: float(np.abs(P - Q).mean())
print(f"translated vs source spectrum:                {d(S['translated (3, -4)'], S['source shape']):.1e}  (shift theorem: identical)")
print(f"mirrored vs source spectrum:                  {d(S['mirrored'], S['source shape']):.3f}")
print(f"mirrored vs source spectrum mirrored (k->32-k): {d(S['mirrored'][:, 1:], S['source shape'][:, 1:][:, ::-1]):.1e}  (identical)")
print(f"synthetic spectrum point-symmetry error:      {d(S['source shape'][1:, 1:], S['source shape'][1:, 1:][::-1, ::-1]):.1e}")"""),
md("""**Checking the Step 1 caveat — stroke orientation versus spectrum orientation.** A smooth (anti-aliased) thin stroke and a smooth step edge are drawn through the centre at several angles. For each, the direction in which the spectrum concentrates its energy is measured (energy-weighted angular histogram, 5° bins, zero frequency excluded). The edge is tested twice: as drawn, reaching the image border, and multiplied by a Hann window that tapers the image to zero at the border and so removes the wrap-around discontinuity of the periodic DFT."""),
code("""def dominant_angle(img):
    P = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2; P[16, 16] = 0
    vv, uu = np.mgrid[:32, :32] - 16
    ang = np.degrees(np.arctan2(-vv, uu)) % 180; ring = (np.hypot(uu, vv) >= 2) & (np.hypot(uu, vv) <= 14)
    hist = np.bincount(np.round(ang[ring] / 5).astype(int) % 36, weights=P[ring], minlength=36)
    return 5 * int(hist.argmax())

yc, xc = (np.mgrid[:32, :32] - 16).astype(float)
hann = np.outer(np.hanning(32), np.hanning(32))
rows = []
for theta in (0, 30, 60, 120):
    t = np.radians(theta)
    dist = -xc * np.sin(t) - yc * np.cos(t)          # signed distance to a line at angle theta (y axis pointing up)
    stroke, edge = np.exp(-(dist / 0.8) ** 2), 1 / (1 + np.exp(-dist / 0.7))
    rows.append({"angle (°)": theta, "perpendicular": (theta + 90) % 180, "thin stroke": dominant_angle(stroke),
                 "edge (to border)": dominant_angle(edge), "edge (Hann)": dominant_angle(edge * hann)})
pd.DataFrame(rows).set_index("angle (°)")   # dominant spectral direction, degrees"""),
md("""A thin stroke always concentrates its spectral energy perpendicular to itself, and so does a windowed edge (within the 5° bin resolution). An edge that reaches the border does not: the periodic wrap-around creates horizontal and vertical discontinuities, which put the energy on the 0° and 90° axes. The cross-shaped, axis-aligned streaks seen in many dataset images may therefore come from the source pattern touching the image border rather than from the pattern itself, which is why Step 1 treats them only as a hint."""),
*recon_cells(md, code),
md("### 2.6 Findings and design consequences"),
md("""**Draft.** Classes are approximately balanced (3,066–3,492 per class), so accuracy is an appropriate metric and no re-weighting is needed. Values already lie in [0, 1] and there are no duplicates, NaNs or blank images. Steps 1–4 establish that each image is a centred, DC-normalised Fourier magnitude spectrum of a real-valued source image. Consequences for the design:
An augmentation is only useful if it is label-preserving and produces plausible samples (Shorten & Khoshgoftaar, 2019); in this frequency domain that rules out the usual image augmentations:
1. **Translation augmentation is invalid** — translating the source leaves its magnitude spectrum unchanged (Step 4; Reddy & Chatterji, 1996), so real spectra never move; a shifted spectrum would be out-of-distribution.
2. **Flips are unsafe** — a flipped spectrum is the spectrum of the mirrored source, which may belong to another class (e.g. *b*↔*d*, shown in Step 4) — the same label-safety concern raised for flipping digits and characters (Shorten & Khoshgoftaar, 2019).
3. **Small rotations are valid** — rotating the source rotates its spectrum by the same angle (Step 4).
4. **Half of every image is redundant** because of the point symmetry (tested in Experiment R2 as `w24_half`).
5. **About a tenth of the images are irrelevant.** The digit 1 has no class but appears under all nine labels, with a label that does not depend on the image (Section 2.5). Section 3 removes them from the training split only, after splitting. Validation and test keep them, as the instructor's set will.
6. **f and k (6 and 9) are inherently ambiguous** in this representation, because a 6 turned by 180° has the same spectrum (Section 2.5)."""),
]


C += [md("""## 3. Validation Strategy and Preprocessing
**Draft.** A stratified 80/10/10 split (seed 42, `sklearn.model_selection.train_test_split`) gives 24,000 training, 3,000 validation and 3,000 test images. The validation split guides all model-selection decisions; the test split is evaluated once, for the final model only, to give an unbiased estimate. Stratification preserves the class ratios in each split.

**Leakage prevention:** normalisation mean/SD are computed from training images only and stored inside the model as a `Normalization` layer (so evaluation needs no external files); the label-noise analysis uses 5-fold cross-validation *within the training split*; augmentation layers are inactive at inference."""),
code("""print({k: len(v) for k, v in dict(train=tr, val=va, test=te).items()})
print(pd.DataFrame({n: np.bincount(y[s]) / len(s) for n, s in dict(train=tr, val=va, test=te).items()}, index=CLASSES).T.round(3))
assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))"""),
md("""### 3.1 Near-duplicate check across splits
Section 2 found no *exact* duplicates, but near-identical images (e.g. the same source pattern with slightly different noise) placed in both training and evaluation splits would still inflate validation and test accuracy. For every validation and test image, the Euclidean distance to its nearest training image is computed over the 1,024 pixels. As a reference, the same is done for 3,000 random training images against the rest of the training split: if evaluation images had near-copies in the training split, their nearest-neighbour distances would be clearly smaller than this reference."""),
code("""F = X.reshape(len(X), -1); sq = (F ** 2).sum(1); trs = np.sort(tr)

def nearest_train(q, exclude_self=False):
    dist, idx = np.empty(len(q), "float32"), np.empty(len(q), int)
    for s in range(0, len(q), 500):                        # chunks keep the distance matrix small
        qi = q[s:s + 500]
        D = np.maximum(sq[qi, None] + sq[None, trs] - 2 * F[qi] @ F[trs].T, 0)
        if exclude_self: D[np.arange(len(qi)), np.searchsorted(trs, qi)] = np.inf
        k = D.argmin(1); dist[s:s + 500] = np.sqrt(D[np.arange(len(qi)), k]); idx[s:s + 500] = trs[k]
    return dist, idx

rng = np.random.default_rng(SEED)
ref = np.sort(rng.choice(trs, 3000, replace=False))
nn = {"train → train (reference)": (ref, *nearest_train(ref, exclude_self=True)),
      "validation → train": (va, *nearest_train(va)), "test → train": (te, *nearest_train(te))}
summary = pd.DataFrame({k: {"min": d.min(), "1st pct": np.percentile(d, 1), "5th pct": np.percentile(d, 5),
                            "median": np.median(d), "same label as neighbour": np.mean(y[q] == y[j])}
                        for k, (q, d, j) in nn.items()}).T
print(f"distance between two random images (mean): {np.linalg.norm(F[rng.choice(len(F), 3000)] - F[rng.choice(len(F), 3000)], axis=1).mean():.2f}")
display(summary.round(3))

q, d, j = nn["test → train"]; order = np.argsort(d)[:6]
fig, ax = plt.subplots(2, 6, figsize=(11, 4))
for c, k in enumerate(order):
    ax[0, c].imshow(X[q[k]], cmap="gray", vmin=0, vmax=1); ax[0, c].set_title(f"test, {CLASSES[y[q[k]]]}  d={d[k]:.2f}", fontsize=8)
    ax[1, c].imshow(X[j[k]], cmap="gray", vmin=0, vmax=1); ax[1, c].set_title(f"nearest train, {CLASSES[y[j[k]]]}", fontsize=8)
for a in ax.flat: a.set_xticks([]); a.set_yticks([])
plt.suptitle("The six closest test–train pairs"); plt.tight_layout(); plt.show()"""),
md("""**Draft — interpretation.** The nearest-neighbour distances from validation and test images to the training split have essentially the same distribution as the training-to-training reference: evaluation images are no closer to the training split than training images are to each other, so there is no evidence of near-duplicate leakage. A comparison with a reference distribution is used deliberately, because any fixed distance threshold for "near-duplicate" would be arbitrary.

The closest pairs reveal something else. They are almost identical horizontal-band spectra (per-pixel RMS difference ≈ 0.05), yet the two images carry **different labels in all six pairs**. Near-copies with different labels cannot inflate accuracy, but they point to a group of low-information images whose labels look arbitrary, plausibly the "irrelevant images" mentioned in the specification. This is examined further in Section 6.1. A side result: the nearest training image has the same label only about 70% of the time, so a 1-nearest-neighbour classifier on raw pixels would be a weak baseline, comparable to logistic regression."""),
md("""### 3.2 Statistical precision of validation and test accuracy
Each split holds 3,000 images, so an accuracy estimated on it has sampling uncertainty. Treating each prediction as an independent Bernoulli trial, the standard error is $SE = \\sqrt{p(1-p)/n}$."""),
code("""rows = []
for p in (0.85, 0.87):
    se = np.sqrt(p * (1 - p) / 3000)
    rows.append({"accuracy p": p, "n": 3000, "SE (points)": 100 * se, "95% CI half-width (points)": 196 * se,
                 "SE of a difference between two independent estimates (points)": 100 * np.sqrt(2) * se})
pd.DataFrame(rows).set_index("accuracy p").round(2)"""),
md("""**Draft — implications.**
- At the observed accuracy (≈85–87%), one estimate on 3,000 images has a standard error of about **0.65 points** (95% interval ≈ ±1.3 points). The validation (86.7%) and test (84.6%) results of the final model differ by 2.1 points, which is larger than sampling noise alone; part of the gap is expected optimism from selecting the configuration on the validation split.
- Several experiments in Section 6 differ by only 0.1–0.6 points. Such differences are **within sampling noise** and are not treated as evidence that one configuration is better. The figure above is only approximate for those comparisons: all models are scored on the *same* validation images, so a paired test (e.g. McNemar's test) would be more precise, while training randomness (different seeds) adds variance that this single-seed study does not measure.
- The validation and test labels contain the same kind of label noise as the training labels (Section 6.1). Some apparent errors are therefore wrong labels rather than wrong predictions, so the attainable accuracy on these splits is below 100%; the noise rate cannot be measured exactly without clean labels."""),
]

C += [md("""## 4. Model Architecture
**Draft.** Three stages of two 3×3 Conv–BatchNorm–ReLU layers (widths 24/48/96), each followed by 2×2 max-pooling (32→16→8→4), then global average pooling, dropout 0.3 and a 9-way softmax: six convolutional layers and one dense layer carry weights. Justification: stacked 3×3 convolutions grow the receptive field efficiently (Simonyan & Zisserman, 2015); BN stabilises optimisation (Ioffe & Szegedy, 2015); GAP replaces a large dense layer and removes most parameters (Lin et al., 2014) — compare the plain CNN baseline (544k parameters, of which ≈524k sit in the dense layer after flattening) with the final model (≈163k). The model below is built untrained, only to show its structure; the trained model is loaded in Section 7."""),
code("""final_model = build("bn_gap_cnn", float(X[tr].mean()), float(X[tr].std()), aug=True, width=24)
final_model.summary(line_length=78)"""),
md("""**Draft — reading the summary.** Each convolution has $3 \\times 3 \\times C_{in} \\times C_{out}$ weights and no bias, because the following BN layer already provides a shift ($\\beta$). The last convolution ($3 \\times 3 \\times 96 \\times 96 = 82{,}944$) holds about half of all trainable parameters, so it is the first place to save parameters; this is why separable convolutions shrink the model so much (Section 6). Each BN layer has four values per channel: $\\gamma$ and $\\beta$ are trained, while the running mean and variance (672 values in total) are statistics, not trained weights. The `Normalization` layer adds no parameters because the training mean and variance are passed in as constants.

The receptive field grows from 3 to 35 pixels across the six convolutions and three poolings, so every feature after the last block depends on the whole 32×32 spectrum.

**Assumptions and limitations of the design.**
1. **Position-invariance prior.** Convolution followed by global average pooling responds to a pattern in the same way wherever it occurs. In a spectrum, however, position *is* frequency: a streak next to the centre (low frequency) means something different from the same streak near the border (high frequency). The network can still infer position indirectly, through its image-wide receptive field and zero padding at the borders, but this prior does not match the data. The CNN is used because it clearly outperforms the position-aware MLP (Section 6), presumably because local patterns such as streaks and ripples are informative. A way to give the network frequency information directly is to append radius and angle coordinate channels to the input (CoordConv; Liu et al., 2018); this is listed as future work.
2. **Choices not tested by ablation.** Only the width and the convolution type (standard vs depthwise-separable) were varied. The 3×3 kernel, the three stages, two convolutions per stage, max- rather than average-pooling and dropout 0.3 follow common practice and were not tuned, so they are not claimed to be optimal."""),]

C += [md("""## 5. Training Methodology
**Draft (rewrite in your own words).** The training code is `train()` in `experiments/common.py` (appendix); Cell 1 of the reduced notebook repeats the same settings.

- **Activation.** ReLU, $f(x) = \max(0, x)$, in all hidden layers (Nair & Hinton, 2010). Its gradient is 1 for positive inputs, so it does not saturate the way sigmoid or tanh do, and gradients survive through the six convolutional layers; it is also cheap to compute. The output layer uses softmax, which turns nine scores into a probability distribution over the classes.
- **Loss.** Categorical cross-entropy, $L = -\log p_\theta(y \mid x)$, the negative log-likelihood of the given label under the softmax model; minimising it is maximum-likelihood estimation. The experiments use one-hot labels and the reduced notebook uses integer labels (`sparse_categorical_crossentropy`); without label smoothing the two are mathematically identical.
- **Optimiser.** Adam adapts the step size of each weight from running estimates of the first and second moments of its gradient (Kingma & Ba, 2015). AdamW decouples weight decay from that adaptive step, so the decay acts as intended instead of being rescaled per weight (Loshchilov & Hutter, 2019). Learning rate $10^{-3}$, batch size 128, weight decay $10^{-4}$. The learning rate follows a cosine curve from $10^{-3}$ to 0 over the 30 epochs (5,640 steps), without restarts (Loshchilov & Hutter, 2017): large early steps make fast progress and small late steps let training settle.
- **Regularisation.**
  - *Augmentation*, active only during training: random rotation by up to ±0.04 of a full turn (±14.4°) and additive Gaussian noise. Both layers sit **after** the `Normalization` layer, so their settings are in normalised units: the noise standard deviation of 0.05 corresponds to only ≈0.009 on the original [0, 1] pixel scale, and the corners left empty by a rotation are filled with 0 in normalised units, i.e. the dataset mean intensity (≈0.27), which is brighter than the dark border of real spectra (≈0.16). Rotating a 32×32 spectrum by interpolation also only approximates the spectrum of the rotated source image. The ablation in Section 6.2 shows that rotation provides most of the benefit.
  - *Dropout* 0.3 before the output layer (Srivastava et al., 2014), *weight decay* through AdamW, and *batch normalisation*.
  - *Label smoothing* 0.1 (Szegedy et al., 2016) was tested as a loss that is more tolerant of wrong labels; it gave no measurable gain (Section 6).
- **Model selection.** No early stopping is used: every model trains for the fixed 30 epochs and the final-epoch weights are kept. Validation curves are inspected for over-fitting. Many runs reach their best validation accuracy in epochs 27–30, so longer training might still help; this was not tested.
- **Untuned settings.** Learning rate, batch size, weight decay and the number of epochs follow common practice and were not tuned. Keras's AdamW also applies weight decay to every trainable variable, including the BN scale and shift ($\gamma$, $\beta$) and the output bias; many practitioners exclude these, which was not tested either.""")]

C += [md("## 6. Experiments and Results"),
code("""if RUN_EXPERIMENTS:
    for script in ["run_round1.py", "run_noise.py", "run_round2.py w24 w16 w24_half w24_sep w24_clean w32_rot_only w32_noise_only"]:
        os.system(f"{sys.executable} {script}")
rows = []
for f in sorted(os.listdir(OUT)):
    if f.endswith(".json") and not f.startswith(("oof", "final")):
        r = json.load(open(os.path.join(OUT, f)))
        rows.append({k: r[k] for k in ["tag", "trainable", "best_val_acc", "final_val_acc", "final_train_acc",
                                        "train_time_s", "infer_ms_per_1000"]})
res = pd.DataFrame(rows).set_index("tag")
res.loc["logreg (sklearn, C=0.1)", "final_val_acc"] = 0.6947
res = res.sort_values("final_val_acc")  # printed by run_round1.py
res.columns = ["params", "best val", "final val", "final train", "train s", "infer ms/1k"]
res.style.format({"params": "{:,.0f}", "train s": "{:.0f}", "infer ms/1k": "{:.0f}"}, precision=3, na_rep="–")"""),
code("""def curves(tags, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    for t in tags:
        h = json.load(open(os.path.join(OUT, f"{t}.json")))["history"]
        l = ax[0].plot(h["val_accuracy"], label=t)[0]; ax[0].plot(h["accuracy"], "--", color=l.get_color(), alpha=.6)
        ax[1].plot(h["val_loss"], color=l.get_color(), label=t); ax[1].plot(h["loss"], "--", color=l.get_color(), alpha=.6)
    ax[0].set_title(f"{title}: accuracy (solid=val, dashed=train)"); ax[1].set_title("loss")
    for a in ax: a.set_xlabel("epoch"); a.legend(fontsize=7)
    plt.tight_layout(); plt.show()
curves(["mlp", "simple_cnn", "bn_gap", "bn_gap_aug", "bn_gap_aug_ls"], "Round 1 (architecture / regularisation)")
curves(["w16", "w24", "bn_gap_aug", "w24_sep", "w24_half", "w24_clean"], "Round 2 (efficiency / noise)")"""),
code("""fig, ax = plt.subplots(figsize=(6, 4))
r = res.dropna(subset=["params"])
ax.scatter(r.params / 1e3, r["final val"], s=r["infer ms/1k"], alpha=.6)
for t, row in r.iterrows(): ax.annotate(t, (row.params / 1e3, row["final val"]), fontsize=7)
ax.set_xlabel("trainable parameters (k)"); ax.set_ylabel("validation accuracy"); ax.set_title("Efficiency–accuracy trade-off (marker ∝ inference time)")
plt.show()"""),
md("""**Draft — interpretation.** _Fill in from the table:_ logistic regression (69%) beats the MLP (62%) because dense layers on raw pixels ignore spatial structure and heavy dropout under-fits; convolution gives +13 points. BN+GAP improves accuracy while halving parameters, but its train accuracy reaches ~99% vs 85% validation — memorisation of noisy labels. Augmentation (rotation + noise) closes that gap (train ≈ val) and adds ≈2.5 points; the ablation in Section 6.2 attributes most of this to rotation. Label smoothing gave no measurable gain. Round 2 decides the width/efficiency trade-off and whether noise filtering helps."""),
md("### 6.1 Label-noise investigation (5-fold out-of-fold predictions on the training split)"),
code("""oof = np.load(os.path.join(OUT, "oof_probs.npy"))[tr]
p_given = oof[np.arange(len(tr)), y[tr]]; pred = oof.argmax(1)
print(f"OOF accuracy {np.mean(pred == y[tr]):.3f};", {t: int((p_given < t).sum()) for t in (0.05, 0.1, 0.2)})
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.heatmap(confusion_matrix(y[tr], pred, normalize="true"), annot=True, fmt=".2f", cmap="Blues", cbar=False,
            xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0], annot_kws={"size": 7})
ax[0].set(title="OOF confusion (row-normalised)", xlabel="predicted", ylabel="given label")
ax[1].hist(p_given, bins=50, color="gray"); ax[1].set_yscale("log"); ax[1].set_title("OOF probability of the given label")
plt.tight_layout(); plt.show()
order = np.argsort(p_given)[:20]
fig, ax = plt.subplots(2, 10, figsize=(12, 3))
for a, k in zip(ax.flat, order):
    a.imshow(X[tr[k]], cmap="gray", vmin=0, vmax=1); a.axis("off")
    a.set_title(f"{CLASSES[y[tr[k]]]}→{CLASSES[pred[k]]} {oof[k].max():.2f}", fontsize=7)
plt.suptitle("Most suspicious training labels (given→predicted, confidence)"); plt.tight_layout(); plt.show()"""),
md("""**Draft.** Off-diagonal errors are spread fairly evenly across all class pairs, which is the pattern expected from symmetric (random) label noise rather than from genuinely similar classes; the main structured confusion is *f*↔*k*, and *f* attracts errors from every class. About 0.8% of training samples receive <5% probability for their given label. Experiment `w24_clean` tests whether removing them helps. Note that the validation set contains the same kind of noise, which caps the achievable validation accuracy.""")]

C += [md("""### 6.2 Augmentation ablation: rotation versus noise
The augmentation gain in Round 1 came from rotation and noise applied together, so it could not be attributed to either. Two extra runs separate them, at width 32, where the no-augmentation and combined runs already exist; all four runs share the same seed, split and schedule."""),
code("""abl = {"none": "bn_gap", "noise only": "w32_noise_only", "rotation only": "w32_rot_only", "rotation + noise": "bn_gap_aug"}
rows = {}
for name, tag in abl.items():
    r = json.load(open(os.path.join(OUT, f"{tag}.json")))
    rows[name] = {"val acc": r["final_val_acc"], "train acc": r["final_train_acc"],
                  "train − val gap": r["final_train_acc"] - r["final_val_acc"]}
display(pd.DataFrame(rows).T.round(3))
curves(list(abl.values()), "Augmentation ablation (width 32)")"""),
md("""**Draft — interpretation.** Rotation is the effective component: on its own it shrinks the train–validation gap from about 14 to about 3 points and raises validation accuracy by 1.3 points (84.7% → 86.0%), consistent with rotation being a label-preserving transformation of these spectra (Section 2.3). Noise on its own changes neither the gap nor validation accuracy, which is unsurprising given its tiny size (≈0.009 on the pixel scale, Section 5). Adding noise on top of rotation gives a further 1.3 points (86.0% → 87.3%), but this is only about 1.4 standard errors of a difference between two estimates (Section 3.2) and comes from a single seed, so it is not treated as established. The combined setting is kept in the final model because it scored higher in this run, while acknowledging that the noise layer's contribution is unproven."""),]

C += [md("## 7. Final Model: Evaluation and Error Analysis"),
code("""fin = json.load(open(os.path.join(OUT, "final.json")))   # produced by train_final.py (= reduced-notebook Cell 1)
print({k: v for k, v in fin.items() if k != "history"})
model = keras.models.load_model(os.path.join(ROOT, "submission", [f for f in os.listdir(os.path.join(ROOT, "submission")) if f.endswith(".keras")][0]))
p_va = model.predict(X[va], verbose=0).argmax(1)
print(classification_report(y[va], p_va, target_names=CLASSES, digits=3))
print(f"Held-out TEST accuracy (evaluated once): {np.mean(model.predict(X[te], verbose=0).argmax(1) == y[te]):.4f}")"""),
code("""fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.heatmap(confusion_matrix(y[va], p_va), annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0], annot_kws={"size": 7})
ax[0].set(title="Validation confusion matrix", xlabel="predicted", ylabel="true")
h = fin["history"]; ax[1].plot(h["accuracy"], label="train"); ax[1].plot(h["val_accuracy"], label="val")
ax[1].set(title="Final model learning curve", xlabel="epoch"); ax[1].legend(); plt.tight_layout(); plt.show()
wrong = np.where(p_va != y[va])[0][:20]
fig, ax = plt.subplots(2, 10, figsize=(12, 3))
for a, k in zip(ax.flat, wrong):
    a.imshow(X[va[k]], cmap="gray", vmin=0, vmax=1); a.axis("off"); a.set_title(f"{CLASSES[y[va[k]]]}→{CLASSES[p_va[k]]}", fontsize=8)
plt.suptitle("Validation misclassifications (true→predicted)"); plt.tight_layout(); plt.show()"""),
code("""# Inference timing: 3,000 validation images, batch 512, 1 warm-up + median of 10 runs
xb = X[va]; model.predict(xb, batch_size=512, verbose=0); ts = []
for _ in range(10):
    t = time.perf_counter(); model.predict(xb, batch_size=512, verbose=0); ts.append(time.perf_counter() - t)
print(f"trainable params {sum(int(np.prod(w.shape)) for w in model.trainable_weights):,} | "
      f"inference {1e3*np.median(ts)/len(xb):.3f} ms/image (median of 10) | {platform.processor() or platform.machine()} | {tf.config.list_physical_devices()}")"""),
md("""**Draft — error analysis and efficiency.** Describe the dominant confusions, whether misclassified images look like plausible label noise, and compare parameters and inference time with the baselines. State the hardware (Apple M1, 16 GB, TensorFlow-Metal GPU) and measurement procedure.""")]

C += [md("""## 8. Reflection and Reproducibility
**Draft.** Limitations: label noise also affects validation/test labels so reported accuracy underestimates true accuracy; a single seed/split (no confidence intervals); GPU nondeterminism on Metal.
Possible improvements: noise-robust training (co-teaching, symmetric CE), test-time augmentation with small rotations, retraining on train+val, seed ensembles (with an efficiency cost).

**Reproduce:** Python 3.11, TensorFlow 2.18.1 (+ tensorflow-metal 1.x on macOS), Keras 3.x, NumPy, scikit-learn (versions printed in Section 1). Seed 42 for `random`, NumPy, TensorFlow (`keras.utils.set_random_seed`) and the split. Run `python train_final.py <student_id>` or Cell 1 of the reduced notebook."""),
md("""## 9. Sources and Acknowledgements
**References (APA 7th)**

- Cooley, J. W., & Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. *Mathematics of Computation, 19*(90), 297–301. https://doi.org/10.1090/S0025-5718-1965-0178586-1
- Fienup, J. R. (1982). Phase retrieval algorithms: A comparison. *Applied Optics, 21*(15), 2758–2769. https://doi.org/10.1364/AO.21.002758
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital image processing* (4th ed.). Pearson.
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *Proceedings of the 32nd International Conference on Machine Learning*, 448–456.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE, 86*(11), 2278–2324. https://doi.org/10.1109/5.726791
- Lin, M., Chen, Q., & Yan, S. (2014). Network in network. *International Conference on Learning Representations*. https://arxiv.org/abs/1312.4400
- Liu, R., Lehman, J., Molino, P., Petroski Such, F., Frank, E., Sergeev, A., & Yosinski, J. (2018). An intriguing failing of convolutional neural networks and the CoordConv solution. In *Advances in Neural Information Processing Systems* (Vol. 31). https://proceedings.neurips.cc/paper_files/paper/2018/file/60106888f8977b71e1f15db7bc9a88d1-Paper.pdf
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations*. https://arxiv.org/abs/1608.03983
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*. https://arxiv.org/abs/1711.05101
- Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. *Proceedings of the 27th International Conference on Machine Learning*, 807–814.
- Oppenheim, A. V., & Lim, J. S. (1981). The importance of phase in signals. *Proceedings of the IEEE, 69*(5), 529–541. https://doi.org/10.1109/PROC.1981.12022
- Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-time signal processing* (3rd ed.). Pearson.
- Reddy, B. S., & Chatterji, B. N. (1996). An FFT-based technique for translation, rotation, and scale-invariant image registration. *IEEE Transactions on Image Processing, 5*(8), 1266–1271. https://doi.org/10.1109/83.506761
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, Article 60. https://doi.org/10.1186/s40537-019-0197-0
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *International Conference on Learning Representations*. https://arxiv.org/abs/1409.1556
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
- Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2818–2826.
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Keras, TensorFlow and scikit-learn official documentation (used for API usage).

- **AI disclosure:** _[describe how AI tools were used, as required by the course]_"""),
md("## Appendix — `experiments/common.py`"),
md("```python\n" + open(os.path.join(HERE, "common.py")).read() + "\n```")]

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "full_experimental_notebook.ipynb"))
print("ok")
