"""Section 2.4-2.5 of the full experimental notebook: source-image reconstruction and data-quality analysis.
Imported by make_full_nb.py (cells are inserted before "2.6 Findings and design consequences")."""

CODE_RECON_FUNCS = r'''def to_magnitude(img, L):
    """Undo the display transform img = log1p(|F|) / L, where L = log1p(max |F|) is unknown."""
    return np.expm1(img * L)


def phase_retrieval(mag, iters=300, beta=0.9, box=22, restarts=4, seed=0):
    """Fienup's hybrid input-output (HIO) algorithm. Searches for a non-negative image inside a centred
    box x box support whose |FFT| equals `mag`; returns the best of several random starts and its
    relative Fourier error. The answer is unique only up to a shift and a 180-degree rotation."""
    M = np.fft.ifftshift(mag)                                     # zero frequency back to index (0, 0)
    S = np.zeros((32, 32), bool); o = (32 - box) // 2; S[o:o + box, o:o + box] = True
    best = (None, np.inf)
    for r in range(restarts):
        g = np.random.default_rng(seed + r).random((32, 32)) * S
        for i in range(iters):
            gp = np.real(np.fft.ifft2(M * np.exp(1j * np.angle(np.fft.fft2(g)))))  # keep phase, impose magnitude
            bad = ~S | (gp < 0)                                   # pixels breaking support or positivity
            g = np.where(bad, g - beta * gp, gp) if i < iters - 30 else np.where(bad, 0, gp)  # HIO, then 30 ER steps
        err = np.linalg.norm(np.abs(np.fft.fft2(g)) - M) / np.linalg.norm(M)
        if err < best[1]:
            best = (g, err)
    return best


# L is unknown: pick the value whose reconstructions reproduce the measured spectra best (5 training images per class)
rng = np.random.default_rng(SEED)
probe = np.concatenate([rng.choice(tr[y[tr] == c], 5, replace=False) for c in range(len(CLASSES))])
scan = {L: np.mean([phase_retrieval(to_magnitude(X[k].astype("float64"), L), restarts=2)[1] for k in probe])
        for L in (2, 3, 4, 5, 6, 7, 8, 10)}
L_BEST = min(scan, key=scan.get)
print(pd.Series(scan, name="mean relative Fourier error").rename_axis("L").round(3).to_frame().T.to_string())
print("chosen L =", L_BEST)'''

CODE_RECON_GRID = r'''N_SHOW = 12
rng = np.random.default_rng(SEED + 1)
fig, ax = plt.subplots(len(CLASSES), N_SHOW, figsize=(11, 9))
for i, c in enumerate(CLASSES):
    for j, k in enumerate(rng.choice(tr[y[tr] == i], N_SHOW, replace=False)):
        ax[i, j].imshow(phase_retrieval(to_magnitude(X[k].astype("float64"), L_BEST))[0], cmap="gray")
    ax[i, 0].set_ylabel(c, rotation=0, labelpad=10, fontsize=11)
for a in ax.flat: a.set_xticks([]); a.set_yticks([])
plt.suptitle("Reconstructed source images, 12 random training images per given label "
             "(each only up to a shift and a 180° rotation)")
plt.tight_layout(); plt.show()'''

CODE_ELONG = r'''def autocorrelation(imgs, L):
    """Wiener-Khinchin theorem: the inverse FFT of |F|^2 is the source image's autocorrelation; no phase needed."""
    P = np.fft.ifftshift(to_magnitude(imgs, L) ** 2, axes=(-2, -1))
    return np.clip(np.real(np.fft.fftshift(np.fft.ifft2(P), axes=(-2, -1))), 0, None)


def elongation(imgs, L):
    """sqrt(major / minor eigenvalue) of the autocorrelation's second-moment matrix.
    About 1 for a round shape such as "0"; large for a single straight stroke such as "1"."""
    A = autocorrelation(imgs, L); A = A / A.sum((-2, -1), keepdims=True)
    v, u = np.mgrid[:32, :32] - 16.0
    cvv, cuu, cuv = (A * v * v).sum((-2, -1)), (A * u * u).sum((-2, -1)), (A * u * v).sum((-2, -1))
    half_trace, det = (cvv + cuu) / 2, cvv * cuu - cuv ** 2
    disc = np.sqrt(np.maximum(half_trace ** 2 - det, 0))
    return np.sqrt((half_trace + disc) / (half_trace - disc))


elong = elongation(X.astype("float64"), L_BEST)                    # one number per image, no labels used
oof_pred = np.load(os.path.join(OUT, "oof_probs.npy"))[tr].argmax(1)  # out-of-fold predictions, training split only
edges = [0, 2, 2.5, 3, 4, np.inf]
band = pd.cut(elong[tr], edges, right=False)
summary = pd.DataFrame({"train images": pd.Series(band).value_counts(sort=False).values,
                        "share": pd.Series(band).value_counts(normalize=True, sort=False).values,
                        "OOF accuracy": pd.Series(oof_pred == y[tr]).groupby(band, observed=False).mean().values},
                       index=pd.Series(band).cat.categories.astype(str)).rename_axis("elongation")
display(summary.round(3))
print("Images per given label in each elongation band (training split):")
display(pd.crosstab(band, CLASSES[y[tr]]))'''

CODE_ELONG_FIG = r'''fig = plt.figure(figsize=(12, 5.2))
h = fig.add_axes([0.05, 0.62, 0.28, 0.33])
h.hist(elong[tr], bins=80, color="gray"); h.set_yscale("log"); h.set_xlabel("elongation"); h.set_title("Elongation (training split)")
for e in edges[1:-1]: h.axvline(e, color="tab:red", lw=0.8, ls="--")
rng = np.random.default_rng(SEED + 2); n = 10
for r, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    ids = rng.choice(tr[(elong[tr] >= lo) & (elong[tr] < hi)], n, replace=False)
    for j, k in enumerate(ids):
        a = fig.add_axes([0.36 + j * 0.064, 0.80 - r * 0.19, 0.058, 0.15])
        a.imshow(phase_retrieval(to_magnitude(X[k].astype("float64"), L_BEST), restarts=3)[0], cmap="gray")
        a.set_title(CLASSES[y[k]], fontsize=7, pad=1); a.set_xticks([]); a.set_yticks([])
        if j == 0: a.set_ylabel(f"[{lo}, {hi})", fontsize=7)
fig.text(0.36, 0.98, "Reconstructions by elongation band (title = given label)", fontsize=9)
plt.show()'''

CODE_SIX_NINE = r'''# A "6" and the same image turned by 180° (which reads as a "9") have identical magnitude spectra
k6 = tr[(y[tr] == list(CLASSES).index("f")) & (elong[tr] < 1.6)][0]
g6 = phase_retrieval(to_magnitude(X[k6].astype("float64"), L_BEST))[0]
g9 = np.rot90(g6, 2)                                                 # 180° turn
spec = lambda img: np.fft.fftshift(np.log1p(np.abs(np.fft.fft2(img))))
fig, ax = plt.subplots(1, 4, figsize=(8, 2.2))
for a, im, t in zip(ax, [g6, g9, spec(g6), spec(g9)], ["reconstruction (f)", "turned 180°", "its spectrum", "spectrum of turned image"]):
    a.imshow(im, cmap="gray"); a.set_title(t, fontsize=8); a.axis("off")
plt.tight_layout(); plt.show()
print(f"max |difference| between the two magnitude spectra: {np.abs(np.abs(np.fft.fft2(g6)) - np.abs(np.fft.fft2(g9))).max():.1e}")

cm = pd.crosstab(CLASSES[y[tr]], CLASSES[oof_pred], normalize="index")
print(f"OOF confusion: f predicted as k {cm.loc['f', 'k']:.1%}, k predicted as f {cm.loc['k', 'f']:.1%}; "
      f"median of all other off-diagonal cells {np.median(cm.values[~np.eye(9, dtype=bool)]):.1%}")'''


MD_24 = r'''### 2.4 Reconstructing the source images (phase retrieval)
**Draft.** Section 2.3 showed that every image is a centred magnitude spectrum. Intensity falls off slowly from the centre, which points to a log scale with the zero-frequency pixel normalised to 1: `img = log1p(|F|) / L`, where `L = log1p(max |F|)` is unknown. A magnitude spectrum has lost its phase, so a plain inverse FFT cannot return the source image. Phase retrieval estimates the source from two extra assumptions: it is non-negative, and it covers a limited area. Fienup's (1982) hybrid input–output (HIO) algorithm alternates between the Fourier domain, where it imposes the measured magnitude, and the image domain, where it imposes the two assumptions. The answer is only defined up to a shift and a 180° rotation, because neither changes |F|.

`L` is chosen as the value whose reconstructions reproduce the measured spectra best, on 45 training images. This analysis only serves to understand the data. The model is still trained on the spectra.'''

MD_24B = r'''**Draft — what the reconstructions show.** With `L = 5` (mean relative Fourier error 2.8%), the source images are handwritten digits in the style of MNIST (LeCun et al., 1998). In most reconstructions of each row, one digit dominates:

| label | a | b | c | d | e | f | g | h | k |
|---|---|---|---|---|---|---|---|---|---|
| digit | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |

Two things stand out. There is no class for the digit **1**, yet single straight strokes appear under several labels. And rows **f** and **k** both contain 6-like and 9-like shapes, because a reconstruction may come out turned by 180°, and a 6 turned by 180° looks like a 9. Section 2.5 examines both.'''

MD_25 = r'''### 2.5 Data-quality issues: irrelevant digits and the 6/9 ambiguity
**Draft.** A "1" is a single straight stroke, so its autocorrelation is a long, thin ridge, whereas other digits give a rounder blob. The autocorrelation needs no phase: by the Wiener–Khinchin theorem it is the inverse FFT of $|F|^2$ (Gonzalez & Woods, 2018). Its shape is summarised by one number, the **elongation** $\sqrt{\lambda_{\max}/\lambda_{\min}}$ of its second-moment matrix. The measure uses no labels. The table relates it to the out-of-fold (OOF) predictions of Section 6.1, which use the training split only.'''

MD_25B = r'''**Draft — interpretation.**
- 81.5% of training images have elongation below 2, and the OOF accuracy on them is 94.3%.
- From 2.5 upwards (2,288 images, 9.5% of the training split), almost every reconstruction is a **1**, and the OOF accuracy drops to 10–32%, close to the 11% expected from guessing among nine classes.
- In these bands the given labels are spread almost evenly over all nine classes. In the 2–2.5 band, by contrast, elongated but valid digits dominate (h, c, k, g, i.e. 8, 3, 9, 7). A label that does not depend on the image is what the specification calls an **irrelevant image**: no model can learn it.
- The 2–2.5 band is mixed (valid digits and some 1s), so any threshold trades removed 1s against lost valid digits. Section 3 chooses the threshold on the training split only.

**Consequence.** About a tenth of the images, and presumably of the instructor's set too, carry a random label. Even a classifier that is perfect on every other digit is therefore capped at roughly 0.905 × 100% + 0.095 × 1/9 ≈ **91%** accuracy.'''

MD_25C = r'''**The 6/9 ambiguity.** For a real image, |F| does not change when the image is turned by 180° (Section 2.3: conjugate symmetry plus the shift theorem). A 6 turned by 180° looks like a 9, so in this representation class f (6) and class k (9) can only be separated by details of handwriting style, not by orientation.'''

MD_25D = r'''**Draft — interpretation.** The two spectra agree to floating-point precision. In the OOF predictions, f ↔ k is by far the largest confusion (8.1% and 11.5%, against a median of 1.5% for all other class pairs). This error comes from the input representation, not from the model, and it is a limitation of any classifier trained on these spectra.'''


def recon_cells(md, code):
    return [
        md(MD_24), code(CODE_RECON_FUNCS), code(CODE_RECON_GRID), md(MD_24B),
        md(MD_25), code(CODE_ELONG), code(CODE_ELONG_FIG), md(MD_25B),
        md(MD_25C), code(CODE_SIX_NINE), md(MD_25D),
    ]
