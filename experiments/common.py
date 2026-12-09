import os, json, time, random
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.model_selection import train_test_split

SEED = 42
CLASSES = np.array(list("abcdefghk"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "Deep_Learning_2026C_Project1", "student_dataset.npz")
OUT = os.path.join(ROOT, "experiments", "results")
os.makedirs(OUT, exist_ok=True)


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)


def load_split(seed=SEED):
    d = np.load(DATA)
    X, y_str = d["images"].astype("float32"), d["labels"]
    y = np.searchsorted(CLASSES, y_str)
    idx = np.arange(len(X))
    # 80% train / 10% val (model selection) / 10% test (touched once at the end)
    tr, tmp = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    return X, y, tr, va, te


@keras.saving.register_keras_serializable(package="a1")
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
    Conv = layers.SeparableConv2D if sep else layers.Conv2D
    x = Conv(f, k, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def build(name, norm_mean, norm_std, aug=False, width=32, drop=0.3, sep=False, half=False, rot=0.04, noise=0.05,
          stages=3, convs=2, zoom=0.0, head="gap", coords=False):
    inp = keras.Input((32, 32), name="image")
    x = layers.Reshape((32, 32, 1))(inp)
    x = layers.Normalization(mean=norm_mean, variance=norm_std ** 2)(x)
    if aug:
        # spectrum-aware: small rotations only (rotating the source image rotates its spectrum);
        # no translation/flip, since the magnitude spectrum is always centred and flips swap letters
        if rot:
            x = layers.RandomRotation(rot, fill_mode="constant", fill_value=0.0)(x)
        if zoom:   # scaling the source digit scales its spectrum (inversely): a valid, label-preserving change
            x = layers.RandomZoom((-zoom, zoom), fill_mode="constant", fill_value=0.0)(x)
        if noise:
            x = layers.GaussianNoise(noise)(x)
    if coords:  # after augmentation, so the radius channel is never rotated, zoomed or noised
        x = AddRadius()(x)
    if half:
        # point symmetry: rows 17..31 mirror rows 1..15, so rows 0..16 hold all information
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
    elif name == "bn_gap_cnn":
        w = width
        # `stages` x `convs` Conv-BN-ReLU layers; filters double at every stage (w, 2w, 4w, ...)
        for i in range(stages):
            for j in range(convs):
                x = conv_bn(x, w * 2 ** i, sep=sep and (i > 0 or j > 0))
            x = layers.MaxPooling2D()(x)
        # "gap": position-invariant average per channel; "flat": keeps where (= which frequency) each feature fires
        x = layers.GlobalAveragePooling2D()(x) if head == "gap" else layers.Flatten()(x)
        x = layers.Dropout(drop)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name=name)


def train(model, X, y, tr, va, epochs=40, lr=1e-3, bs=128, ls=0.0, wd=1e-4, tag="run", ema=False, targets=None):
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = keras.optimizers.schedules.CosineDecay(lr, steps)
    model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=wd, use_ema=ema, ema_momentum=0.99),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=ls),
                  metrics=["accuracy"])
    Y = keras.utils.to_categorical(y, len(CLASSES))
    Ytr = Y[tr] if targets is None else targets[tr]   # soft targets (distillation) for training only; validation stays hard
    t0 = time.time()
    h = model.fit(X[tr], Ytr, validation_data=(X[va], Y[va]), epochs=epochs, batch_size=bs, verbose=0)
    train_time = time.time() - t0
    # with EMA, fit() swaps in the averaged weights only at the end, so the history holds the raw weights' scores
    ema_val = float(model.evaluate(X[va], Y[va], verbose=0)[1]) if ema else None
    best = int(np.argmax(h.history["val_accuracy"]))
    # inference time: batch of 1000, median of 5 runs after warm-up
    xb = X[va][:1000]
    model.predict(xb, verbose=0)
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
    return res


def elongation(imgs, L=5.0):
    """Shape of the source image's autocorrelation, computed from the log-magnitude spectrum without phase
    (Wiener-Khinchin). sqrt(major / minor eigenvalue) of its second-moment matrix: ~1 for round digits,
    large for a single straight stroke ("1"). L = 5 is the log scale chosen by phase retrieval (notebook 1.4)."""
    P = np.fft.ifftshift(np.expm1(np.asarray(imgs, "float64") * L) ** 2, axes=(-2, -1))
    A = np.clip(np.real(np.fft.fftshift(np.fft.ifft2(P), axes=(-2, -1))), 0, None)
    A = A / A.sum((-2, -1), keepdims=True)
    v, u = np.mgrid[:32, :32] - 16.0
    cvv, cuu, cuv = (A * v * v).sum((-2, -1)), (A * u * u).sum((-2, -1)), (A * u * v).sum((-2, -1))
    half_trace, det = (cvv + cuu) / 2, cvv * cuu - cuv ** 2
    disc = np.sqrt(np.maximum(half_trace ** 2 - det, 0))
    return np.sqrt((half_trace + disc) / (half_trace - disc))
