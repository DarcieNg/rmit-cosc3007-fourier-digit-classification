"""Knowledge distillation (Hinton et al., 2015) into the final architecture d2: same size, same inference time.
Stage 1 trains four teachers (different architectures / seeds, each within noise of d2) on the training split and
saves their probabilities. Stage 2 trains d2 students on  alpha * one-hot label + (1 - alpha) * mean teacher probability.
Teachers and soft targets use the training split only; validation and test labels are never used for training.
Usage: python run_distill.py            (finished teachers / students are skipped)
Writes models/teacher_<tag>.keras, results/teacher_<tag>_probs.npy, results/kd_<tag>_s<seed>.json (+ _valpred.npy)."""
from common import *

TEACHERS = {   # tag: (seed, model changes, training changes); seeds differ from the students' 42 / 43
    "d2":         (45, {}, {}),
    "flat":       (46, dict(head="flat"), {}),
    "coord_flat": (47, dict(head="flat", coords=True), {}),
    "lr2e3":      (48, {}, dict(lr=2e-3)),
}
STUDENTS = {"a05": 0.5, "a00": 0.0}       # weight of the hard label in the target
SEEDS = [42, 43]
os.makedirs(os.path.join(os.path.dirname(OUT), "models"), exist_ok=True)
X, y, tr, va, te = load_split()
mu, sd = float(X[tr].mean()), float(X[tr].std())

probs = []
for tag, (seed, mcfg, tcfg) in TEACHERS.items():
    ppath = os.path.join(OUT, f"teacher_{tag}_probs.npy")
    if not os.path.exists(ppath):
        print(time.strftime("%H:%M:%S"), "training teacher", tag, flush=True)
        set_seed(seed)
        m = build("bn_gap_cnn", mu, sd, aug=True, width=24, **mcfg)
        train(m, X, y, tr, va, epochs=30, tag=f"teacher_{tag}", **tcfg)
        m.save(os.path.join(os.path.dirname(OUT), "models", f"teacher_{tag}.keras"))
        np.save(ppath, m.predict(X, batch_size=512, verbose=0).astype("float32"))   # inference mode: no augmentation
    probs.append(np.load(ppath))
teacher = np.mean(probs, axis=0)
print(f"teacher ensemble (mean probability): val {np.mean(teacher[va].argmax(1) == y[va]):.4f} | "
      f"train {np.mean(teacher[tr].argmax(1) == y[tr]):.4f}", flush=True)

onehot = keras.utils.to_categorical(y, len(CLASSES))
for seed in SEEDS:
    for tag, alpha in STUDENTS.items():
        name = f"kd_{tag}_s{seed}"
        if os.path.exists(os.path.join(OUT, f"{name}.json")):
            print(name, "already done", flush=True); continue
        print(time.strftime("%H:%M:%S"), "training student", name, flush=True)
        set_seed(seed)
        m = build("bn_gap_cnn", mu, sd, aug=True, width=24)
        train(m, X, y, tr, va, epochs=30, tag=name, targets=alpha * onehot + (1 - alpha) * teacher)
        np.save(os.path.join(OUT, f"{name}_valpred.npy"), m.predict(X[va], verbose=0).argmax(1).astype("int8"))
        m.save(os.path.join(os.path.dirname(OUT), "models", f"{name}.keras"))
