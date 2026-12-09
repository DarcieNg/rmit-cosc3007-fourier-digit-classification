"""Resumable CPU run of the training-budget experiment (section 4.9), trained in chunks of a few epochs.
Usage: python run_budget_cpu.py <epochs> <batch> <seed> <seconds_available>
Writes results/budget_e<epochs>_b<batch>_s<seed>_cpu.json when the run is complete ("_cpu": not comparable for timing)."""
import sys, shutil
from common import *

E, BS, SEED_RUN, BUDGET_S = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
name = f"budget_e{E}_b{BS}_s{SEED_RUN}_cpu"
ck = os.path.join(os.path.expanduser("~/scratch/ckpt"), name); os.makedirs(ck, exist_ok=True)
mpath, spath = os.path.join(ck, "model.keras"), os.path.join(ck, "state.json")
X, y, tr, va, te = load_split()
Y = keras.utils.to_categorical(y, len(CLASSES))
t_start = time.time()
if os.path.exists(spath):
    st = json.load(open(spath)); model = keras.models.load_model(mpath)
else:
    set_seed(SEED_RUN)
    model = build("bn_gap_cnn", float(X[tr].mean()), float(X[tr].std()), aug=True, width=24)
    steps = E * int(np.ceil(len(tr) / BS))
    model.compile(optimizer=keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(1e-3, steps), weight_decay=1e-4),
                  loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
    st = dict(epoch=0, train_s=0.0, history={})
per_epoch = st["train_s"] / st["epoch"] if st["epoch"] else 60.0
while st["epoch"] < E and time.time() - t_start + per_epoch * 1.2 < BUDGET_S:
    set_seed(SEED_RUN * 1000 + st["epoch"])          # reproducible augmentation per epoch across resumes
    t = time.time()
    h = model.fit(X[tr], Y[tr], validation_data=(X[va], Y[va]), initial_epoch=st["epoch"], epochs=st["epoch"] + 1,
                  batch_size=BS, verbose=0)
    st["train_s"] += time.time() - t; st["epoch"] += 1; per_epoch = st["train_s"] / st["epoch"]
    for k, v in h.history.items(): st["history"].setdefault(k, []).extend(float(x) for x in v)
    model.save(mpath); json.dump(st, open(spath, "w"))
print(f"{name}: epoch {st['epoch']}/{E}, val_acc {st['history'].get('val_accuracy', [float('nan')])[-1]:.4f}, "
      f"{per_epoch:.0f} s/epoch", flush=True)
if st["epoch"] == E and not os.path.exists(os.path.join(OUT, name + ".json")):
    hv = st["history"]["val_accuracy"]; best = int(np.argmax(hv))
    res = dict(tag=name, epochs=E, batch=BS, seed=SEED_RUN, trainable=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
               final_val_acc=hv[-1], best_val_acc=hv[best], best_epoch=best + 1, final_train_acc=st["history"]["accuracy"][-1],
               train_time_s=round(st["train_s"], 1), platform="Linux VM, CPU only (timings not comparable)",
               history=st["history"])
    json.dump(res, open(os.path.join(OUT, name + ".json"), "w")); print("DONE", name, flush=True)
