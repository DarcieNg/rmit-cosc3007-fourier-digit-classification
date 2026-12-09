"""Run Cell 1 of the reduced notebook verbatim, save the model, and score the untouched 10% test split."""
import sys, os, json, time, platform, nbformat as nbf

SID = sys.argv[1] if len(sys.argv) > 1 else "s1234567"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission")
nb = nbf.read(os.path.join(SUB, f"{SID}_project1_reduced_notebook.ipynb"), as_version=4)
cell1 = [c for c in nb.cells if c.cell_type == "code"][0].source

os.chdir(SUB)  # notebook expects student_dataset.npz in its own directory
ns = {}
t0 = time.time()
exec(cell1, ns)
train_time = time.time() - t0

np, model, predict_fn = ns["np"], ns["model"], ns["predict_fn"]
model.save(f"{SID}_project1_model.keras")

X_all, y_all, CLASSES = ns["X_all"], ns["y_all"], ns["CLASSES"]
te, va = ns["te_idx"], ns["va_idx"]
res = dict(val_acc=float(np.mean(predict_fn(X_all[va]) == CLASSES[y_all[va]])),
           test_acc=float(np.mean(predict_fn(X_all[te]) == CLASSES[y_all[te]])),
           train_time_s=round(train_time, 1),
           trainable_params=int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
           total_params=int(model.count_params()),
           history={k: [float(v) for v in vs] for k, vs in ns["history"].history.items()},
           platform=platform.platform(), python=platform.python_version())
with open(os.path.join(ROOT, "experiments", "results", "final.json"), "w") as f:
    json.dump(res, f)
print(json.dumps({k: v for k, v in res.items() if k != "history"}))
