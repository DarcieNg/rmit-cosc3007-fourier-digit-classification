"""Re-save the trained final model so that older Keras versions can load it (no retraining, identical weights).
The model trained with Keras 3.15.1 stores initializer arguments that Keras <= 3.14 rejects on loading.
This script rebuilds the architecture with Cell 1's own code, loads only the weights, and saves an uncompiled
model (no optimizer state). Run it with an older Keras (here 3.12.4 on Linux) — the file then loads with Keras 3.6+.
Usage: python resave_model.py <trained.keras> <out.keras>"""
import sys, os, nbformat as nbf
SRC, DST = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])   # before the chdir below
SUB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submission")
nb_path = next(os.path.join(SUB, f) for f in os.listdir(SUB) if f.endswith("_project1_reduced_notebook.ipynb"))
cell1 = [c for c in nbf.read(nb_path, 4).cells if c.cell_type == "code"][0].source
os.chdir(SUB)
ns = {}
exec(cell1.split("model = build_model()")[0], ns)        # imports, data, split, MU / SD, build_model(); no training
np, keras = ns["np"], ns["keras"]
model = ns["build_model"]()
model.load_weights(SRC)
X, y, va, te = ns["X_all"], ns["y_all"], ns["va_idx"], ns["te_idx"]
print(f"Keras {keras.__version__} | val {np.mean(model.predict(X[va], verbose=0).argmax(1) == y[va]):.4f} "
      f"| test {np.mean(model.predict(X[te], verbose=0).argmax(1) == y[te]):.4f}")
model.save(DST)
print("saved", DST)
