"""Execute both required paths of the reduced notebook, each in a fresh kernel. Usage: check_paths.py <sid> [A|B ...]"""
import sys, os, shutil, time, nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

SID = sys.argv[1]
paths = sys.argv[2:] or ["A", "B"]
SUB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submission")
inst = os.path.join(SUB, "instructor_dataset.npz")
if not os.path.exists(inst):  # execution check only, NOT an independent accuracy estimate
    shutil.copy(os.path.join(SUB, "student_dataset.npz"), inst)

nb = nbf.read(os.path.join(SUB, f"{SID}_project1_reduced_notebook.ipynb"), as_version=4)
code = [c for c in nb.cells if c.cell_type == "code"]
assert len(code) == 3, f"expected exactly 3 code cells, found {len(code)}"

for name, cells in {"A": [code[1], code[2]], "B": [code[0], code[2]]}.items():
    if name not in paths:
        continue
    sub = nbf.v4.new_notebook(); sub.cells = cells; sub.metadata = nb.metadata
    t = time.time()
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(sub, {"metadata": {"path": SUB}})
    out = "".join(o.get("text", "") for o in sub.cells[-1].outputs if o.output_type == "stream")
    print(f"path {name} ({'Cell2->Cell3' if name == 'A' else 'Cell1->Cell3'}) OK in {time.time()-t:.0f}s: {out.strip()}")
