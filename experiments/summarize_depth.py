"""Summarise the depth ablation: mean ± SD over seeds of validation accuracy, plus size and speed.
Usage: python summarize_depth.py"""
import os, json, glob, re
import numpy as np, pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = []
for f in glob.glob(os.path.join(OUT, "depth_*_s*.json")):
    r = json.load(open(f)); tag, seed = re.match(r"depth_(\w+?)_s(\d+)", r["tag"]).groups()
    rows.append(dict(depth=tag, seed=int(seed), params=r["trainable"], final_val=r["final_val_acc"],
                     best_val=r["best_val_acc"], final_train=r["final_train_acc"],
                     train_s=r["train_time_s"], infer_ms_1k=r["infer_ms_per_1000"]))
if not rows:
    raise SystemExit("no depth_*.json results yet")
df = pd.DataFrame(rows).sort_values(["depth", "seed"])
order = [d for d in ["s2", "d1", "d2", "d3"] if d in set(df.depth)]
g = df.groupby("depth").agg(seeds=("seed", "count"), params=("params", "first"),
                            val_mean=("final_val", "mean"), val_sd=("final_val", "std"),
                            train_mean=("final_train", "mean"), train_s=("train_s", "mean"),
                            infer_ms_1k=("infer_ms_1k", "median")).loc[order]
g["val_se"] = g.val_sd / np.sqrt(g.seeds)
print("Per run:\n", df.to_string(index=False, float_format="{:.4f}".format), "\n")
print("By depth (final-epoch validation accuracy, mean ± SD over seeds):\n", g.to_string(float_format="{:.4f}".format))
