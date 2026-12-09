# Fourier-Spectrum Digit Classification (COSC3007 Deep Learning, Project 1)

A compact CNN that classifies handwritten digits from their centred log-magnitude
Fourier spectra. Final model: 3 stages x 2 Conv-BN-ReLU (24/48/96 filters), global
average pooling, dropout 0.3; 162,465 parameters.

| Split | Accuracy |
|---|---|
| Validation (4-seed mean) | 86.59% (SD 0.13) |
| Held-out test | 84.63% |

## Layout

- `experiments/common.py`: data loading, model builder, training loop, helpers
- `experiments/run_*.py`: experiment scripts (depth, clean1, round 3/4, distillation, CPU budget)
- `experiments/full_notebook.ipynb`: all runnable code, organised by section
- `experiments/project1_report.ipynb`: report source (exported to PDF with `export_pdf.py`)
- `experiments/results/*.json`: experiment results
- `submission/`: final `.keras` model and the 3-cell reduced notebook

## Data

The datasets (`*.npz`) are course material and are not included. Place
`student_dataset.npz` next to the reduced notebook to run it.

## Environment

Python 3.11, TensorFlow / Keras 3 (model file loads with Keras 3.6 to 3.15).
