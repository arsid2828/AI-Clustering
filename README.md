# AI-Clustering

Assignment 3 for Foundations of Artificial Intelligence at Ca' Foscari University of Venice. The project compares K-means, a diagonal-covariance Gaussian mixture, and Normalized Cut on MNIST_784 using PCA and RBF Kernel PCA. Digit labels are reserved for evaluation with normalized mutual information.

## Project layout

| Path | Contents |
| --- | --- |
| `.venv/` | Local Python virtual environment |
| `data/` | Local MNIST data and cache |
| `figures/` | Figures for the report |
| `references/` | Local assignment specification, feedback, and lecture slides |
| `results/` | Experiment metrics and cluster assignments |
| `src/` | Python source code |
| `report.docx` | Final report, produced after the experiments |

Git excludes the environment, data, and course materials. Empty directories are local, so create them as needed in a fresh clone.

## Environment setup

Use 64-bit Python 3.13.5. Run these commands in PowerShell from the repository root. If Python 3.13 is installed outside the standard location on your path, set `$python313` to the full path of its executable.

```powershell
$python313 = (Get-Command python -All | Where-Object Source -Like '*\Python313\python.exe' | Select-Object -First 1).Source
& $python313 --version
& $python313 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements.txt` pins the package versions validated on Windows x64. These commands use the virtual environment directly and install the CPU package stack.

## Run the clustering comparison

Run a small integration experiment from the repository root.

```powershell
.\.venv\Scripts\python.exe -m src.experiment --name smoke-500 --subset-size 500 --dimensions 2 20 --clusters 5 10 15 --model-seeds 42 43
```

Use a fresh name for each run. See `python -m src.experiment --help` for the grid and runtime options. The default grid uses dimensions 2, 5, 10, 20, 50, 100 and 200, every cluster count from 5 to 15, and Kernel PCA bandwidths of 0.5, 1 and 2 times the estimated median pairwise distance. The default sample and model seeds are 42. The sample seed also controls the bandwidth estimate and Kernel PCA eigensolver.

Each completed run writes three files under `results/<name>/`.

- `metrics.csv` records arithmetic NMI, actual cluster counts, objective diagnostics and times in seconds. Reduction time is shared by all fits on the same representation. Graph time is shared by the Normalized Cut fits on that representation. Fit time includes all initialisations and restarts, including K-means initialisation for the GMM.
- `assignments.npz` contains `cluster_labels`, indexed by the zero-based `run_id` in the metrics file. Each row is aligned with `row_indices` (original zero-based OpenML row indices) and `digit_labels` (ground truth for evaluation).
- `metadata.json` records the configuration, model settings, bandwidth estimate and software versions.
