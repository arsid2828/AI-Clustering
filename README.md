# MNIST Clustering

Assignment 3 compares K-means, Gaussian Mixture Models and Normalized Cut on MNIST using PCA and Kernel PCA.

## Folders

- `src/` contains the Python code.
- `data/` stores MNIST, downloaded automatically on the first run.
- `figures/` contains the plots used in the report.
- `results/` stores the metrics and cluster assignments for each run.
- `references/` contains the assignment and lecture slides (local only).

## Setup

Run once in PowerShell from the project folder using Python 3.13.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Quick test on 500 images

```powershell
.\.venv\Scripts\python.exe -m src.experiment --name quick-test --dimensions 2 20 --clusters 5 10 15
```

Full experiment on 5,000 images

```powershell
.\.venv\Scripts\python.exe -m src.experiment --name full-run --subset-size 5000
```

Use a new `--name` for each run. Results go to `results/<name>/`.
