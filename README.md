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
