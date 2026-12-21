"""Validate, normalize and reduce grayscale pixel matrices."""

from math import isfinite
from time import perf_counter

import numpy as np
from sklearn.decomposition import KernelPCA, PCA


def validate_pixels(pixels: np.ndarray, *, normalized: bool = False) -> None:
    """Require a nonempty 2D matrix with valid grayscale pixel values."""
    if pixels.ndim != 2 or not pixels.size:
        raise ValueError("Pixels must be a nonempty two-dimensional array.")
    if pixels.dtype.kind not in "iuf":
        raise ValueError("Pixels must have a real numeric data type.")

    #NaN propagates through the extrema, so the bounds check also detects missing values
    pixel_max = 1 if normalized else 255
    if not 0 <= pixels.min() <= pixels.max() <= pixel_max:
        raise ValueError(f"Pixels must be finite and in [0, {pixel_max}].")


def normalize_pixels(pixels: np.ndarray) -> np.ndarray:
    """Return a float32 pixel matrix scaled to [0, 1]."""
    validate_pixels(pixels)
    return np.divide(pixels, 255, dtype=np.float32)


def estimate_median_distance(
    pixels: np.ndarray, *, n_pairs: int = 4096, seed: int = 42
) -> float:
    """Estimate the median Euclidean distance using unique unordered row pairs."""
    validate_pixels(pixels, normalized=True)
    row_count = len(pixels)
    if row_count < 2:
        raise ValueError("Estimating pairwise distance requires at least two rows.")
    if n_pairs < 1:
        raise ValueError("The pair count must be positive.")

    #Number the pairs (i, j) with i < j in blocks starting at j * (j - 1) / 2
    rows = np.arange(row_count, dtype=np.int64)
    pair_starts = rows * (rows - 1) // 2
    pair_count = row_count * (row_count - 1) // 2
    rng = np.random.default_rng(seed)
    ranks = rng.choice(pair_count, size=min(n_pairs, pair_count), replace=False)
    second_rows = np.searchsorted(pair_starts, ranks, side="right") - 1
    first_rows = ranks - pair_starts[second_rows]

    #Compute only the selected distances and accumulate them in double precision
    differences = np.subtract(pixels[first_rows], pixels[second_rows], dtype=np.float64)
    return float(np.median(np.linalg.norm(differences, axis=1)))


def sigma_to_gamma(sigma: float) -> float:
    """Convert a positive RBF bandwidth to scikit-learn's gamma."""
    sigma = float(sigma)
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("RBF sigma must be finite and strictly positive.")

    #Divide twice to avoid squaring a potentially large bandwidth
    gamma = (0.5 / sigma) / sigma
    if not isfinite(gamma) or gamma <= 0:
        raise ValueError("RBF sigma must produce a finite, positive gamma.")
    return gamma


def fit_pca(
    pixels: np.ndarray, n_components: int
) -> tuple[np.ndarray, PCA, float, dict[str, object]]:
    """Return scores, the fitted PCA, fit-transform seconds and model parameters."""
    validate_pixels(pixels, normalized=True)
    if len(pixels) < 2 or not 1 <= n_components <= min(pixels.shape):
        raise ValueError("PCA requires at least two rows and a valid component count.")

    #Full SVD gives the covariance directions while retaining their variance scales
    features = pixels.astype(np.float64, copy=False)
    model = PCA(n_components=n_components, svd_solver="full", whiten=False)
    started = perf_counter()
    reduced = model.fit_transform(features)
    elapsed = perf_counter() - started
    return reduced, model, elapsed, model.get_params()


def fit_rbf_kernel_pca(
    pixels: np.ndarray, n_components: int, sigma: float, *, seed: int = 42
) -> tuple[np.ndarray, KernelPCA, float, dict[str, object]]:
    """Return scores, the fitted Kernel PCA, fit-transform seconds and parameters."""
    validate_pixels(pixels, normalized=True)
    if not 1 <= n_components < len(pixels):
        raise ValueError("Kernel PCA component count must be smaller than the row count.")

    #ARPACK extracts the leading eigenvectors of the centered RBF Gram matrix
    features = pixels.astype(np.float64, copy=False)
    model = KernelPCA(
        n_components=n_components,
        kernel="rbf",
        gamma=sigma_to_gamma(sigma),
        eigen_solver="arpack",
        random_state=seed,
        n_jobs=1,
        fit_inverse_transform=False,
    )
    started = perf_counter()
    reduced = model.fit_transform(features)
    elapsed = perf_counter() - started
    parameters = model.get_params()
    parameters["sigma"] = float(sigma)
    return reduced, model, elapsed, parameters
