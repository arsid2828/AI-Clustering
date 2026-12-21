"""Load and sample MNIST_784 from OpenML."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_openml

from .preprocessing import normalize_pixels, validate_pixels

OPENML_ID = 554
MNIST_SHAPE = (70_000, 784)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SUBSET_SIZE = 500
DEFAULT_SEED = 42


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Return the raw pixels and separate digit labels in OpenML row order."""
    #Let scikit-learn manage the downloaded files and reuse its local OpenML cache
    pixels, labels = fetch_openml(
        data_id=OPENML_ID,
        data_home=DATA_DIR,
        cache=True,
        as_frame=False,
        parser="pandas",
        return_X_y=True,
    )
    if pixels.shape != MNIST_SHAPE:
        raise ValueError(f"Expected MNIST shape {MNIST_SHAPE}, got {pixels.shape}.")
    validate_pixels(pixels)

    #OpenML digit labels are nominal categories, so the parser may return text
    if labels.shape != (MNIST_SHAPE[0],):
        raise ValueError(f"Expected one digit label per row, got {labels.shape}.")
    if not np.isin(labels.astype(str), list("0123456789")).all():
        raise ValueError("MNIST labels must be digits in [0, 9].")

    return pixels, labels


def sample_subset(
    pixels: np.ndarray,
    labels: np.ndarray,
    subset_size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return selected pixels, labels and zero-based indices into the input rows."""
    row_count = len(pixels)
    if not 1 <= subset_size <= row_count:
        raise ValueError(f"Subset size must be between 1 and {row_count}.")
    if labels.shape != (row_count,):
        raise ValueError("Expected one digit label per pixel row.")

    #Draw indices from the row count alone, then preserve their alignment with both arrays
    rng = np.random.default_rng(seed)
    row_indices = rng.choice(row_count, size=subset_size, replace=False)
    return pixels[row_indices], labels[row_indices], row_indices


def main() -> None:
    """Load MNIST and print a validation summary for a normalized subset."""
    parser = argparse.ArgumentParser(description="Validate MNIST loading and preprocessing.")
    parser.add_argument("--subset-size", type=int, default=DEFAULT_SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if not 1 <= args.subset_size <= MNIST_SHAPE[0]:
        parser.error(f"--subset-size must be between 1 and {MNIST_SHAPE[0]}.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")

    #Run the same load, sample and scale operations available to future experiments
    pixels, labels = load_mnist()
    subset_pixels, subset_labels, row_indices = sample_subset(
        pixels, labels, args.subset_size, args.seed
    )
    normalized = normalize_pixels(subset_pixels)
    _, _, repeated_indices = sample_subset(pixels, labels, args.subset_size, args.seed)
    if not np.array_equal(row_indices, repeated_indices):
        raise RuntimeError("Repeating the seed returned different row indices.")

    print(f"MNIST_784 (OpenML {OPENML_ID}) cache: {DATA_DIR / 'openml'}")
    print(f"Full pixels: {pixels.shape}, {pixels.dtype}, [{pixels.min()}, {pixels.max()}]")
    print(f"Full labels: {labels.shape}, {labels.dtype}, [{labels.min()}, {labels.max()}]")
    print(f"Subset seed: {args.seed}")
    print(
        f"Normalized pixels: {normalized.shape}, {normalized.dtype}, "
        f"[{normalized.min():g}, {normalized.max():g}]"
    )
    print(f"Subset labels: {subset_labels.shape}, {subset_labels.dtype}")
    print(f"Original row indices: {row_indices.shape}, {row_indices.dtype}")
    print("Validated pixel and label values. The same seed reproduced the subset.")


if __name__ == "__main__":
    main()
