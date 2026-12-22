"""Run the MNIST clustering comparison and export metrics and assignments."""

import argparse
import csv
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from .data import DEFAULT_SEED, DEFAULT_SUBSET_SIZE, MNIST_SHAPE, OPENML_ID
from .data import load_mnist, sample_subset
from .gmm import fit_gmm
from .kmeans import fit_kmeans
from .normalized_cut import AffinityGraph, build_affinity_graph, fit_normalized_cut
from .preprocessing import estimate_median_distance, fit_pca, fit_rbf_kernel_pca, normalize_pixels

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_DIMENSIONS = (2, 5, 10, 20, 50, 100, 200)
DEFAULT_CLUSTERS = tuple(range(5, 16))
DEFAULT_SIGMA_MULTIPLIERS = (0.5, 1.0, 2.0)
MEDIAN_PAIR_COUNT = 4096
KMEANS_SETTINGS = {"n_init": 10, "max_iter": 300}
GMM_SETTINGS = {"n_init": 5, "max_iter": 300, "tol": 1e-4, "min_variance": 1e-6}
METRIC_FIELDS = (
    "run_id", "reduction", "dimension", "kpca_sigma_multiplier", "kpca_sigma",
    "method", "k", "model_seed", "n_clusters_found", "nmi",
    "reduction_seconds", "graph_seconds", "fit_seconds",
    "graph_sigma", "graph_edges", "graph_connected_components", "n_iter", "converged",
    "inertia", "mean_log_likelihood", "normalized_cut",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Name for the output directory under results/.")
    parser.add_argument("--subset-size", type=int, default=DEFAULT_SUBSET_SIZE)
    parser.add_argument("--sample-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=(DEFAULT_SEED,))
    parser.add_argument("--dimensions", type=int, nargs="+", default=DEFAULT_DIMENSIONS)
    parser.add_argument("--clusters", type=int, nargs="+", default=DEFAULT_CLUSTERS)
    parser.add_argument("--sigma-multipliers", type=float, nargs="+", default=DEFAULT_SIGMA_MULTIPLIERS)
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--threads", type=int, default=1, help="Native thread limit during the experiment.")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("--name must start with a letter or digit and contain only letters, digits, _ or -.")
    if not 3 <= args.subset_size <= MNIST_SHAPE[0]:
        parser.error(f"--subset-size must be between 3 and {MNIST_SHAPE[0]}.")
    if any(not 0 <= seed < 2**32 for seed in (args.sample_seed, *args.model_seeds)):
        parser.error("Seeds must be in [0, 2**32 - 1].")
    max_dimension = min(MNIST_SHAPE[1], args.subset_size - 1)
    if any(not 1 <= d <= max_dimension for d in args.dimensions):
        parser.error(f"--dimensions must be between 1 and {max_dimension}.")
    if any(not 2 <= k < args.subset_size for k in args.clusters):
        parser.error("--clusters must be between 2 and the subset size minus 1.")
    if any(not np.isfinite(m) or m <= 0 for m in args.sigma_multipliers):
        parser.error("--sigma-multipliers must be finite and positive.")
    if not 1 <= args.neighbors < args.subset_size:
        parser.error("--neighbors must be between 1 and the subset size minus 1.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    for option in ("dimensions", "clusters", "sigma_multipliers", "model_seeds"):
        values = getattr(args, option)
        if len(set(values)) != len(values):
            parser.error(f"--{option.replace('_', '-')} must not contain duplicate values.")
    output_dir = RESULTS_DIR / args.name
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")
    return args


def reductions(pixels: np.ndarray, args: argparse.Namespace, median_distance: float):
    """Fit each requested representation once, before fitting the clusterers."""
    for d in args.dimensions:
        features, _, elapsed, _ = fit_pca(pixels, d)
        yield "pca", d, None, None, features, elapsed
    for multiplier in args.sigma_multipliers:
        sigma = multiplier * median_distance
        for d in args.dimensions:
            features, _, elapsed, _ = fit_rbf_kernel_pca(pixels, d, sigma, seed=args.sample_seed)
            yield "rbf_kernel_pca", d, multiplier, sigma, features, elapsed


def fit_models(features: np.ndarray, graph: AffinityGraph, k: int, seed: int):
    """Yield the labels, timed fit and objective diagnostics for each method."""
    kmeans = fit_kmeans(features, k, seed=seed, **KMEANS_SETTINGS)
    yield "kmeans", kmeans.labels, kmeans.elapsed, {
        "n_iter": kmeans.n_iter, "converged": kmeans.converged, "inertia": kmeans.inertia,
    }

    gmm = fit_gmm(features, k, seed=seed, **GMM_SETTINGS)
    yield "gmm", gmm.labels, gmm.elapsed, {
        "n_iter": gmm.n_iter, "converged": gmm.converged,
        "mean_log_likelihood": gmm.mean_log_likelihood,
    }

    ncut = fit_normalized_cut(graph, k, seed=seed)
    yield "normalized_cut", ncut.labels, ncut.elapsed, {
        "graph_seconds": graph.elapsed,
        "graph_sigma": graph.sigma,
        "graph_edges": graph.matrix.nnz // 2,
        "graph_connected_components": graph.n_connected_components,
        "normalized_cut": ncut.cut_value,
    }


def save_results(
    output_dir: Path,
    rows: list[dict],
    assignments: list[np.ndarray],
    row_indices: np.ndarray,
    digits: np.ndarray,
    metadata: dict,
) -> None:
    """Publish the complete output directory after all files have been written."""
    output_dir.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="experiment-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "output"
        staging.mkdir()
        with (staging / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(
            staging / "assignments.npz",
            row_indices=row_indices,
            digit_labels=digits.astype(np.uint8),
            cluster_labels=np.stack(assignments),
        )
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output_dir)


def main() -> None:
    args = parse_args()
    started = perf_counter()
    pixels, digits = load_mnist()
    subset, digits, row_indices = sample_subset(pixels, digits, args.subset_size, args.sample_seed)
    pixels = normalize_pixels(subset)

    rows = []
    assignments = []
    with threadpool_limits(limits=args.threads):
        median_started = perf_counter()
        median_distance = estimate_median_distance(
            pixels, n_pairs=MEDIAN_PAIR_COUNT, seed=args.sample_seed
        )
        median_seconds = perf_counter() - median_started
        for reduction, d, multiplier, sigma, features, reduction_seconds in reductions(
            pixels, args, median_distance
        ):
            graph = build_affinity_graph(features, n_neighbors=args.neighbors)
            print(
                f"{reduction} d={d} sigma={sigma}: "
                f"{graph.n_connected_components} connected component(s)",
                flush=True,
            )
            for k in args.clusters:
                for seed in args.model_seeds:
                    for method, labels, fit_seconds, diagnostics in fit_models(features, graph, k, seed):
                        nmi = normalized_mutual_info_score(digits, labels, average_method="arithmetic")
                        rows.append({
                            "run_id": len(rows),
                            "reduction": reduction,
                            "dimension": d,
                            "kpca_sigma_multiplier": multiplier,
                            "kpca_sigma": sigma,
                            "method": method,
                            "k": k,
                            "model_seed": seed,
                            "n_clusters_found": np.unique(labels).size,
                            "nmi": nmi,
                            "reduction_seconds": reduction_seconds,
                            "fit_seconds": fit_seconds,
                            **diagnostics,
                        })
                        assignments.append(labels.astype(np.uint32))

    settings = {
        "kmeans": KMEANS_SETTINGS,
        "gmm": GMM_SETTINGS,
        "normalized_cut": {"eigen_solver": "arpack", "assign_labels": "cluster_qr"},
        "pca": {"svd_solver": "full", "whiten": False},
        "rbf_kernel_pca": {"eigen_solver": "arpack", "seed": args.sample_seed},
    }
    metadata = {
        "dataset": {"name": "MNIST_784", "openml_id": OPENML_ID, "pixel_scaling": "[0, 1]"},
        "configuration": vars(args),
        "settings": settings,
        "nmi_average_method": "arithmetic",
        "median_pair_count": min(MEDIAN_PAIR_COUNT, args.subset_size * (args.subset_size - 1) // 2),
        "median_distance": median_distance,
        "median_distance_seconds": median_seconds,
        "run_count": len(rows),
        "elapsed_before_export_seconds": perf_counter() - started,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        },
    }
    output_dir = RESULTS_DIR / args.name
    save_results(output_dir, rows, assignments, row_indices, digits, metadata)
    print(f"Saved {len(rows)} runs to {output_dir}")


if __name__ == "__main__":
    main()
