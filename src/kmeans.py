
from dataclasses import dataclass
from time import perf_counter

import numpy as np

@dataclass(frozen=True)
class KMeansResult:
    labels: np.ndarray
    centroids: np.ndarray
    inertia: float
    n_iter: int
    converged: bool
    elapsed: float


def _squared_distances(features: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    differences = features - centroid
    return np.einsum("ij,ij->i", differences, differences)


def _initial_centroids(
    features: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    available = np.ones(len(features), dtype=bool)
    centroids = np.empty((k, features.shape[1]), dtype=features.dtype)
    closest = np.full(len(features), np.inf)
    index = rng.integers(len(features))

    for cluster in range(k):
        if cluster:
            #Sample in proportion to the squared distance to the closest seed
            total = closest.sum()
            if not np.isfinite(total):
                raise ValueError("Squared distances overflowed. Rescale the features.")
            if total > 0:
                index = rng.choice(len(features), p=closest / total)
            else:
                #All distinct locations are covered, so choose an unused row
                index = rng.choice(np.flatnonzero(available))
        centroids[cluster] = features[index]
        available[index] = False
        closest = np.minimum(closest, _squared_distances(features, centroids[cluster]))
    return centroids


def fit_kmeans(
    features: np.ndarray,
    k: int,
    *,
    n_init: int = 10,
    max_iter: int = 300,
    seed: int = 42,
) -> KMeansResult:
    features = np.asarray(features)
    if features.ndim != 2 or not features.size or features.dtype.kind not in "iuf":
        raise ValueError("Features must be a nonempty two-dimensional real array.")
    features = features.astype(np.float64, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite.")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= len(features)
    ):
        raise ValueError("k must be an integer between 1 and the number of rows.")
    for name, value in (("n_init", n_init), ("max_iter", max_iter)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer.")

    started = perf_counter()
    rng = np.random.default_rng(seed)
    rows = np.arange(len(features))
    distances = np.empty((len(features), k))
    best_inertia = np.inf

    for _ in range(n_init):
        centroids = _initial_centroids(features, k, rng)
        previous = None
        for iteration in range(1, max_iter + 1):
            #Minimise the distortion for fixed centroids, retaining previous labels on ties
            for cluster, centroid in enumerate(centroids):
                distances[:, cluster] = _squared_distances(features, centroid)
            labels = distances.argmin(axis=1)
            residuals = distances[rows, labels]
            if previous is not None:
                tied = distances[rows, previous] == residuals
                labels[tied] = previous[tied]

            #Give each empty cluster a distant point from a cluster that can spare it
            counts = np.bincount(labels, minlength=k)
            for empty in np.flatnonzero(counts == 0):
                donor = np.argmax(np.where(counts[labels] > 1, residuals, -np.inf))
                counts[labels[donor]] -= 1
                labels[donor] = empty
                counts[empty] = 1

            #Minimise the distortion for fixed labels by taking each cluster mean
            centroids = np.zeros_like(centroids)
            np.add.at(centroids, labels, features)
            centroids /= counts[:, None]
            converged = np.array_equal(labels, previous)
            if converged:
                break
            previous = labels

        residuals = features - centroids[labels]
        inertia = float(np.einsum("ij,ij->", residuals, residuals))
        if not np.isfinite(inertia):
            raise ValueError("Inertia overflowed. Rescale the features.")
        if inertia < best_inertia:
            best_labels, best_centroids = labels, centroids
            best_inertia, best_iteration, best_converged = inertia, iteration, converged

    return KMeansResult(
        best_labels, best_centroids, best_inertia, best_iteration,
        best_converged, perf_counter() - started,
    )
