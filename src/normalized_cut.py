"""Fit the multiway spectral relaxation of Normalized Cut on a sparse graph."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class AffinityGraph:
    """Weighted graph that can be reused across cluster counts."""

    matrix: csr_matrix
    n_neighbors: int
    sigma: float | None
    n_connected_components: int
    elapsed: float


@dataclass(frozen=True)
class NormalizedCutResult:
    """Discrete partition, its Normalized Cut value and fit time."""

    labels: np.ndarray
    cut_value: float
    elapsed: float


def build_affinity_graph(features: np.ndarray, *, n_neighbors: int = 15) -> AffinityGraph:
    """Build the symmetric union of an RBF-weighted nearest-neighbor graph."""
    features = np.asarray(features)
    if features.ndim != 2 or not features.size or features.dtype.kind not in "iuf":
        raise ValueError("Features must be a nonempty two-dimensional real array.")
    features = features.astype(np.float64, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite.")
    if (
        isinstance(n_neighbors, (bool, np.bool_))
        or not isinstance(n_neighbors, (int, np.integer))
        or not 1 <= n_neighbors < len(features)
    ):
        raise ValueError("n_neighbors must be an integer from 1 to the number of rows minus 1.")

    started = perf_counter()
    neighbors = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", n_jobs=1)
    #Query the fitted points without adding self-loops
    directed = neighbors.fit(features).kneighbors_graph(mode="distance")
    distances = directed.data
    if not np.isfinite(distances).all():
        raise ValueError("Neighbor distances overflowed. Rescale the features.")

    positive = distances[distances > 0]
    sigma = float(np.median(positive)) if positive.size else None
    if sigma is None:
        #Identical neighbors still get a unit affinity
        distances.fill(1.0)
    else:
        with np.errstate(over="ignore"):
            distances[:] = np.exp(-0.5 * (distances / sigma) ** 2)

    #Keep an edge when either endpoint selected the other
    affinity = directed.maximum(directed.T)
    affinity.eliminate_zeros()
    n_components = connected_components(affinity, directed=False, return_labels=False)
    return AffinityGraph(affinity, n_neighbors, sigma, n_components, perf_counter() - started)


def fit_normalized_cut(
    graph: AffinityGraph, k: int, *, seed: int = 42
) -> NormalizedCutResult:
    """Cluster a precomputed affinity graph and time the spectral fit."""
    affinity = graph.matrix
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 2 <= k < affinity.shape[0]
    ):
        raise ValueError("k must be an integer from 2 to the number of vertices minus 1.")
    if np.any(np.diff(affinity.indptr) == 0):
        raise ValueError("The affinity graph has isolated vertices. Increase n_neighbors.")

    model = SpectralClustering(
        n_clusters=k,
        n_components=k,
        affinity="precomputed",
        eigen_solver="arpack",
        assign_labels="cluster_qr",
        random_state=seed,
    )
    started = perf_counter()
    labels = model.fit_predict(affinity)
    elapsed = perf_counter() - started

    clusters, membership = np.unique(labels, return_inverse=True)
    if len(clusters) != k:
        raise RuntimeError(f"Spectral clustering returned {len(clusters)} nonempty clusters for k={k}.")
    #Each cluster contributes its outgoing cut weight divided by its weighted volume
    edges = affinity.tocoo(copy=False)
    sources = membership[edges.row]
    crossing = sources != membership[edges.col]
    volumes = np.bincount(sources, weights=edges.data, minlength=k)
    cuts = np.bincount(sources[crossing], weights=edges.data[crossing], minlength=k)
    cut_value = float(np.sum(cuts / volumes))
    return NormalizedCutResult(labels, cut_value, elapsed)
