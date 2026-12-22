"""Fit a diagonal Gaussian mixture with Expectation-Maximization."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .kmeans import fit_kmeans


@dataclass(frozen=True)
class GMMResult:
    """Parameters, posterior assignments and diagnostics from the best run."""

    labels: np.ndarray
    responsibilities: np.ndarray
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    mean_log_likelihood_history: np.ndarray
    n_iter: int
    converged: bool
    elapsed: float

    @property
    def mean_log_likelihood(self) -> float:
        return float(self.mean_log_likelihood_history[-1])


def _e_step(
    features: np.ndarray,
    log_weights: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> tuple[np.ndarray, float]:
    #The log determinant is the sum of the log variances for diagonal covariance
    log_scales = features.shape[1] * np.log(2 * np.pi) + np.log(variances).sum(axis=1)
    log_joint = np.empty((len(features), len(means)))
    for cluster, mean in enumerate(means):
        standardized = features - mean
        standardized /= np.sqrt(variances[cluster])
        squared = np.einsum("nd,nd->n", standardized, standardized)
        log_joint[:, cluster] = log_weights[cluster] - 0.5 * (log_scales[cluster] + squared)

    #Subtract the row maxima before computing the posterior normalisers
    if not np.isfinite(log_joint).all():
        raise ValueError("Non-finite Gaussian log density. Rescale the features.")
    row_max = log_joint.max(axis=1, keepdims=True)
    log_joint -= row_max
    log_normalizer = logsumexp(log_joint, axis=1, keepdims=True)
    mean_log_likelihood = float((row_max + log_normalizer).mean())
    if not np.isfinite(mean_log_likelihood):
        raise ValueError("Non-finite mean log-likelihood. Rescale the features.")
    return log_joint - log_normalizer, mean_log_likelihood


def _m_step(
    features: np.ndarray, log_responsibilities: np.ndarray, min_variance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    #Normalise over samples for each weighted mean and variance in the M-step
    #Shift each column before exponentiating to retain weak components
    column_max = log_responsibilities.max(axis=0)
    normalized = np.exp(log_responsibilities - column_max)
    scaled_counts = normalized.sum(axis=0)
    normalized /= scaled_counts
    log_counts = column_max + np.log(scaled_counts)
    log_weights = log_counts - logsumexp(log_counts)
    means = normalized.T @ features

    variances = np.empty_like(means)
    for cluster, mean in enumerate(means):
        residuals = features - mean
        variances[cluster] = np.einsum(
            "n,nd,nd->d", normalized[:, cluster], residuals, residuals
        )
    #The constrained optimum clips each diagonal variance independently
    np.maximum(variances, min_variance, out=variances)
    return log_weights, means, variances


def fit_gmm(
    features: np.ndarray,
    k: int,
    *,
    n_init: int = 5,
    max_iter: int = 300,
    tol: float = 1e-4,
    min_variance: float = 1e-6,
    seed: int = 42,
) -> GMMResult:
    """Fit on feature rows and time all restarts, including K-means initialisation.

    The tolerance applies to changes in the mean log-likelihood per sample.
    The history starts at initialisation and includes one value per EM update.
    """
    features = np.asarray(features)
    if features.ndim != 2 or not features.size or features.dtype.kind not in "iuf":
        raise ValueError("Features must be a nonempty two-dimensional real array.")
    features = features.astype(np.float64, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite.")
    for name, value in (("k", k), ("n_init", n_init), ("max_iter", max_iter)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer.")
    if k > len(features):
        raise ValueError("k cannot exceed the number of feature rows.")
    tol, min_variance = float(tol), float(min_variance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    if not np.isfinite(min_variance) or min_variance <= 0:
        raise ValueError("min_variance must be finite and positive.")

    started = perf_counter()
    rng = np.random.default_rng(seed)
    rows = np.arange(len(features))
    best_score = -np.inf

    for _ in range(n_init):
        #Estimate the initial mixture from a hard partition produced by our K-means
        init_seed = int(rng.integers(np.iinfo(np.int64).max))
        initial = fit_kmeans(features, k, n_init=1, seed=init_seed)
        hard_assignments = np.full((len(features), k), -np.inf)
        hard_assignments[rows, initial.labels] = 0.0
        log_weights, means, variances = _m_step(features, hard_assignments, min_variance)
        log_responsibilities, score = _e_step(features, log_weights, means, variances)
        history = [score]

        for iteration in range(1, max_iter + 1):
            log_weights, means, variances = _m_step(
                features, log_responsibilities, min_variance
            )
            log_responsibilities, score = _e_step(features, log_weights, means, variances)
            converged = abs(score - history[-1]) <= tol
            history.append(score)
            if converged:
                break

        if score > best_score:
            best_score = score
            best_parameters = log_weights, means, variances
            best_posterior = log_responsibilities
            best_history = history
            best_iteration, best_converged = iteration, converged

    log_weights, means, variances = best_parameters
    return GMMResult(
        labels=best_posterior.argmax(axis=1),
        responsibilities=np.exp(best_posterior),
        weights=np.exp(log_weights),
        means=means,
        variances=variances,
        mean_log_likelihood_history=np.array(best_history),
        n_iter=best_iteration,
        converged=best_converged,
        elapsed=perf_counter() - started,
    )
