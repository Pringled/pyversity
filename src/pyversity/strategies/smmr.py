import numpy as np

from pyversity.datatypes import DiversificationResult, Metric, Strategy
from pyversity.utils import normalize_rows, prepare_inputs, vector_similarity


def _sample_batch(scores: np.ndarray, size: int, temperature: float, rng: np.random.Generator) -> np.ndarray:
    """Draw an ordered softmax sample without replacement using Gumbel top-k."""
    if temperature == 0:
        if size == 1:
            return np.array([np.argmax(scores)])
        return np.argsort(-scores, kind="stable")[:size]

    noise = rng.gumbel(size=scores.size)
    # Rescale both terms to keep finite keys even at extreme temperatures.
    scale = max(1.0, temperature)
    keys = scores.astype(np.float64) / scale + (temperature / scale) * noise
    cutoff = np.partition(keys, -size)[-size]
    top = np.flatnonzero(keys >= cutoff)
    # Noise also breaks ties when the perturbation is below floating-point precision.
    return top[np.lexsort((-noise[top], -keys[top]))[:size]]


def _update_max_similarity(features: np.ndarray, batch: np.ndarray, maximum: np.ndarray, metric: Metric) -> None:
    """Update the MMR penalty using only items added in the last round."""
    if batch.size == 1:
        np.maximum(maximum, vector_similarity(features, features[batch[0]], metric), out=maximum)
        return
    # Bound temporary storage even when the last batch contains most of the pool.
    for start in range(0, batch.size, 64):
        similarity = features[batch[start : start + 64]] @ features.T
        np.maximum(maximum, similarity.max(axis=0), out=maximum)
    if metric == Metric.COSINE:
        np.minimum(maximum, 1.0, out=maximum)


def smmr(
    embeddings: np.ndarray,
    scores: np.ndarray,
    k: int,
    diversity: float = 0.5,
    *,
    temperature: float = 0.001,
    scale_factor: float = 4.0,
    seed: int | None = None,
    metric: Metric = Metric.COSINE,
    normalize: bool = True,
) -> DiversificationResult:
    """
    Sampled Maximal Marginal Relevance (SMMR) selection.

    Start with the most relevant item. Each subsequent batch samples from a
    softmax over MMR scores computed against all previously selected batches.
    Members of the same batch share that context.

    :param embeddings: Candidate embeddings of shape (n_items, n_features).
    :param scores: Candidate relevance scores, in the same units as temperature.
    :param k: Number of items to select.
    :param diversity: MMR diversity weight in [0, 1], equal to 1 - lambda in the paper.
    :param temperature: Non-negative sampling temperature. Zero selects greedily within each batch.
    :param scale_factor: Growth factor for the total selection size after each round.
        A factor of 1 adds one item per round.
    :param seed: Optional random seed for reproducible sampling.
    :param metric: Similarity metric, using the same non-negative similarities as MMR.
    :param normalize: Normalize embeddings for cosine similarity.
    :return: Selected indices in draw order and their MMR scores at the start of their batch.
    :raises ValueError: If diversity, temperature, scale_factor or the input shapes are invalid.
    """
    if not 0 <= diversity <= 1:
        raise ValueError("diversity must be in [0, 1]")
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and >= 0")
    if not np.isfinite(scale_factor) or scale_factor < 1:
        raise ValueError("scale_factor must be finite and >= 1")
    features, relevance, top_k, empty = prepare_inputs(embeddings, scores, k)
    indices = np.empty(top_k, dtype=np.int32)
    gains = np.empty(top_k, dtype=np.float32)
    result = DiversificationResult(
        indices,
        gains,
        Strategy.SMMR,
        diversity,
        {
            "temperature": temperature,
            "scale_factor": scale_factor,
            "seed": seed,
            "metric": metric,
            "normalize": normalize,
        },
    )
    if empty:
        return result

    if metric == Metric.COSINE and normalize:
        features = normalize_rows(features)
    rng = np.random.default_rng(seed)
    weighted_relevance = (1.0 - diversity) * relevance
    indices[0] = np.argmax(relevance)
    gains[0] = weighted_relevance[indices[0]]
    available = np.ones(len(relevance), dtype=bool)
    maximum = np.zeros(len(relevance), dtype=np.float32)
    batch = indices[:1]
    count = 1
    while count < top_k:
        available[batch] = False
        remaining = np.flatnonzero(available)
        _update_max_similarity(features, batch, maximum, metric)
        mmr_scores = weighted_relevance[remaining] - diversity * maximum[remaining]
        size = max(1, int(min(top_k - count, count * (scale_factor - 1))))
        draws = _sample_batch(mmr_scores, size, temperature, rng)
        batch = remaining[draws]
        indices[count : count + size] = batch
        gains[count : count + size] = mmr_scores[draws]
        count += size
    return result
