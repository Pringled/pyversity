import numpy as np
import pytest

from pyversity import Metric, Strategy, diversify, mmr, smmr


@pytest.mark.parametrize("metric,normalize", [(Metric.COSINE, True), (Metric.COSINE, False), (Metric.DOT, False)])
def test_greedy_limit(metric: Metric, normalize: bool) -> None:
    """Single-item rounds at zero temperature recover Pyversity MMR, including ties."""
    features = np.array([[0, 0], [1, 0], [2, 0], [-1, 0], [0, 2]])
    scores = np.array([0.3, 0.9, 0.9, 0.4, 0.3])
    for diversity in (0.0, 0.6, 1.0):
        baseline = mmr(features, scores, 10, diversity, metric=metric, normalize=normalize)
        actual = smmr(
            features, scores, 10, diversity, metric=metric, normalize=normalize, temperature=0, scale_factor=1
        )
        np.testing.assert_array_equal(actual.indices, baseline.indices)
        np.testing.assert_allclose(actual.selection_scores, baseline.selection_scores)


def test_batch_scores() -> None:
    """An entire round is scored against the previous selection, including older batches."""
    # With growth factor 3, the selection grows from 1 to 3, then to 5.
    features = np.array([[1, 0], [0, 1], [0, 1], [1, 0], [-1, 0]])
    scores = np.array([1.0, 0.9, 0.8, 0.7, 0.1])
    result = smmr(features, scores, 5, diversity=0.5, temperature=0, scale_factor=3)
    np.testing.assert_array_equal(result.indices, [0, 1, 2, 4, 3])
    np.testing.assert_allclose(result.selection_scores, [0.5, 0.45, 0.4, 0.05, -0.15], atol=1e-7)


def test_sampling() -> None:
    """Sampling is reproducible with a seed and records unperturbed selection scores."""
    features = np.eye(12)
    scores = np.ones(12)
    result = diversify(features, scores, k=20, strategy="smmr", seed=7)
    assert result.strategy is Strategy.SMMR
    assert result.parameters is not None and result.parameters["seed"] == 7
    np.testing.assert_array_equal(result.indices, smmr(features, scores, 20, seed=7).indices)
    assert not np.array_equal(result.indices, smmr(features, scores, 20, seed=8).indices)
    assert result.indices[0] == 0
    np.testing.assert_array_equal(np.sort(result.indices), np.arange(12))
    np.testing.assert_allclose(result.selection_scores, 0.5)
    assert result.indices.dtype == np.int32 and result.selection_scores.dtype == np.float32


def test_sampling_weights() -> None:
    """Check the ordered softmax draw law for the first two items of a batch."""
    # After the fixed first pick, the remaining softmax weights are 6, 3 and 1.
    features = np.eye(4)
    scores = np.log([10, 6, 3, 1])
    pairs = np.zeros((3, 3))
    for seed in range(1500):
        result = smmr(features, scores, 3, diversity=0, temperature=1, scale_factor=3, seed=seed)
        first, second = result.indices[1:] - 1
        pairs[first, second] += 1
    weights = np.array([0.6, 0.3, 0.1])
    expected = weights[:, None] * weights[None, :] / (1 - weights[:, None])
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(pairs / pairs.sum(), expected, atol=0.04)


def test_large_batch_scores() -> None:
    """Compare the incremental penalty to a dense oracle across a block boundary."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(180, 8)).astype(np.float32)
    relevance = rng.random(180).astype(np.float32)
    result = smmr(features, relevance, 150, metric=Metric.DOT, scale_factor=80, seed=3)
    previous = result.indices[:80]
    last = result.indices[80:]
    similarities = features[last] @ features[previous].T
    expected = 0.5 * (relevance[last] - np.maximum(0, similarities.max(axis=1)))
    np.testing.assert_allclose(result.selection_scores[80:], expected, atol=2e-6)


@pytest.mark.parametrize("n,k", [(0, 4), (3, 0), (3, -1), (3, 1)])
def test_short_selection(n: int, k: int) -> None:
    """Keep the shared top-k and empty-result conventions."""
    result = smmr(np.eye(n), np.arange(n), k)
    expected = [n - 1] if k == 1 else []
    np.testing.assert_array_equal(result.indices, expected)
    assert len(result.selection_scores) == len(expected)


@pytest.mark.parametrize(
    "name,value",
    [("temperature", -0.1), ("temperature", np.nan), ("scale_factor", 0.5), ("scale_factor", np.inf), ("diversity", 2)],
)
def test_invalid_parameters(name: str, value: float) -> None:
    """Reject invalid SMMR parameters even for an empty selection."""
    with pytest.raises(ValueError, match=name):
        smmr(np.eye(3), np.ones(3), 0, **{name: value})  # type: ignore[arg-type]
