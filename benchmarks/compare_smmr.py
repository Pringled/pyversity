"""
Compare five refreshes from a fixed candidate pool on a single Last.fm split.

Run from the Pyversity checkout after installing its benchmark extras.
python -m benchmarks.compare_smmr /path/to/lastfm
The data directory must contain the original HetRec 2011 user_artists.dat.
"""

import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from benchmarks.core.data import DatasetInfo, DatasetType, load_dataset
from benchmarks.core.embeddings import compute_similarity_matrix, generate_embeddings, get_candidates
from benchmarks.core.metrics import ilad, ndcg
from benchmarks.core.runner import _create_training_data
from pyversity import mmr, smmr


def compare(data_dir: Path) -> dict:
    """Compare mean relevance, within-list diversity and distinct artists across refreshes."""
    source = data_dir / "user_artists.dat"
    info = DatasetInfo("lastfm", str(data_dir), DatasetType.LASTFM, 1)
    data = load_dataset(info)
    rng = np.random.default_rng(42)
    users = rng.choice(data.n_users, 1000, replace=False)
    holdout = {u: rng.choice(data.item_ids[data.user_ids == u]) for u in users}
    train = _create_training_data(data, holdout)
    vectors = generate_embeddings(train, dim=64, seed=42)
    neighbors = compute_similarity_matrix(vectors, top_k=100)
    temperatures = {"MMR": None, "SMMR (T=0.001)": 0.001, "SMMR (T=0.1)": 0.1}
    rows: dict[str, list[list[float]]] = {name: [] for name in temperatures}
    sizes = []
    for user in users:
        history = train.item_ids[train.user_ids == user]
        items, scores = get_candidates(history, neighbors, topk_per_item=50, max_candidates=1000)
        if len(items) < 10:
            continue
        sizes.append(len(items))
        target = np.array([holdout[user]])
        features = vectors[items]
        base = mmr(features, scores, k=10, diversity=0.5)
        for label, temperature in temperatures.items():
            draws = []
            for refresh in range(5):
                result = (
                    base
                    if temperature is None
                    else smmr(
                        features,
                        scores,
                        k=10,
                        diversity=0.5,
                        temperature=temperature,
                        seed=5 * int(user) + refresh,
                    )
                )
                draws.append(items[result.indices])
            rows[label].append(
                [
                    float(np.mean([ndcg(draw, target, k=10) for draw in draws])),
                    float(np.mean([ilad(draw, vectors) for draw in draws])),
                    len(np.unique(draws)),
                ]
            )
    baseline = np.array(rows["MMR"])
    metrics = {}
    bootstrap = rng.integers(len(baseline), size=(2000, len(baseline)))
    for label, values in rows.items():
        array = np.array(values)
        delta = array[:, 0] - baseline[:, 0]
        metrics[label] = {
            "ndcg_at_10": float(array[:, 0].mean()),
            "intra_list_average_distance": float(array[:, 1].mean()),
            "unique_per_user_across_five_top_10s": float(array[:, 2].mean()),
            "ndcg_delta_vs_mmr_user_bootstrap_95pct": np.quantile(
                delta[bootstrap].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
    return {
        "data": "HetRec 2011 Last.fm, 5-core",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "evaluated_users": len(sizes),
        "median_candidate_count": float(np.median(sizes)),
        "split_seed": 42,
        "refreshes": 5,
        "metrics": metrics,
    }


def latency() -> dict:
    """Measure median reranking latency on the same synthetic inputs for both methods."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(1000, 64)).astype(np.float32)
    scores = rng.random(1000).astype(np.float32)
    results = {}
    for k in (10, 100):
        samples: dict[str, list[float]] = {"MMR": [], "SMMR": []}
        methods = [("MMR", lambda: mmr(features, scores, k)), ("SMMR", lambda: smmr(features, scores, k, seed=42))]
        for i in range(55):
            for name, run in methods if i % 2 == 0 else methods[::-1]:
                t = perf_counter_ns()
                run()
                ms = (perf_counter_ns() - t) / 1e6
                if i >= 5:
                    samples[name].append(ms)
        results[k] = {method: float(np.median(times)) for method, times in samples.items()}
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        results = compare(Path(sys.argv[1]))
        results["synthetic_latency_median_ms"] = latency()
        backends = [
            {key: pool[key] for key in ("internal_api", "version", "num_threads")}
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        ]
    results["environment"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "scikit-learn": version("scikit-learn"),
        "threadpoolctl": version("threadpoolctl"),
        "requested_thread_limit": 1,
        "reported_blas_backends": backends,
    }
    print(json.dumps(results, indent=2))  # noqa: T201
