import numpy as np
import pandas as pd
import pytest

from llmrank.baselines.knn import knn_scores
from llmrank.baselines.response_match import neighbor_scores
from llmrank.baselines.simple import answer_rate, avg_rank, avg_relevance, random_scores
from llmrank.evaluate import method_metrics
from llmrank.metrics import bootstrap, bootstrap_indices, ndcg, paired_comparison
from llmrank.run import select_parameter


def labels(values, models=("a", "b", "c")):
    return pd.DataFrame([(f"q{i}", model, value, i % 5)
                        for i, row in enumerate(values) for model, value in zip(models, row)],
                        columns=["query_id", "model", "label", "fold"])


def test_linear_ndcg_ties_and_full_pool_ideal():
    y = np.array([0, 2, 1])
    assert ndcg(y, [0, 0, 0], [2, 0, 1], 2) == 1.0
    expected = (1 + 2 / np.log2(3)) / (2 + 1 / np.log2(3))
    assert ndcg(y, [0, 1, 2], [0, 1, 2], 2) == pytest.approx(expected)
    assert ndcg([0, 0], [1, 2], [0, 1], exclude_zero=True) is None
    assert ndcg([0, 0], [1, 2], [0, 1]) == 0
    assert ndcg([2, 0, 1], [0, 2, 1], [0, 1, 2], k=1) == 0


@pytest.mark.parametrize("scores,ties", [([float("nan"), 0], [0, 1]), ([0, 0], [1, 1])])
def test_invalid_ndcg(scores, ties):
    with pytest.raises(ValueError):
        ndcg([1, 0], scores, ties)


def test_bootstrap_seed_shape_and_percentiles():
    query_ids = ["a", "b", "c"]
    draws = bootstrap_indices(query_ids)
    np.testing.assert_array_equal(draws, np.random.default_rng(42).integers(0, 3, (10000, 3)))
    assert draws.shape == (10000, 3)
    interval = bootstrap([0, 0.5, 1], draws)
    expected = np.quantile(np.array([0, 0.5, 1])[draws].mean(axis=1), [0.025, 0.975])
    np.testing.assert_allclose([interval["lower"], interval["upper"]], expected)
    result = paired_comparison([1, 0.5, 0], [0, 0.5, 1], draws)
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
    assert result["p_value"] == 1 and result["marker"] == "○"
    assert paired_comparison([1, 1, 1], [0, 0, 0], draws)["marker"] == "▲"
    assert paired_comparison([0, 0, 0], [1, 1, 1], draws)["marker"] == "▼"
    with pytest.raises(ValueError):
        bootstrap_indices(["b", "a"])


def test_simple_baselines_use_raw_labels_and_average_rank():
    data = labels([[2, 1, 0], [0, 1, 1]])
    np.testing.assert_array_equal(avg_relevance(data, ["a", "b", "c"]), [1, 1, 0.5])
    np.testing.assert_array_equal(avg_rank(data, ["a", "b", "c"]), [-2, -1.75, -2.25])
    models = ["c", "a", "b"]
    score = random_scores(models, 3)
    assert [models[i] for i in np.argsort(-score)] == np.random.default_rng(3).permutation(sorted(models)).tolist()
    stats = pd.DataFrame({"model": ["b", "a"], "answer_rate": [0.4, 0.8]})
    np.testing.assert_array_equal(answer_rate(stats, ["a", "b"]), [0.8, 0.4])


def test_knn_training_only_and_query_id_ties():
    training = labels([[2, 0, 1], [0, 2, 1]])
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    values = knn_scores(["q0", "q1", "test"], vectors, training, ["a", "b", "c"], [1, 2, 40])
    np.testing.assert_array_equal(values[1], [[2, 0, 1]] * 3)
    np.testing.assert_array_equal(values[2], [[1, 1, 1]] * 3)
    assert set(values) == {1, 2}


def test_knn_chooses_best_validation_count():
    training = labels([[2, 0], [0, 2]], models=["a", "b"])
    query_ids = ["q0", "q1", "validation"]
    vectors = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    candidates = knn_scores(query_ids, vectors, training, ["a", "b"], [1, 2])
    validation = pd.DataFrame({"query_id": ["validation", "validation"],
                               "model": ["a", "b"], "label": [0, 2]})
    chosen, values = select_parameter({k: scores[2:] for k, scores in candidates.items()},
                                      validation, ["a", "b"], {"a": 1, "b": 0})
    assert chosen == 2 and values[2] > values[1]


@pytest.mark.parametrize("parameters", [[0.0, 0.1, 1.0], [5, 10, 40]])
def test_validation_smallest_parameter_ties(parameters):
    truth = labels([[2, 1, 0], [1, 0, 2]])
    tied = np.zeros((2, 3))
    chosen, values = select_parameter({p: tied for p in reversed(parameters)}, truth,
                                      ["a", "b", "c"], {"a": 2, "b": 1, "c": 0})
    assert chosen == min(parameters) and len(set(values.values())) == 1


def test_validation_selects_best_and_excludes_zero():
    truth = labels([[0, 0, 0], [2, 1, 0]])
    candidates = {0.0: np.array([[9, 0, 0], [0, 1, 2]]),
                  0.5: np.array([[0, 0, 0], [2, 1, 0]]),
                  1.0: np.array([[1, 2, 3], [1, 0, 0]])}
    chosen, values = select_parameter(candidates, truth, ["a", "b", "c"],
                                      {"a": 0, "b": 1, "c": 2}, exclude_zero=True)
    assert chosen == 0.5 and values[0.5] == 1
    assert values[0.0] < values[0.5]


@pytest.mark.parametrize("seed", [0, 13, 42])
@pytest.mark.parametrize("all_unanswered", [False, True])
def test_response_neighbors_match_brute_force(seed, all_unanswered):
    rng = np.random.default_rng(seed)

    def unit_vectors(count):
        values = rng.normal(size=(count, 8)).astype(np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    answers, queries, discovery = unit_vectors(11), unit_vectors(5), unit_vectors(7)
    ids = rng.integers(0, len(answers), size=(3, len(discovery)))
    informative = rng.random(ids.shape) > 0.3
    informative[0] = False
    if all_unanswered:
        informative[:] = False
    j_values = [1, 3, 10]
    actual = neighbor_scores(answers, ids, queries, discovery, informative, j_values)
    assert list(actual) == j_values
    for j in j_values:
        count = min(j, len(discovery))
        expected = np.zeros((len(queries), len(ids)))
        for row, query in enumerate(queries):
            nearest = sorted(range(len(discovery)),
                             key=lambda i: (-float(query @ discovery[i]), i))[:count]
            for model in range(len(ids)):
                expected[row, model] = sum(float(query @ answers[ids[model, i]])
                    if informative[model, i] else 0 for i in nearest) / count
        np.testing.assert_allclose(actual[j], expected, atol=1e-7)


def test_response_neighbors_ties_zero_contributions_and_capped_j():
    answers = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    queries = np.array([[1, 0]], dtype=np.float32)
    discovery = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    ids = np.array([[2, 0, 0, 1], [0, 0, 0, 0]])
    informative = np.array([[True] * 4, [False, True, False, False]])
    actual = neighbor_scores(answers, ids, queries, discovery, informative, [1, 2, 10])
    # Index 0 wins the tied query similarity, even with a worse response score.
    np.testing.assert_array_equal(actual[1], [[-1, 0]])
    np.testing.assert_array_equal(actual[2], [[0, 0.5]])
    np.testing.assert_array_equal(actual[10], [[0.25, 0.25]])


@pytest.mark.parametrize("j_values", [[], [0], [-1], [1.5], [True], [1, 1]])
def test_response_neighbors_reject_invalid_j(j_values):
    vectors = np.array([[1, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match="J values"):
        neighbor_scores(vectors, np.array([[0]]), vectors, vectors, [[True]], j_values)


def test_random_averages_metrics_per_seed_and_zero_pool():
    truth = labels([[2, 0, 0], [0, 0, 0]])
    predictions = pd.DataFrame([(q, m, score, seed, int(q[-1]))
        for seed, row in enumerate(([2, 1, 0], [0, 1, 2]))
        for q in ("q0", "q1") for m, score in zip(["a", "b", "c"], row)],
        columns=["query_id", "model", "score", "seed", "fold"])
    result, excluded = method_metrics(predictions, truth, ["q0", "q1"], ["a", "b", "c"],
                                      {"a": 0, "b": 1, "c": 2}, [0, 1], exclude_zero=True)
    assert result["ndcg@10"].iloc[0] == 0.75
    assert result.n_seeds.tolist() == [2] and excluded == ["q1"]
    with pytest.raises(ValueError):
        method_metrics(predictions.iloc[1:], truth, ["q0", "q1"], ["a", "b", "c"],
                       {"a": 0, "b": 1, "c": 2}, [0, 1])
