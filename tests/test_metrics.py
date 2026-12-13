import numpy as np
from sklearn.metrics import roc_auc_score

from lumen.metrics import impression_scores


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(50):
        labels = rng.integers(0, 2, 20)
        if labels.min() == labels.max():
            continue
        scores = rng.normal(size=20).round(1)  # rounded, so there are ties
        assert abs(impression_scores(labels, scores)["auc"] - roc_auc_score(labels, scores)) < 1e-9


def test_perfect_ranking():
    s = impression_scores(np.array([1, 0, 0, 0]), np.array([4.0, 3, 2, 1]))
    assert s["auc"] == 1 and s["mrr"] == 1 and s["ndcg@5"] == 1
