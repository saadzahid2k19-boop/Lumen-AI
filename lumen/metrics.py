"""The four scores MIND's public competition used, averaged over impressions (one impression = one list a user saw).

AUC      chance a clicked article is ranked above a skipped one (0.5 = random, 1.0 = perfect)
MRR      1 / position of the clicked article, averaged (rewards putting clicks near the top)
nDCG@5   how good the top 5 are, compared with the best possible order
nDCG@10  the same for the top 10
"""
import numpy as np
from scipy.stats import rankdata


def impression_scores(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = labels.sum(), len(labels) - labels.sum()
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata(scores)  # 1 = lowest score; ties get the average rank
    auc = (ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    mrr = float((ranked / np.arange(1, len(ranked) + 1)).sum() / pos)

    def ndcg(k):
        gains = ranked[:k] / np.log2(np.arange(2, min(k, len(ranked)) + 2))
        ideal = np.sort(labels)[::-1][:k] / np.log2(np.arange(2, min(k, len(labels)) + 2))
        return float(gains.sum() / ideal.sum())
    return {"auc": float(auc), "mrr": mrr, "ndcg@5": ndcg(5), "ndcg@10": ndcg(10)}


def average(all_labels, all_scores):
    rows = [impression_scores(l, s) for l, s in zip(all_labels, all_scores)]
    rows = [r for r in rows if r]
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]} | {"impressions": len(rows)}
