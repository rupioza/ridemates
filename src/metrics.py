"""Ranking metrics for RideMates.

NDCG@k uses binary relevance (He et al. 2017 evaluation protocol). Ties are
broken deterministically by
candidate order via stable sort.
"""
import numpy as np


def dcg_at_k(relevance, k):
    """DCG of an already-ranked binary relevance list."""
    rel = np.asarray(relevance, dtype=float)[:k]
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2))  # (<=k,)
    return float((rel * discounts).sum())


def ndcg_at_k(labels, scores, k):
    """Binary-relevance NDCG@k for one query; NaN when the pool has no positive."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    ideal = np.sort(labels)[::-1]
    idcg = dcg_at_k(ideal, k)
    if idcg == 0.0:
        return float("nan")
    return dcg_at_k(labels[order], k) / idcg


def precision_at_k(labels, scores, k):
    """P@k = positives in the top-k / k (pools smaller than k are penalized)."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")[:k]
    return float(labels[order].sum() / k)


def roc_auc(labels, scores):
    """Rank-based AUC (Mann–Whitney) with average ranks for tied scores."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=float)
    sorted_scores = scores[order]
    i = 0
    rank_start = 1
    while i < sorted_scores.size:  # assign average rank to each tie group
        j = i
        while j + 1 < sorted_scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (rank_start + rank_start + (j - i)) / 2.0
        rank_start += j - i + 1
        i = j + 1
    pos_rank_sum = ranks[labels].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
