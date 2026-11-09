"""Baselines: random floor, cosine, logistic regression on |a-b| pair
features, and the noisy-oracle reference lines.

Logistic regression: BCE loss, full-batch gradient descent, deterministic
zero init.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))  # overflow-safe


def pair_abs_diff(encoded, query_idx, cand_idx):
    """|a-b| pair representation (m, 14) — mirrors the oracle's agreement form."""
    return np.abs(encoded[query_idx] - encoded[cand_idx])


def train_logreg(X, y, lr=0.5, iters=3000, l2=1e-4):
    """Full-batch BCE gradient descent. Returns weights, bias, final loss."""
    m, d = X.shape
    w = np.zeros(d)
    b = 0.0
    y = np.asarray(y, dtype=float)
    eps = 1e-12
    loss = float("nan")
    for _ in range(iters):
        p = sigmoid(X @ w + b)                      # (m,)
        grad = p - y                                # (m,)
        w -= lr * (X.T @ grad / m + l2 * w)         # (d,)
        b -= lr * float(grad.mean())
        loss = float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()
                     + 0.5 * l2 * float(w @ w))
    return w, b, loss


def logreg_scores(encoded, query_idx, cand_idx, w, b):
    return sigmoid(pair_abs_diff(encoded, query_idx, cand_idx) @ w + b)  # (m,)


def cosine_scores(encoded_std, query_idx, cand_idx):
    """Cosine similarity of train-standardized rider vectors."""
    a = encoded_std[query_idx]                      # (m, 14)
    b = encoded_std[cand_idx]                       # (m, 14)
    norms = (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))  # (m,)
    return (a * b).sum(axis=1) / np.maximum(norms, 1e-12)


def random_scores(m, rng):
    """Random-ranking floor."""
    return rng.random(m)


def oracle_noisy_scores(true_scores, sigma, rng):
    """Label-noise reference: oracle score re-ranked with a fresh noise draw.

    NOT the ceiling — labels use an independent draw, so this ranks BELOW the
    noiseless score. The true ceiling is ranking by the noiseless oracle score
    (Bayes-optimal: P(label=1 | score) is increasing in score).
    """
    return true_scores + rng.normal(0.0, sigma, true_scores.shape)
