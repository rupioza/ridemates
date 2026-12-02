"""Paired bootstrap over test queries: two-tower champion vs logreg NDCG@10.

Usage: python bootstrap.py [--resamples 10000]
"""
import argparse

import numpy as np

from analyze import load_champion, pool_scores
from baselines import logreg_scores, pair_abs_diff, train_logreg
from evaluate import load_dataset
from features import encode_riders, standardize
from generate import load_config
from metrics import ndcg_at_k


def per_query_ndcg(labels, scores, offsets, k):
    vals = []
    for q in range(offsets.size - 1):
        seg = slice(offsets[q], offsets[q + 1])
        vals.append(ndcg_at_k(labels[seg], scores[seg], k))
    return np.array(vals)  # (q,)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()
    cfg = load_config(None)
    arrays, riders = load_dataset("full", cfg)
    encoded = encode_riders(riders, cfg)
    encoded_std = standardize(encoded, arrays["train_idx"])

    w, b, _ = train_logreg(pair_abs_diff(encoded, arrays["train_query"],
                                         arrays["train_cand"]),
                           arrays["train_label"])
    lr_scores = logreg_scores(encoded, arrays["test_query"],
                              arrays["test_cand"], w, b)
    model = load_champion(cfg, encoded_std.shape[1])
    tt_scores = pool_scores(model, encoded_std, arrays, "test")

    k = cfg["eval"]["ndcg_k"]
    labels, offsets = arrays["test_label"], arrays["test_offsets"]
    ndcg_tt = per_query_ndcg(labels, tt_scores, offsets, k)   # (q,)
    ndcg_lr = per_query_ndcg(labels, lr_scores, offsets, k)   # (q,)
    diff = ndcg_tt - ndcg_lr

    rng = np.random.default_rng(cfg["seed"])
    n = diff.size
    boot = rng.choice(diff, size=(args.resamples, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"queries={n}  mean diff (tt - logreg) NDCG@10 = {diff.mean():+.4f}")
    print(f"95% bootstrap CI: [{lo:+.4f}, {hi:+.4f}]  "
          f"P(diff>0) = {(boot > 0).mean():.3f}")


if __name__ == "__main__":
    main()
