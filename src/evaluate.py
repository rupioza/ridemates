"""Evaluate baselines on fixed evaluation pools.

Usage: python evaluate.py --scale debug|full [--split dev|test] [--config path]

Reports per-query mean NDCG@10 and P@10 plus global AUC for: random floor,
cosine similarity, logistic regression (|a-b|), and the noisy-oracle ceiling.
Writes results/<scale>_<split>_baselines.{json,md}.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines import (cosine_scores, logreg_scores, oracle_noisy_scores,
                       pair_abs_diff, random_scores, train_logreg)
from features import encode_riders, standardize
from generate import PROJECT_DIR, data_dir, load_config
from metrics import ndcg_at_k, precision_at_k, roc_auc

RIDER_KEYS = ("xy", "region", "days", "trip", "max_km", "bike", "style",
              "pace", "miles", "stops", "weather", "age", "experience", "sex")


def load_dataset(scale, cfg):
    path = data_dir(scale, cfg) / "dataset.npz"
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    riders = {key: arrays[f"rider_{key}"] for key in RIDER_KEYS}
    return arrays, riders


def per_query_metrics(labels, scores, offsets, k_ndcg, k_prec):
    """Mean NDCG@k and P@k across queries (flat arrays segmented by offsets)."""
    ndcgs, precs = [], []
    for q in range(offsets.size - 1):
        seg = slice(offsets[q], offsets[q + 1])
        ndcgs.append(ndcg_at_k(labels[seg], scores[seg], k_ndcg))
        precs.append(precision_at_k(labels[seg], scores[seg], k_prec))
    return float(np.nanmean(ndcgs)), float(np.mean(precs))


def evaluate(scale, split, cfg):
    arrays, riders = load_dataset(scale, cfg)
    encoded = encode_riders(riders, cfg)                       # (n, 14)
    encoded_std = standardize(encoded, arrays["train_idx"])    # (n, 14)

    query = arrays[f"{split}_query"]      # (p,) global rider ids
    cand = arrays[f"{split}_cand"]        # (p,)
    labels = arrays[f"{split}_label"]     # (p,) {0,1}
    true_scores = arrays[f"{split}_score"]  # (p,) oracle soft scores
    offsets = arrays[f"{split}_offsets"]  # (q+1,)

    # Logistic regression trained on the sampled train pairs only
    X_train = pair_abs_diff(encoded, arrays["train_query"], arrays["train_cand"])
    w, b, train_loss = train_logreg(X_train, arrays["train_label"])

    sigma = cfg["oracle"]["noise_sigma"]
    seed = cfg["seed"]
    scorers = {
        "random_floor": random_scores(labels.size, np.random.default_rng(seed + 1)),
        "cosine": cosine_scores(encoded_std, query, cand),
        "logreg_absdiff": logreg_scores(encoded, query, cand, w, b),
        "oracle_noisy_ref": oracle_noisy_scores(
            true_scores, sigma, np.random.default_rng(seed + 2)),
        "oracle_score_ceiling": true_scores,  # noiseless oracle = Bayes ranker
    }

    k_ndcg, k_prec = cfg["eval"]["ndcg_k"], cfg["eval"]["precision_k"]
    results = {"scale": scale, "split": split, "seed": seed,
               "oracle_version": cfg["oracle"].get("version", 1),
               "n_queries": int(offsets.size - 1),
               "n_pool_items": int(labels.size),
               "pool_positive_rate": float(labels.mean()),
               "logreg_final_train_loss": train_loss,
               "logreg_weights": w.tolist(), "logreg_bias": b,
               "baselines": {}}
    for name, scores in scorers.items():
        ndcg, prec = per_query_metrics(labels, scores, offsets, k_ndcg, k_prec)
        results["baselines"][name] = {
            f"ndcg@{k_ndcg}": round(ndcg, 4),
            f"p@{k_prec}": round(prec, 4),
            "auc": round(roc_auc(labels, scores), 4),
        }
    return results


def to_markdown(results):
    k_cols = list(next(iter(results["baselines"].values())).keys())
    lines = [f"### Baselines — scale={results['scale']}, split={results['split']}, "
             f"oracle v{results['oracle_version']}, seed={results['seed']}",
             f"Queries: {results['n_queries']}, pool items: {results['n_pool_items']}, "
             f"pool positive rate: {results['pool_positive_rate']:.3f}",
             "", "| baseline | " + " | ".join(k_cols) + " |",
             "|---|" + "---|" * len(k_cols)]
    for name, vals in results["baselines"].items():
        lines.append("| " + name + " | "
                     + " | ".join(f"{vals[c]:.4f}" for c in k_cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["debug", "full"], default="debug")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--config", default=None)
    parser.add_argument("--oracle-version", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.oracle_version is not None:
        cfg["oracle"]["version"] = args.oracle_version
    results = evaluate(args.scale, args.split, cfg)
    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    stem = (f"{args.scale}_v{cfg['oracle'].get('version', 1)}_"
            f"{args.split}_baselines")
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    markdown = to_markdown(results)
    (out_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved to {out_dir / stem}.json/.md")


if __name__ == "__main__":
    main()
