"""Error analysis and fairness check for the champion two-tower model.

Usage:
  python analyze.py                 # dev-pool error analysis + fairness check
  python analyze.py --frozen-test   # ONE-TIME champion metrics on the test split

Writes results/error_analysis_dev.{json,md} and results/fairness_check_dev.md.
"""
import argparse
import json

import numpy as np

from evaluate import load_dataset, per_query_metrics
from features import encode_riders, standardize
from generate import PROJECT_DIR, load_config
from matcher import CHAMPION_HYPERPARAMS, CHAMPION_WEIGHTS, query_gate
from metrics import roc_auc
from model import build_two_tower


def load_champion(cfg, input_dim):
    model = build_two_tower(input_dim, CHAMPION_HYPERPARAMS["tower"],
                            CHAMPION_HYPERPARAMS["head"],
                            CHAMPION_HYPERPARAMS["dropout"],
                            CHAMPION_HYPERPARAMS["l2"], cfg["seed"])
    for name in CHAMPION_WEIGHTS:
        path = PROJECT_DIR / "models" / name
        if path.exists():
            model.load_weights(path)
            return model
    raise FileNotFoundError(
        "No champion weights in models/. Train one first: python src/train.py "
        "--scale full --lr 1e-3 --dropout 0.1 --tower 64,32,16 --head 32,16 "
        "--tag champion")


def pool_scores(model, encoded_std, arrays, split):
    inputs = [encoded_std[arrays[f"{split}_query"]],
              encoded_std[arrays[f"{split}_cand"]]]          # 2 x (p, 14)
    return model.predict(inputs, verbose=0).ravel()          # (p,)


def pair_flags(riders, q, c, cfg):
    """v2-interaction flags for one (query, cand) global-index pair."""
    mods = cfg["oracle"]["v2_modifiers"]
    styles = cfg["features"]["riding_style"]["categories"]
    spirited = styles.index("spirited")
    relaxed = styles.index("relaxed")
    exp_gap = abs(float(riders["experience"][q]) - float(riders["experience"][c]))
    pace_max = max(int(riders["pace"][q]), int(riders["pace"][c]))
    return {
        "safety_triggered": bool(exp_gap > mods["safety_experience_gap_years"]
                                 and pace_max >= mods["safety_pace_min"]),
        "synergy": bool(riders["bike"][q] == riders["bike"][c]
                        and riders["style"][q] == riders["style"][c]),
        "both_spirited": bool(riders["style"][q] == spirited
                              and riders["style"][c] == spirited),
        "both_relaxed": bool(riders["style"][q] == relaxed
                             and riders["style"][c] == relaxed),
    }


def describe(riders, cfg, idx):
    feats = cfg["features"]
    return {"bike": feats["bike_type"]["categories"][int(riders["bike"][idx])],
            "style": feats["riding_style"]["categories"][int(riders["style"][idx])],
            "pace": int(riders["pace"][idx]),
            "miles": round(float(riders["miles"][idx])),
            "stops": int(riders["stops"][idx]),
            "exp_years": round(float(riders["experience"][idx]), 1),
            "weather": int(riders["weather"][idx])}


def error_analysis(cfg, arrays, riders, scores, split="dev", top_k=3,
                   miss_rank=10):
    labels = arrays[f"{split}_label"]
    oracle = arrays[f"{split}_score"]
    offsets = arrays[f"{split}_offsets"]
    queries = arrays[f"{split}_query"]
    cands = arrays[f"{split}_cand"]
    sigma = cfg["oracle"]["noise_sigma"]
    threshold = cfg["oracle"]["threshold"]
    borderline_band = 1.5 * sigma

    false_top, missed_pos = [], []
    for q in range(offsets.size - 1):
        seg = slice(offsets[q], offsets[q + 1])
        order = np.argsort(-scores[seg], kind="stable")
        seg_idx = np.arange(offsets[q], offsets[q + 1])[order]
        for rank, idx in enumerate(seg_idx[:top_k], start=1):
            if labels[idx] == 0:
                false_top.append((idx, rank))
        for rank, idx in enumerate(seg_idx, start=1):
            if labels[idx] == 1 and rank > miss_rank:
                missed_pos.append((idx, rank))

    def classify(records):
        out = {"n": len(records), "noise_borderline": 0, "safety_triggered": 0,
               "synergy": 0, "both_spirited": 0, "both_relaxed": 0,
               "clear_model_error": 0}
        examples = []
        for idx, rank in records:
            flags = pair_flags(riders, queries[idx], cands[idx], cfg)
            borderline = abs(float(oracle[idx]) - threshold) <= borderline_band
            out["noise_borderline"] += borderline
            for key, val in flags.items():
                out[key] += val
            if not borderline and not any(flags.values()):
                out["clear_model_error"] += 1
            if len(examples) < 3:
                examples.append({
                    "rank": rank, "label": int(labels[idx]),
                    "oracle_score": round(float(oracle[idx]), 3),
                    "model_score": round(float(scores[idx]), 3),
                    "borderline": bool(borderline), **flags,
                    "query": describe(riders, cfg, queries[idx]),
                    "candidate": describe(riders, cfg, cands[idx])})
        return out, examples

    ft_stats, ft_examples = classify(false_top)
    mp_stats, mp_examples = classify(missed_pos)
    return {"false_in_top3": ft_stats, "false_top_examples": ft_examples,
            "positives_below_rank10": mp_stats,
            "missed_positive_examples": mp_examples}


def fairness_check(arrays, riders, scores, split="dev"):
    """Score behavior across attributes EXCLUDED from the model input (D-010)."""
    queries = arrays[f"{split}_query"]
    cands = arrays[f"{split}_cand"]
    labels = arrays[f"{split}_label"]
    age_gap = np.abs(riders["age"][queries] - riders["age"][cands])  # (p,)
    sex_q, sex_c = riders["sex"][queries], riders["sex"][cands]

    def group_means(mask_name, mask):
        pos, neg = (labels == 1) & mask, (labels == 0) & mask
        return {"group": mask_name, "n": int(mask.sum()),
                "mean_score_pos": round(float(scores[pos].mean()), 4) if pos.any() else None,
                "mean_score_neg": round(float(scores[neg].mean()), 4) if neg.any() else None}

    rows = [group_means("age_gap<5", age_gap < 5),
            group_means("age_gap_5_15", (age_gap >= 5) & (age_gap <= 15)),
            group_means("age_gap>15", age_gap > 15),
            group_means("both_male", (sex_q == 0) & (sex_c == 0)),
            group_means("both_female", (sex_q == 1) & (sex_c == 1)),
            group_means("mixed_sex", sex_q != sex_c)]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="full")
    parser.add_argument("--frozen-test", action="store_true")
    parser.add_argument("--gate-off", action="store_true",
                        help="ablation: rank WITHOUT the hard filter and "
                             "measure constraint-violating picks in top-10")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    arrays, riders = load_dataset(args.scale, cfg)
    encoded_std = standardize(encode_riders(riders, cfg), arrays["train_idx"])
    model = load_champion(cfg, encoded_std.shape[1])
    out_dir = PROJECT_DIR / "results"

    if args.gate_off:
        rng = np.random.default_rng(cfg["seed"])
        dev_queries = np.unique(arrays["dev_query"])
        sample = rng.choice(dev_queries, size=min(100, dev_queries.size),
                            replace=False)
        pollution = []
        for q in sample:
            mask, _ = query_gate(riders, int(q))
            pool = np.setdiff1d(np.arange(riders["region"].shape[0]), [q])
            q_block = np.repeat(encoded_std[int(q)][np.newaxis, :],
                                pool.size, axis=0)
            scores = model.predict([q_block, encoded_std[pool]],
                                   verbose=0).ravel()
            top = pool[np.argsort(-scores, kind="stable")[:10]]
            pollution.append(float((~mask[top]).mean()))
        result = {"queries": int(sample.size),
                  "mean_pollution_at_10": round(float(np.mean(pollution)), 4),
                  "note": "fraction of top-10 picks violating hard "
                          "constraints when the gate stage is removed"}
        with open(out_dir / "gate_off_ablation.json", "w",
                  encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(json.dumps(result, indent=2))
        return

    if args.frozen_test:
        scores = pool_scores(model, encoded_std, arrays, "test")
        ndcg, prec = per_query_metrics(arrays["test_label"], scores,
                                       arrays["test_offsets"],
                                       cfg["eval"]["ndcg_k"],
                                       cfg["eval"]["precision_k"])
        auc = roc_auc(arrays["test_label"], scores)
        row = {"model": "two_tower_champion", "split": "test",
               "ndcg@10": round(ndcg, 4), "p@10": round(prec, 4),
               "auc": round(auc, 4)}
        with open(out_dir / "twotower_champion_test.json", "w",
                  encoding="utf-8") as fh:
            json.dump(row, fh, indent=2)
        print(json.dumps(row))
        return

    scores = pool_scores(model, encoded_std, arrays, "dev")
    errors = error_analysis(cfg, arrays, riders, scores)
    fairness = fairness_check(arrays, riders, scores)

    with open(out_dir / "error_analysis_dev.json", "w", encoding="utf-8") as fh:
        json.dump({"errors": errors, "fairness": fairness}, fh, indent=2)

    lines = ["### Champion error analysis (dev pools)", ""]
    for section in ("false_in_top3", "positives_below_rank10"):
        stats = errors[section]
        lines += [f"**{section}** (n={stats['n']}):",
                  "| noise-borderline | safety | synergy | both_spirited | "
                  "both_relaxed | clear model error |", "|---|---|---|---|---|---|",
                  f"| {stats['noise_borderline']} | {stats['safety_triggered']} "
                  f"| {stats['synergy']} | {stats['both_spirited']} "
                  f"| {stats['both_relaxed']} | {stats['clear_model_error']} |", ""]
    (out_dir / "error_analysis_dev.md").write_text("\n".join(lines),
                                                   encoding="utf-8")

    flines = ["### Fairness check — attributes excluded from inputs (dev)", "",
              "| group | n | mean score (pos) | mean score (neg) |", "|---|---|---|---|"]
    for row in fairness:
        flines.append(f"| {row['group']} | {row['n']} | {row['mean_score_pos']} "
                      f"| {row['mean_score_neg']} |")
    (out_dir / "fairness_check_dev.md").write_text("\n".join(flines),
                                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in errors.items() if "examples" not in k},
                     indent=2))
    print("\n".join(flines))


if __name__ == "__main__":
    main()
