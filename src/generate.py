"""Synthetic rider generator for RideMates.

Generates rider profiles, a rider-level 80/10/10 split, oracle-labeled
training pairs, and fixed per-query evaluation pools. The dataset is never
committed: it is regenerated from config + seed.

Usage: python generate.py --scale debug|full [--config path]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent


def load_config(path=None):
    with open(path or SRC_DIR / "config.json", encoding="utf-8") as handle:
        return json.load(handle)


def generate_riders(cfg, n, rng):
    """Sample n rider profiles. Returns a dict of (n,)/(n,2)/(n,7) arrays."""
    feats = cfg["features"]
    width, height = cfg["map"]["width_km"], cfg["map"]["height_km"]
    grid_x, grid_y = cfg["map"]["region_grid"]

    xy = rng.uniform([0.0, 0.0], [width, height], size=(n, 2))  # (n, 2) km
    col = np.minimum((xy[:, 0] / (width / grid_x)).astype(int), grid_x - 1)
    row = np.minimum((xy[:, 1] / (height / grid_y)).astype(int), grid_y - 1)
    region = row * grid_x + col  # (n,) tile id in [0, grid_x*grid_y)

    day_probs = np.full(7, feats["available_days"]["weekday_prob"])
    day_probs[5:] = feats["available_days"]["weekend_prob"]  # Sat, Sun
    days = rng.random((n, 7)) < day_probs  # (n, 7) bool Mon..Sun
    empty = ~days.any(axis=1)
    while empty.any():  # every rider must have >=1 available day
        days[empty] = rng.random((int(empty.sum()), 7)) < day_probs
        empty = ~days.any(axis=1)

    def clipped_normal_int(spec, size):
        raw = rng.normal(spec["mean"], spec["std"], size)
        return np.clip(np.rint(raw), spec["min"], spec["max"]).astype(int)

    bike = rng.choice(len(feats["bike_type"]["categories"]), size=n,
                      p=feats["bike_type"]["probs"])
    style = rng.choice(len(feats["riding_style"]["categories"]), size=n,
                       p=feats["riding_style"]["probs"])
    trip = rng.choice(2, size=n, p=feats["trip_type"]["probs"])
    max_km = rng.uniform(feats["max_meetup_km"]["low"],
                         feats["max_meetup_km"]["high"], n)
    pace = clipped_normal_int(feats["pace"], n)
    miles = np.clip(rng.normal(feats["miles_per_day"]["mean"],
                               feats["miles_per_day"]["std"], n),
                    feats["miles_per_day"]["min"], feats["miles_per_day"]["max"])
    stops = rng.choice(
        np.arange(feats["stop_frequency"]["min"], feats["stop_frequency"]["max"] + 1),
        size=n, p=feats["stop_frequency"]["probs"])
    weather = clipped_normal_int(feats["weather_tolerance"], n)
    age = clipped_normal_int(feats["age"], n)
    exp_spec = feats["experience"]
    exp_raw = (rng.gamma(exp_spec["gamma_shape"], exp_spec["gamma_scale"], n)
               + exp_spec["age_coef"] * (age - 18))  # right-skewed, age-correlated
    experience = np.clip(exp_raw, 0.0,
                         np.minimum(exp_spec["max_years"], age - 16))
    sex = rng.choice(2, size=n, p=feats["sex"]["probs"])

    return {"xy": xy, "region": region, "days": days, "trip": trip,
            "max_km": max_km, "bike": bike, "style": style, "pace": pace,
            "miles": miles, "stops": stops, "weather": weather, "age": age,
            "experience": experience, "sex": sex}


def split_riders(n, cfg, rng):
    """Disjoint rider-level split: pairs are sampled only inside a split."""
    order = rng.permutation(n)
    n_train = int(round(n * cfg["splits"]["train"]))
    n_dev = int(round(n * cfg["splits"]["dev"]))
    return (order[:n_train], order[n_train:n_train + n_dev],
            order[n_train + n_dev:])


def eligibility(riders, idx):
    """Hard-constraint gate among riders[idx]. Returns (k, k) bool, diag False."""
    sub = {key: value[idx] for key, value in riders.items()}
    same_region = sub["region"][:, None] == sub["region"][None, :]  # (k, k)
    shared_day = (sub["days"].astype(np.int32) @ sub["days"].astype(np.int32).T) > 0
    same_trip = sub["trip"][:, None] == sub["trip"][None, :]
    sq = (sub["xy"] ** 2).sum(axis=1)  # (k,)
    dist_sq = sq[:, None] + sq[None, :] - 2.0 * (sub["xy"] @ sub["xy"].T)  # (k, k)
    dist = np.sqrt(np.maximum(dist_sq, 0.0))
    max_ok = dist <= np.minimum(sub["max_km"][:, None], sub["max_km"][None, :])
    elig = same_region & shared_day & same_trip & max_ok
    np.fill_diagonal(elig, False)
    return elig


def soft_scores(riders, i, j, cfg):
    """Oracle score in [0, 1] for pair arrays (i, j).

    v1: weighted sum of per-feature agreements (linear in |a-b|).
    v2: v1 base plus three observable interaction modifiers — style-conditioned
    pace sensitivity, bike+style synergy bonus, experience–pace safety penalty —
    then clipped to [0, 1].
    """
    w = cfg["oracle"]["weights"]
    feats = cfg["features"]
    pace_rng = feats["pace"]["max"] - feats["pace"]["min"]
    miles_rng = feats["miles_per_day"]["max"] - feats["miles_per_day"]["min"]
    stops_rng = feats["stop_frequency"]["max"] - feats["stop_frequency"]["min"]
    weather_rng = feats["weather_tolerance"]["max"] - feats["weather_tolerance"]["min"]
    exp_rng = feats["experience"]["max_years"]

    pace_term = w["pace"] * (1.0 - np.abs(riders["pace"][i] - riders["pace"][j]) / pace_rng)
    rest = (
        w["riding_style"] * (riders["style"][i] == riders["style"][j])
        + w["bike_type"] * (riders["bike"][i] == riders["bike"][j])
        + w["miles_per_day"] * (1.0 - np.abs(riders["miles"][i] - riders["miles"][j]) / miles_rng)
        + w["stop_frequency"] * (1.0 - np.abs(riders["stops"][i] - riders["stops"][j]) / stops_rng)
        + w["experience"] * (1.0 - np.abs(riders["experience"][i] - riders["experience"][j]) / exp_rng)
        + w["weather_tolerance"] * (1.0 - np.abs(riders["weather"][i] - riders["weather"][j]) / weather_rng)
    )
    if cfg["oracle"].get("version", 1) == 1:
        return pace_term + rest  # (m,)

    mods = cfg["oracle"]["v2_modifiers"]
    styles = feats["riding_style"]["categories"]
    spirited = styles.index("spirited")
    relaxed = styles.index("relaxed")
    style_i, style_j = riders["style"][i], riders["style"][j]
    factor = np.where(
        (style_i == spirited) & (style_j == spirited),
        mods["pace_factor_both_spirited"],
        np.where((style_i == relaxed) & (style_j == relaxed),
                 mods["pace_factor_both_relaxed"], 1.0))
    score = factor * pace_term + rest  # (m,)

    synergy = ((riders["bike"][i] == riders["bike"][j])
               & (style_i == style_j)) * mods["synergy_bonus_bike_and_style"]
    exp_gap = np.abs(riders["experience"][i] - riders["experience"][j])
    pace_max = np.maximum(riders["pace"][i], riders["pace"][j])  # level, invisible to |a-b|
    safety = ((exp_gap > mods["safety_experience_gap_years"])
              & (pace_max >= mods["safety_pace_min"])) * -mods["safety_penalty"]
    return np.clip(score + synergy + safety, 0.0, 1.0)  # (m,)


def _label_split(riders, split_idx, cfg, rng):
    """Label all eligible unordered pairs inside one split with ONE noise draw each.

    Returns (elig, label_mat, score_mat) in split-local index space:
    label_mat (k, k) int8, -1 = ineligible; score_mat (k, k) float32.
    """
    elig = eligibility(riders, split_idx)  # (k, k)
    iu, ju = np.where(np.triu(elig, 1))  # upper triangle: one draw per unordered pair
    scores = soft_scores(riders, split_idx[iu], split_idx[ju], cfg)  # (m,)
    noise = rng.normal(0.0, cfg["oracle"]["noise_sigma"], scores.shape)
    labels = ((scores + noise) > cfg["oracle"]["threshold"]).astype(np.int8)
    k = len(split_idx)
    label_mat = np.full((k, k), -1, dtype=np.int8)
    score_mat = np.zeros((k, k), dtype=np.float32)
    label_mat[iu, ju] = labels
    label_mat[ju, iu] = labels
    score_mat[iu, ju] = scores
    score_mat[ju, iu] = scores
    return elig, label_mat, score_mat


def _sample_train_pairs(split_idx, elig, label_mat, score_mat, cfg, rng):
    """Query-centric sampling: up to candidates_per_rider eligible candidates per rider."""
    per_rider = cfg["candidates_per_rider"]
    q_list, c_list = [], []
    for local_q in range(len(split_idx)):
        cands = np.flatnonzero(elig[local_q])
        if cands.size == 0:
            continue
        if cands.size > per_rider:
            cands = rng.choice(cands, size=per_rider, replace=False)
        q_list.append(np.full(cands.size, local_q))
        c_list.append(cands)
    local_q = np.concatenate(q_list)  # (m,)
    local_c = np.concatenate(c_list)  # (m,)
    return {"query": split_idx[local_q], "cand": split_idx[local_c],
            "label": label_mat[local_q, local_c].astype(np.int8),
            "score": score_mat[local_q, local_c]}


def _build_pools(split_idx, elig, label_mat, score_mat, cfg, rng):
    """Fixed evaluation pools: all eligible candidates per query, capped at pool_cap.

    All positives are kept; negatives are seeded-sampled to fill the cap.
    Queries with no eligible candidate or no positive are skipped (NDCG undefined).
    """
    cap = cfg["eval"]["pool_cap"]
    queries, cands, labels, scores, offsets = [], [], [], [], [0]
    skipped_no_eligible = skipped_no_positive = 0
    for local_q in range(len(split_idx)):
        pool = np.flatnonzero(elig[local_q])
        if pool.size == 0:
            skipped_no_eligible += 1
            continue
        pool_labels = label_mat[local_q, pool]
        pos = pool[pool_labels == 1]
        neg = pool[pool_labels == 0]
        if pos.size == 0:
            skipped_no_positive += 1
            continue
        if pool.size > cap:  # keep all positives, fill with sampled negatives
            keep_neg = rng.choice(neg, size=max(cap - pos.size, 0), replace=False)
            pool = np.concatenate([pos, keep_neg])
        queries.append(np.full(pool.size, split_idx[local_q]))
        cands.append(split_idx[pool])
        labels.append(label_mat[local_q, pool].astype(np.int8))
        scores.append(score_mat[local_q, pool])
        offsets.append(offsets[-1] + pool.size)
    return {"query": np.concatenate(queries), "cand": np.concatenate(cands),
            "label": np.concatenate(labels), "score": np.concatenate(scores),
            "offsets": np.array(offsets, dtype=np.int64),
            "skipped_no_eligible": skipped_no_eligible,
            "skipped_no_positive": skipped_no_positive}


def build_dataset(cfg, scale_name):
    """Pure build: riders -> split -> labels -> train pairs + dev/test pools + stats."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["scales"][scale_name]["n_riders"]
    riders = generate_riders(cfg, n, rng)
    train_idx, dev_idx, test_idx = split_riders(n, cfg, rng)

    out = {"riders": riders, "train_idx": train_idx, "dev_idx": dev_idx,
           "test_idx": test_idx}
    stats = {"scale": scale_name, "seed": cfg["seed"], "n_riders": n,
             "oracle_version": cfg["oracle"].get("version", 1),
             "split_sizes": {"train": len(train_idx), "dev": len(dev_idx),
                             "test": len(test_idx)}}

    for name, idx in (("train", train_idx), ("dev", dev_idx), ("test", test_idx)):
        elig, label_mat, score_mat = _label_split(riders, idx, cfg, rng)
        eligible_pairs = int(np.triu(elig, 1).sum())
        upper = np.triu(label_mat == 1, 1).sum()
        stats[name] = {
            "eligible_unordered_pairs": eligible_pairs,
            "positive_rate": float(upper / eligible_pairs) if eligible_pairs else None,
            "mean_eligible_per_rider": float(elig.sum(axis=1).mean()),
        }
        if name == "train":
            out["train_pairs"] = _sample_train_pairs(idx, elig, label_mat,
                                                     score_mat, cfg, rng)
            stats[name]["sampled_pairs"] = int(out["train_pairs"]["label"].size)
            stats[name]["sampled_positive_rate"] = float(
                out["train_pairs"]["label"].mean())
        else:
            pools = _build_pools(idx, elig, label_mat, score_mat, cfg, rng)
            out[f"{name}_pools"] = pools
            pool_sizes = np.diff(pools["offsets"])
            stats[name].update({
                "n_queries": int(pool_sizes.size),
                "mean_pool_size": float(pool_sizes.mean()),
                "pool_positive_rate": float(pools["label"].mean()),
                "skipped_no_eligible": pools["skipped_no_eligible"],
                "skipped_no_positive": pools["skipped_no_positive"],
            })
    out["stats"] = stats
    return out


def data_dir(scale_name, cfg):
    version = cfg["oracle"].get("version", 1)
    return PROJECT_DIR / "data" / f"{scale_name}_v{version}"


def save_dataset(data, scale_name, cfg):
    out_dir = data_dir(scale_name, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f"rider_{key}": value for key, value in data["riders"].items()}
    arrays.update({"train_idx": data["train_idx"], "dev_idx": data["dev_idx"],
                   "test_idx": data["test_idx"]})
    for key, value in data["train_pairs"].items():
        arrays[f"train_{key}"] = value
    for split in ("dev", "test"):
        for key, value in data[f"{split}_pools"].items():
            if isinstance(value, np.ndarray):
                arrays[f"{split}_{key}"] = value
    np.savez_compressed(out_dir / "dataset.npz", **arrays)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as handle:
        json.dump(data["stats"], handle, indent=2)
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["debug", "full"], default="debug")
    parser.add_argument("--config", default=None)
    parser.add_argument("--oracle-version", type=int, default=None,
                        help="override config oracle version (1 or 2)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.oracle_version is not None:
        cfg["oracle"]["version"] = args.oracle_version
    data = build_dataset(cfg, args.scale)
    out_dir = save_dataset(data, args.scale, cfg)
    stats = data["stats"]
    lo, hi = cfg["oracle"]["target_positive_rate"]
    rate = stats["train"]["positive_rate"]
    flag = "OK" if lo <= rate <= hi else "OUT OF TARGET RANGE"
    print(json.dumps(stats, indent=2))
    print(f"train positive rate {rate:.3f} target [{lo}, {hi}] -> {flag}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
