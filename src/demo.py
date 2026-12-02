"""RideMates demo CLI: rank compatible partners for one query rider.

Runs the real two-stage pipeline on the generated rider population:
hard-constraint gate -> champion two-tower scores -> ranked top-K.
Because the data is synthetic, the hidden oracle verdict is printed next to
each candidate as a correctness check (the model never saw the oracle).

Usage:
  python demo.py                 # seeded random query rider
  python demo.py --rider 1234    # specific rider by id
  python demo.py --me --bike sport --style spirited --pace 8 --miles 250 \
      --experience 10 --weather 7 --stops 2 --trip day --days sat,sun \
      --region 3 --max-km 60     # YOU as the query rider
"""
import argparse
import logging
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # before any TF import
logging.getLogger("tensorflow").setLevel(logging.ERROR)  # hides Keras deprecation chatter

import numpy as np

from analyze import load_champion
from features import encode_riders, standardize
from generate import (PROJECT_DIR, data_dir, load_config, soft_scores)
from evaluate import load_dataset
from matcher import gate_funnel, query_gate

DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# Display-only California skin: the data lives on an abstract 400x200 km
# rectangle (region = row*4 + col); we RENDER it rotated 90° as a vertical
# 2x4 "California" strip (north at the top). Coordinates/eligibility unchanged.
REGION_NAMES = {
    0: "San Diego Coast", 4: "Imperial Desert",     # data col 0 -> far south
    1: "LA Basin",        5: "Mojave",              # data col 1
    2: "Central Coast",   6: "Sierra Foothills",    # data col 2
    3: "Bay Area",        7: "Shasta North",        # data col 3 -> far north
}


def california_map(query_region):
    """ASCII vertical map (north on top); [*] marks the query rider's zone."""
    lines = ["      W (coast)           E (inland)",
             "   +----------------+----------------+"]
    for col in (3, 2, 1, 0):                      # data col 3 = north
        west, east = col, col + 4                 # region ids (row0/row1)
        cells = []
        for rid in (west, east):
            mark = "*" if rid == query_region else " "
            cells.append(f" {mark}{rid} {REGION_NAMES[rid]:<12.12}")
        lines.append("   |" + cells[0] + "|" + cells[1] + "|")
        if col:
            lines.append("   +----------------+----------------+")
    lines.append("   +----------------+----------------+  (100x100 km zones)")
    return "\n".join(lines)


def build_custom_rider(riders, cfg, args, rng):
    """Append a user-specified rider to the population; returns its index."""
    feats = cfg["features"]
    grid_x, grid_y = cfg["map"]["region_grid"]
    tile_w = cfg["map"]["width_km"] / grid_x
    tile_h = cfg["map"]["height_km"] / grid_y
    if args.x is not None and args.y is not None:
        xy = np.array([[float(args.x), float(args.y)]])
        col = min(int(xy[0, 0] // tile_w), grid_x - 1)
        row = min(int(xy[0, 1] // tile_h), grid_y - 1)
        region = row * grid_x + col
    else:
        region = args.region if args.region is not None else int(rng.integers(grid_x * grid_y))
        row, col = divmod(region, grid_x)[0], region % grid_x
        xy = np.array([[(col + 0.5) * tile_w, (row + 0.5) * tile_h]])  # tile center
    days = np.zeros((1, 7), dtype=bool)
    for name in args.days.split(","):
        days[0, DAY_NAMES.index(name.strip().lower())] = True
    new = {
        "xy": xy, "region": np.array([region]), "days": days,
        "trip": np.array([feats["trip_type"]["categories"].index(args.trip)]),
        "max_km": np.array([float(args.max_km)]),
        "bike": np.array([feats["bike_type"]["categories"].index(args.bike)]),
        "style": np.array([feats["riding_style"]["categories"].index(args.style)]),
        "pace": np.array([int(args.pace)]),
        "miles": np.array([float(args.miles)]),
        "stops": np.array([int(args.stops)]),
        "weather": np.array([int(args.weather)]),
        "age": np.array([int(args.age)]),
        "experience": np.array([float(args.experience)]),
        "sex": np.array([0]),
    }
    merged = {key: np.concatenate([riders[key], new[key]]) for key in riders}
    return merged, merged["region"].shape[0] - 1


def profile_row(riders, cfg, idx):
    feats = cfg["features"]
    days = "".join("MTWTFSS"[d] if riders["days"][idx][d] else "-"
                   for d in range(7))
    return (f"{feats['bike_type']['categories'][int(riders['bike'][idx])]:<9}"
            f"{feats['riding_style']['categories'][int(riders['style'][idx])]:<10}"
            f"pace {int(riders['pace'][idx]):>2}  "
            f"{round(float(riders['miles'][idx])):>3} mi/d  "
            f"stops {int(riders['stops'][idx])}  "
            f"{riders['experience'][idx]:>4.1f} yr  "
            f"wx {int(riders['weather'][idx]):>2}  "
            f"{feats['trip_type']['categories'][int(riders['trip'][idx])]:<9}"
            f"days {days}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rider", type=int, default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--scale", default="full")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    # --me: describe yourself and get your ridemates
    parser.add_argument("--me", action="store_true",
                        help="query with a custom rider from the flags below")
    parser.add_argument("--bike", default="sport",
                        help="cruiser|sport|touring|adv|standard")
    parser.add_argument("--style", default="spirited",
                        help="relaxed|spirited|longhaul|offroad")
    parser.add_argument("--pace", type=int, default=5, help="1-10")
    parser.add_argument("--miles", type=float, default=180, help="miles/day 50-400")
    parser.add_argument("--stops", type=int, default=3, help="1-5")
    parser.add_argument("--experience", type=float, default=5, help="years 0-30")
    parser.add_argument("--weather", type=int, default=5, help="tolerance 1-10")
    parser.add_argument("--age", type=int, default=35, help="not used by the model")
    parser.add_argument("--trip", default="day", help="day|multiday")
    parser.add_argument("--days", default="sat,sun",
                        help="comma list: mon..sun")
    parser.add_argument("--region", type=int, default=None,
                        help="zone 0-7 (see the map; 3=Bay Area, 1=LA Basin)")
    parser.add_argument("--x", type=float, default=None, help="km, 0-400")
    parser.add_argument("--y", type=float, default=None, help="km, 0-200")
    parser.add_argument("--max-km", type=float, default=50.0,
                        help="max meet-up distance")
    args = parser.parse_args()

    cfg = load_config(args.config)
    arrays, riders = load_dataset(args.scale, cfg)
    rng = np.random.default_rng(args.seed if args.seed is not None
                                else cfg["seed"])
    if args.me:
        riders, q = build_custom_rider(riders, cfg, args, rng)
        region = int(riders["region"][q])
        print(f"\nQUERY: you - zone {region} ({REGION_NAMES[region]}), "
              f"max {riders['max_km'][q]:.0f} km")
    else:
        n = riders["region"].shape[0]
        q = args.rider if args.rider is not None else int(rng.integers(n))
        region = int(riders["region"][q])
        print(f"\nQUERY rider #{q} - zone {region} ({REGION_NAMES[region]})")
    print("  " + profile_row(riders, cfg, q))
    print(california_map(int(riders["region"][q])))

    mask, dist = query_gate(riders, q)
    funnel = gate_funnel(riders, q)
    print(f"Gate funnel: {funnel['others']} riders -> same region "
          f"{funnel['same_region']} -> +shared day {funnel['plus_shared_day']} "
          f"-> +trip type {funnel['plus_trip_type']} "
          f"-> +distance {funnel['plus_distance']}")
    eligible = np.flatnonzero(mask)                                  # (k,)
    if eligible.size == 0:
        print("No eligible candidates: widen --max-km, add --days, or try "
              "another --region.")
        return

    encoded_std = standardize(encode_riders(riders, cfg),
                              arrays["train_idx"])                   # (n, 14)
    model = load_champion(cfg, encoded_std.shape[1])
    q_block = np.repeat(encoded_std[q][np.newaxis, :], eligible.size, axis=0)
    scores = model.predict([q_block, encoded_std[eligible]],
                           verbose=0).ravel()                        # (k,)

    oracle = soft_scores(riders, np.full(eligible.size, q), eligible, cfg)
    order = np.argsort(-scores, kind="stable")[:args.top]
    thr = cfg["oracle"]["threshold"]

    print(f"\nTOP {min(args.top, eligible.size)} (model score | hidden oracle "
          f"score, '+' = above match threshold {thr}):")
    for rank, j in enumerate(order, start=1):
        c = eligible[j]
        verdict = "+" if oracle[j] > thr else " "
        print(f"{rank:>3}. #{c:<5} {scores[j]:.3f} | {oracle[j]:.3f}{verdict} "
              f"{dist[c]:>5.1f} km  " + profile_row(riders, cfg, c))

    top_oracle_hits = int((oracle[order] > thr).sum())
    overall_rate = float((oracle > thr).mean())
    zone = int(riders["region"][q])
    print(f"\nAll {len(order)} picks are from your zone {zone} "
          f"({REGION_NAMES[zone]}); the same-region rule is part of the hard "
          f"gate, so no cross-zone candidate can ever appear here.")
    print(f"Check: {top_oracle_hits}/{len(order)} of the model's top picks "
          f"clear the oracle threshold vs {overall_rate:.0%} of the whole "
          f"eligible pool - the ranking should beat the base rate.")


if __name__ == "__main__":
    main()
