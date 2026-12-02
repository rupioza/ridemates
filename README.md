# RideMates: Learning to Rank Compatible Riding Partners (CS230)

Two-stage rider matching: a hard-constraint filter (region, shared days, trip type,
meet-up distance) followed by a learned compatibility ranker over soft preferences.
Primary data is synthetic with a hidden rule-based oracle; the model must rediscover
the oracle from labeled pairs alone. Evaluation: NDCG@10 (primary), AUC and P@10
(secondary), on held-out rider splits.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py"   # 28 tests
.venv\Scripts\python.exe src\generate.py --scale full                 # data/full_v2/ (not committed)
.venv\Scripts\python.exe src\evaluate.py --scale full --split dev     # results/full_v2_dev_baselines.md
.venv\Scripts\python.exe src\train.py --scale full --lr 1e-3 --dropout 0.1 `
    --tower 64,32,16 --head 32,16 --tag champion                      # two-tower (champion config)
.venv\Scripts\python.exe src\demo.py                                  # try the matcher
```

`src/config.json` holds the full generator/oracle/eval spec (seed 230). Generated
data is never committed; it regenerates deterministically from config + seed.
The labeling oracle is versioned: v2 (current) adds three non-linear interactions;
`--oracle-version 1` reproduces the earlier linear labeler.

## Try it: find ridemates for yourself

Describe yourself on the command line and get a ranked list from the synthetic
population of 4,096 riders, produced by the real two-stage pipeline
(hard-constraint gate → learned two-tower ranking):

```powershell
.venv\Scripts\python.exe src\demo.py --me --bike sport --style spirited --pace 8 `
    --miles 250 --experience 12 --trip day --days sat,sun --region 3 --max-km 60
```

```
QUERY: you - zone 3 (Bay Area), max 60 km
Gate funnel: 4096 riders -> same region 507 -> +shared day 466 -> +trip type 335 -> +distance 219
TOP 10 (model score | hidden oracle score, '+' = above match threshold 0.65):
  1. #2052  1.000 | 1.000+  18.8 km  sport  spirited  pace 8 ...
Check: 10/10 of the model's top picks clear the oracle threshold vs 37% of the pool
```

What each flag means (every one has a default, so set only what matters to you):

| flag | meaning | values (default) |
|---|---|---|
| `--bike` | motorcycle type | cruiser, sport, touring, adv, standard (sport) |
| `--style` | riding style | relaxed, spirited, longhaul, offroad (spirited) |
| `--pace` | how fast you like to ride, 1 calm to 10 race | 1-10 (5) |
| `--miles` | typical distance per riding day, miles | 50-400 (180) |
| `--stops` | break frequency, 1 rare to 5 frequent | 1-5 (3) |
| `--experience` | years riding | 0-30 (5) |
| `--weather` | bad-weather tolerance, 1 fair-weather only to 10 rides in anything | 1-10 (5) |
| `--trip` | trip length you are matching for | day, multiday (day) |
| `--days` | days you are free to ride | comma list mon..sun (sat,sun) |
| `--region` | your zone on the map, see below | 0-7 (random) |
| `--x`, `--y` | exact position in km instead of `--region` | 0-400, 0-200 |
| `--max-km` | how far you are willing to travel to meet | km (50) |
| `--age` | recorded only; never used by the model | (35) |
| `--top` | how many candidates to print | (10) |

Product note: in a real deployment the region rule would be dropped entirely; the
only thing that matters is how far a candidate is "from me" (ideally road
distance, not straight-line). The zone layer here keeps the course-scope geometry
simple and models a local riding community; see Limitations in the report.

The world is an abstract 8-zone rectangle (100×100 km tiles) rendered as a
California-style vertical strip (zone names are display-only):

```
        W (coast)            E (inland)
   +------------------+------------------+
   | 3 Bay Area       | 7 Shasta North   |   N
   +------------------+------------------+   ^
   | 2 Central Coast  | 6 Sierra Foothill|   |
   +------------------+------------------+
   | 1 LA Basin       | 5 Mojave         |
   +------------------+------------------+
   | 0 San Diego Coast| 4 Imperial Desert|
   +------------------+------------------+
          (eight 100 x 100 km zones)
```

Modes: no flags = seeded random rider from the population; `--rider N` = a specific
rider; `--seed N` = a different random one; `--me` = you, from the flags above.

## How to verify it works

1. **Unit tests (24):** metric hand-cases, gate counterfactuals, oracle interaction
   probes, split-leakage, determinism (quick-start line 3).
2. **Reproduce the tables:** every number in `results/` regenerates exactly from
   config + seed via the quick-start commands (fixed seeds end-to-end).
3. **Demo ground-truth check:** the demo prints the hidden oracle's verdict next to
   each recommendation. The model never sees the oracle, so top picks clearing the
   threshold at far above the pool base rate is direct evidence the ranking works.
4. **Significance:** `src\bootstrap.py` runs a paired bootstrap (two-tower vs logistic
   regression) over test queries.

## Headline results (test split, touched once; 311 queries)

| model | NDCG@10 | AUC |
|---|---|---|
| random within gate | 0.6113 | 0.4935 |
| cosine similarity | 0.9186 | 0.8916 |
| logistic regression on abs-diff features | 0.9450 | 0.9312 |
| **two-tower (this project)** | 0.9427 | **0.9362** |
| noiseless-oracle ceiling | 0.9579 | 0.9521 |

Two-tower vs logreg on NDCG@10 is a statistical tie (paired bootstrap 95% CI
[−0.0135, +0.0084]) with an AUC edge; on dev it led by +0.0093 (stable across
three training seeds: 0.9430/0.9417/0.9403). Ablations show the model exploits the
oracle's non-linear interactions (masking riding style costs −0.14 NDCG); without
the filter stage 97% of top-10 picks violate hard constraints, so the learned score
cannot replace the gate, which is the point of the two-stage design. 64% of the
model's remaining top-rank errors are label-noise borderline cases. Serving speed:
~6,700 candidates/sec on CPU via `src/matcher.py`, the standalone matching module
(profiles in, ranked list out) that an app would integrate.

## Repository layout

- `src/`: generator (`generate.py`), feature encoding (`features.py`), metrics
  (`metrics.py`), baselines (`baselines.py`), evaluation (`evaluate.py`), two-tower
  model (`model.py`) + training (`train.py`), matching module (`matcher.py`),
  analysis (`analyze.py`, `bootstrap.py`), demo CLI (`demo.py`), unit tests.
- `results/`: committed metric tables and run records (JSON + Markdown); regenerate
  with the quick-start commands above (fixed seed gives identical numbers).
- Names in `.gitignore` (planning notes and records, course templates, generated data,
  model weights, venv) are local working files kept outside the repository.

## License & contact

Copyright (c) 2026 Krzysztof Rupar. **All rights reserved**; see [LICENSE](LICENSE).
The repository is public for portfolio and evaluation purposes; any use beyond
viewing requires my written permission. For licensing, collaboration, or product
inquiries: **ruparkrzysiek@gmail.com**.

