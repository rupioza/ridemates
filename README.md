# RideMates — Learning to Rank Compatible Riding Partners (CS230)

Two-stage rider matching: a hard-constraint filter (region, shared days, trip type,
meet-up distance) followed by a learned compatibility ranker over soft preferences.
Primary data is synthetic with a hidden rule-based oracle; the model must rediscover
the oracle from labeled pairs alone. Evaluation: NDCG@10 (primary), AUC and P@10
(secondary), on held-out rider splits.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py"   # 21 tests
.venv\Scripts\python.exe src\generate.py --scale full                 # data/full/ (not committed)
.venv\Scripts\python.exe src\evaluate.py --scale full --split dev     # results/full_dev_baselines.md
```

`src/config.json` holds the full generator/oracle/eval spec (seed 230). Generated
data is never committed — it regenerates deterministically from config + seed.

## Repository layout

- `src/` — generator (`generate.py`), feature encoding (`features.py`), metrics
  (`metrics.py`), baselines (`baselines.py`), evaluation (`evaluate.py`), unit tests.
- `results/` — committed metric tables (JSON + Markdown) per scale/split; regenerate
  with the quick-start commands above (fixed seed → identical numbers).
- Names in `.gitignore` (planning notes and records, course templates, generated data,
  venv) are local working files kept outside the repository.

