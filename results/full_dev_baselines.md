### Baselines — scale=full, split=dev, seed=230
Queries: 345, pool items: 3625, pool positive rate: 0.307

| baseline | ndcg@10 | p@10 | auc |
|---|---|---|---|
| random_floor | 0.6024 | 0.2426 | 0.4957 |
| cosine | 0.8979 | 0.3070 | 0.8786 |
| logreg_absdiff | 0.9408 | 0.3101 | 0.9317 |
| oracle_noisy_ref | 0.8913 | 0.3038 | 0.8695 |
| oracle_score_ceiling | 0.9403 | 0.3101 | 0.9321 |
