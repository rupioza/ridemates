### Baselines — scale=full, split=dev, oracle v2, seed=230
Queries: 335, pool items: 3536, pool positive rate: 0.297

| baseline | ndcg@10 | p@10 | auc |
|---|---|---|---|
| random_floor | 0.5884 | 0.2352 | 0.5030 |
| cosine | 0.8982 | 0.2964 | 0.8784 |
| logreg_absdiff | 0.9337 | 0.3015 | 0.9237 |
| oracle_noisy_ref | 0.9101 | 0.2973 | 0.9084 |
| oracle_score_ceiling | 0.9499 | 0.3030 | 0.9505 |
