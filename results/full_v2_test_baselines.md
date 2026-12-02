### Baselines — scale=full, split=test, oracle v2, seed=230
Queries: 311, pool items: 2938, pool positive rate: 0.297

| baseline | ndcg@10 | p@10 | auc |
|---|---|---|---|
| random_floor | 0.6113 | 0.2350 | 0.4935 |
| cosine | 0.9186 | 0.2759 | 0.8916 |
| logreg_absdiff | 0.9450 | 0.2768 | 0.9312 |
| oracle_noisy_ref | 0.9044 | 0.2743 | 0.9066 |
| oracle_score_ceiling | 0.9579 | 0.2788 | 0.9521 |
