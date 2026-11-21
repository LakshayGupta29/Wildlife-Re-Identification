# Individual contributions

Only work that exists in the commit history is listed here.

## Version 1
| Member | Part | Commits |
|---|---|---|
| Lakshay Gupta | Parts 1, 2, 3a: `identity_scores` and `rank_top5` (cosine scoring, `new_individual` as a candidate with score tau); `map5` and `make_split` (identity-level validation split); data exploration; repo setup | `673e92d`, `7ac159e`, `c09a42b`, `74861aa` |
| Himanshu | Parts 3b and 4: `predict` wrapper; leakage checks and metric tests; max vs mean-of-two experiment; per-species tau tuning (later pooled over four splits); extremes of tau; error analysis; final fit and submission file; Kaggle runs and submissions v1a, v1b, v1c | `ff98425`, `54e011a`, `2822f24`, `f89bd14`, `0b580a8`, `75618bf`, `9253233`, `3592c44`, `6a70958`, `fe23625` |
| Varun, Bhawna | Not assigned in Version 1. Their parts start in Version 2a (below). | |

Version 1b changed the validation split (Lakshay) and the aggregation and tau tuning (Himanshu). Version 1c changed the feature setup (Lakshay) and the tau tuning and aggregation (Himanshu).

## Version 2a (PCA whitening)
Shares for this version: Himanshu 30, Varun 25, Lakshay 25, Bhawna 20.

| Member | Part | Commits |
|---|---|---|
| Himanshu | Starter file for 2a with a TODO part for each member; raw copy of the descriptors and the leakage note for PCA; `score_features` and the before/after feature table; Kaggle run and submission v2a (0.77754) | `c3ccc55`, `fa7ca90`, `df96d6d`, `c304a8a` |
| Varun | PCA whitening function `whiten` and its checks | `14e0dea` |
| Lakshay | `map5_for_species` and `tune_tau` (per-species tau over the validation splits); `explore` (data exploration summary and plot) | `ef8f461`, `aa079b7` |
| Bhawna | `group_table` and `error_report` (error analysis by species, known or new, viewpoint); `pca_variance_report` (variance explained by PCA directions) | `8e1bf6e`, `b0d2ca5` |

`c304a8a` makes `v2_pipeline.py` on branch `v2a` identical to the Kaggle notebook `v2a-whiten-2026-11-21`. The notebook is one file, so the commits above in `v2_pipeline.py` are the record of who wrote which part.
