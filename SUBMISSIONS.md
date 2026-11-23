# Kaggle submissions

One row per Kaggle submission. The tag is the Kaggle notebook version name; it includes the date and identifies the exact notebook version that produced the submission file.

| # | Tag (Kaggle notebook version) | Date | Submitted by | Model / change | Val MAP@5 | Public LB |
|---|---|---|---|---|---|---|
| 1 | `v1a-raw-max-2026-11-20` | 2026-11-20 | Himanshu | Raw MiewID features, cosine, best image per identity, `new_individual` score tuned per species | 0.93 (see note 1) | 0.67725 |
| 2 | `v1b-raw-mean2-2026-11-20` | 2026-11-20 | Himanshu | Fixed validation split (identity-level hold-out); mean of two best images per identity | 0.761 | 0.74223 |
| 3 | `v1c-center-max-2026-11-20` | 2026-11-20 | Himanshu | Mean-centred features; best image per identity; tau pooled over four validation splits | 0.766 (see note 2) | 0.76642 |
| 4 | `v2a-whiten-2026-11-21` | 2026-11-21 | Himanshu | PCA-whitened features (2000 components); best image per identity; tau pooled over four validation splits | 0.819 (see note 3) | 0.77754 |
| 5 | `v2b-centroid-2026-11-22` | 2026-11-22 | Himanshu | PCA-whitened features; best image per identity blended with the identity centroid (weight 0.5) | 0.812 | 0.79463 |
| 6 | `v2c-tune-2026-11-22` | 2026-11-22 | Himanshu | v2b with tuned whitening strength (0.03); PCA fitted on train and test descriptors | 0.815 | 0.79332 |
| 7 | `v3a-sift-2026-11-22` | 2026-11-22 | Himanshu | v2c plus SIFT keypoint check (top 20 identities, ratio test + RANSAC); PCA fitted on train descriptors only | 0.829 | 0.78066 |
| 8 | `v3a-pcaall-2026-11-22` | 2026-11-22 | Himanshu | v3a-sift with PCA fitted on train and test descriptors (no labels used) | 0.832 | 0.82332 |
| 9 | `v3b-mlp-2026-11-23` | 2026-11-23 | Himanshu | v3a-pcaall plus an MLP embedding score (per-species MLPClassifier trained from scratch; hidden-layer similarity added with weight 0.2 tuned on validation) | 0.835 | 0.82554 |

Notes
1. The v1a validation split was 92.7% `new_individual`, so its score was inflated. The split was fixed in v1b (46% new).
2. Out-of-sample estimate: tau tuned on two splits and scored on the other two.
3. Tuned and scored on the main validation split, so it is a little optimistic. On the four pooled splits, centred features scored 0.7708 and whitened features 0.7997.
4. The v1b and v1c notebooks differ from their first commits only by comments and `RUN_NAME`. Their tags were moved to `0f77906` (v1b) and `60cf50d` (v1c) so each matches its Kaggle notebook. The v1a tag was re-created on `7ac159e`.
5. v3a-sift and v3a-pcaall differ only in the PCA fit (train only vs train and test descriptors): +0.001 on the local validation, +0.043 on the public leaderboard.

Observations: the max over images beat the mean of the two best (0.775 vs 0.750 on four splits); a same-viewpoint bonus lowered the score and was dropped.

**Final submission selected on Kaggle (up to 1):** to be decided before the deadline (currently best: `v3b-mlp-2026-11-23`).
