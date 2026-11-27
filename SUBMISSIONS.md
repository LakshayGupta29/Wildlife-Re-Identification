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
| 10 | `v3c-prop-2026-11-23` | 2026-11-23 | Himanshu | v3b plus score propagation between similar test images (kNN graph); not kept | - | 0.82364 |
| 11 | `v3d-noprop-2026-11-23` | 2026-11-23 | Himanshu | v3b with SIFT bonus, MLP weight and tau retuned together on sighting-level splits, no propagation; not kept | - | 0.78890 |
| 12 | `v3e-rawmatch-2026-11-23` | 2026-11-23 | Lakshay | v3b plus a raw keypoint-match-count bonus (its code is inside v3f) | - | 0.82554 |
| 13 | `v3f-stack-2026-11-24` | 2026-11-24 | Himanshu | LightGBM LambdaRank ranker over all signals (base score, centroid, SIFT, MLP, raw match), trained on 3 matched splits with identity-disjoint cross-validation | - | 0.83393 |
| 14 | `v3g-testlike-2026-11-24` | 2026-11-24 | Himanshu | v3e with weights chosen on validation queries re-weighted to look like the test; not kept | - | 0.82358 |
| 15 | `v3h-tuned-2026-11-24` | 2026-11-24 | Lakshay | v3f with a tuned ranker (7 leaves) and 5-seed rank averaging | - | 0.83773 |
| 16 | `v3i-t2t-2026-11-24` | 2026-11-24 | Lakshay | v3h plus test-to-test evidence (neighbouring test photos); ranker used only if it beats the base score in CV | - | 0.84453 |
| 17 | `v3j-c50s5-2026-11-24` | 2026-11-24 | Lakshay | v3i with 50 candidates and 5 matched splits; no gain, not kept | - | 0.84449 |
| 18 | `v3k.1-addons20-2026-11-24` | 2026-11-24 | Himanshu | v3i plus pair model and bagged ranker; LDA projection, same/other-view matches, neighbour votes; CRC, exhaustive SIFT, test-to-test SIFT | - | 0.84913 |
| 19 | `v3k.5-shortlist-2026-11-25` | 2026-11-25 | Himanshu | v3k.1 plus a LightGBM shortlist specialist trained out of fold | - | 0.85022 |
| 20 | `v3k.7-round2-2026-11-25` | 2026-11-25 | Himanshu | LNBNN + round-2 ranker + geometry check; the share of new_individual-first drifted to 46.1% and the score fell (fixed in v3k.8b); not kept | - | 0.83317 |
| 21 | `v3k.8b-geometry-safe-2026-11-25` | 2026-11-25 | Himanshu | v3k.5 plus LNBNN keypoint index (faiss) with RANSAC geometry-checked matches; new_individual-first share kept inside a band | - | 0.86089 |
| 22 | `v3k.11-rootsift-2026-11-25` | 2026-11-25 | Himanshu | v3k.8b plus RootSIFT with mutual check, graph features, verified twins among test photos, validation-to-test shift report | - | 0.86204 |
| 23 | `v3k.13-hyena-views-2026-11-26` | 2026-11-26 | Himanshu | v3k.11 plus hyena whole-animal evidence by photo type | - | 0.86775 |
| 24 | `v3k.14.2-hyena-rerank-specialist-check-2026-11-26` | 2026-11-26 | Himanshu | v3k.13 with specialist features kept only if a CV self-check passes (they were dropped); hyena re-ranker test with safety checks | 0.9262 (see note 6) | 0.86805 |
| 25 | `v3k.15-five-splits-2026-11-26` | 2026-11-26 | Himanshu | v3k.14.2 with five matched splits | - | 0.86943 |
| 26 | `v3k15-leo039-2026-11-26.csv` | 2026-11-26 | Team (csv only) | Result file derived from v3k.15 (csv only, no notebook of its own); not selected | - | 0.86882 |
| 27 | `v3k.16-sibling-pass2-8splits-2026-11-26` | 2026-11-26 | Himanshu | v3k.15 plus pass 2 (nearest test queries vote with the ranker top answer, with a CV check and three test checks), 8 matched splits, MLP weight 0.2 | 0.9311 | 0.87925 |
| 28 | `v3k15-16-merge-2026-11-27.csv` | 2026-11-27 | Team (csv only) | Result file: top-5 lists of v3k.15 and v3k.16 combined by 1/rank votes (csv only, no notebook of its own); not selected | - | 0.87863 |
| 29 | `v3k.17-train-8splits-2026-11-27` | 2026-11-27 | Himanshu | Same method as v3k.16; training notebook that also saves the trained artifacts (pass 3 tried and rejected by CV) | 0.9305 | 0.87754 |
| 30 | `v3k.17-train-5splits-2026-11-27` | 2026-11-27 | Himanshu | v3k.17 training notebook with 5 matched splits | - | 0.87590 |
| 31 | `v3k.17-train-5splits-t2t-2026-11-27` | 2026-11-27 | Himanshu | v3k.17 with 5 splits, test-to-test pass 2 variant | - | 0.87631 |
| 32 | `v3k.17-inference-2026-11-27` | 2026-11-27 | Himanshu | Inference notebook: loads saved artifacts of v3k.17-train-8splits (dataset v3k17-8split-artifacts), same feature code, no training | - | 0.87754 (same as the training run) |

Notes
1. The v1a validation split was 92.7% `new_individual`, so its score was inflated. The split was fixed in v1b (46% new).
2. Out-of-sample estimate: tau tuned on two splits and scored on the other two.
3. Tuned and scored on the main validation split, so it is a little optimistic. On the four pooled splits, centred features scored 0.7708 and whitened features 0.7997.
4. The v1b and v1c notebooks differ from their first commits only by comments and `RUN_NAME`. Their tags were moved to `0f77906` (v1b) and `60cf50d` (v1c) so each matches its Kaggle notebook. The v1a tag was re-created on `7ac159e`.
5. v3a-sift and v3a-pcaall differ only in the PCA fit (train only vs train and test descriptors): +0.001 on the local validation, +0.043 on the public leaderboard.
6. From v3f on, validation numbers are cross-validated MAP@5 over matched splits, so they are not comparable with the single-split numbers of rows 1 to 9. Most rows of v3f to v3k.15 did not record a CV figure.
7. Run-to-run noise: the same code scored 0.87925 (v3k.16) and 0.87754 (v3k.17, 8 splits). The first difference between the two runs is inside the LightGBM shortlist specialist. One test photo is about 0.0012 on the public leaderboard, so differences of about 0.002 between v3k.16, v3k.17 (8 splits), v3k.17 (5 splits) and the t2t variant are within noise.
8. The inference notebook (row 32) reproduced the 8-split training run: the same public score, so the saved artifacts and inference code match the training notebook.
9. Tried and not used (at or below 0 in CV): test-time hubness correction, reverse nearest neighbours, near-copy matching, score fusion and normalisation, a sibling vote for new_individual, and pass 3. Only the learned test-to-test pass 2 helped.
10. Rows 26 and 28 are csv-only result files (a variant of v3k.15 and a merge of the v3k.15 and v3k.16 top-5 lists by 1/rank votes, made with the assistant's help). They were made only for comparison and are not selected as final submissions.
11. Rows 10, 11, 12, 14, 17, 20, 26 and 28 have no tag or branch of their own: they are short-lived variants or result files (see section 4 of the final report). The Kaggle notebook version holds the exact code of each notebook run.

Observations: the max over images beat the mean of the two best (0.775 vs 0.750 on four splits); a same-viewpoint bonus lowered the score and was dropped.

**Final submissions selected on Kaggle:** `v3k.16-sibling-pass2-8splits-2026-11-26` (0.87925), `v3k.17-inference-2026-11-27` (0.87754) and `v3k.17-train-5splits-t2t-2026-11-27` (0.87631).
