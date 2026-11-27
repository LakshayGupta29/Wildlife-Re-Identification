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

## Version 2b (identity centroids)
| Member | Part | Commits |
|---|---|---|
| Varun | Centroid blend in `identity_scores` (`CENTROID_W`: the best-image score moves towards the similarity to the identity centroid) | `d106e7a` |
| Bhawna | `CENTROID_W = 0.5` setting and the `v2b-centroid` run name | `6fad7c9` |
| Lakshay | Table of the centroid weight (0, 0.3, 0.5, 0.7) on the whitened features; comments and version label for 2b | `c4e17c4`, `4311724` |
| Himanshu | Kaggle run and submission v2b-centroid-2026-11-22 (0.79463); notebook, tag and release | see the tag `v2b-centroid-2026-11-22` |

## Version 2c (tuned whitening strength)
| Member | Part | Commits |
|---|---|---|
| Bhawna | Table of the whitening strength `WHITEN_REG` (0.003, 0.01, 0.03, 0.1) | `dc907ba` |
| Varun | `agg` option in `score_features` and the table of max against mean of the two best images | `c2a5dc6` |
| Lakshay | Finer table of the centroid weight around 0.5; `WHITEN_REG = 0.03` and the 2c label | `5055908`, `267e00f` |
| Himanshu | Kaggle run and submission v2c-tune-2026-11-22 (0.79332); notebook, tag and release | see the tag `v2c-tune-2026-11-22` |

## Version 3a (SIFT keypoint check)
| Member | Part | Commits |
|---|---|---|
| Bhawna | SIFT settings, the `PCA_FIT` option and `TRAIN_ROWS`, the loader `load_sift` for the provided keypoints | `03e2148` |
| Lakshay | `match_pair` ; `pick_pairs` and the bonus code (which gallery images are matched, bonus for the identity score); `RUN_NAME` and `PCA_FIT` for v3a-pcaall | `f26164c`, `ea49b36`, `334dea4` |
| Himanshu | `sift_inliers` and the tuning of the SIFT bonus; loader fixes for the Kaggle layout; Kaggle runs and submissions v3a-sift (0.78066) and v3a-pcaall (0.82332); notebooks, tags and releases | `bb5a162`, `8de7cbc`, `42c6f36`, `98aaca3` |
| Varun |  | |

v3a-pcaall differs from v3a-sift only in the PCA fit (train and test descriptors, no labels used).

## Version 3b (MLP embedding score)
| Member | Part | Commits |
|---|---|---|
| Bhawna | v3b pipeline started from v3a-pcaall; MLP settings (hidden units, penalty, epochs, input dimensions, weights tried) | `1a3a9fd` |
| Varun | `mlp_scores` (one MLPClassifier per species trained from scratch; hidden-layer similarity, best image blended with the identity centroid); `with_mlp`, the MLP weight grid and the per-species tau on the validation splits | `5311917` |
| Lakshay | Final fit with SIFT bonus and MLP score, submission file, notebook `v3b-mlp-2026-11-23`, tag and release | `15df45a` |
| Himanshu | Kaggle run and submission v3b-mlp-2026-11-23 (0.82554) | see the tag `v3b-mlp-2026-11-23` |

`v3b_pipeline.py` at the tag `v3b-mlp-2026-11-23` is identical to the code of the Kaggle notebook version `v3b-mlp-2026-11-23`.

## Version 3f (LambdaRank ranker)
| Member | Part | Commits |
|---|---|---|
| Varun | Candidate feature table for the ranker | branch `v3f-stack-2026-11-24` |
| Himanshu | LightGBM LambdaRank ranker on matched splits with identity-disjoint CV, final ranker; Kaggle run v3f (0.83393); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3f-stack-2026-11-24` |

## Version 3h (tuned ranker)
| Member | Part | Commits |
|---|---|---|
| Lakshay | Tuned ranker (7 leaves) and 5-seed rank averaging | branch `v3h-tuned-2026-11-24` |
| Bhawna | Per-split comparison printout | branch `v3h-tuned-2026-11-24` |
| Himanshu | v3h started from the v3f code; Kaggle run v3h (0.83773); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3h-tuned-2026-11-24` |

## Version 3i (test-to-test evidence)
| Member | Part | Commits |
|---|---|---|
| Lakshay | Test-to-test evidence (EXP, PROPS) | branch `v3i-t2t-2026-11-24` |
| Varun | Use the ranker only if it beats the base score in CV | branch `v3i-t2t-2026-11-24` |
| Himanshu | v3i started from the v3h code; Kaggle run v3i (0.84453); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3i-t2t-2026-11-24` |

## Version 3k.1 (add-ons)
| Member | Part | Commits |
|---|---|---|
| Varun | LDA projection, same/other-view matches, neighbour votes | branch `v3k.1-addons20-2026-11-24` |
| Lakshay | CRC, exhaustive SIFT, test-to-test SIFT | branch `v3k.1-addons20-2026-11-24` |
| Himanshu | Pair model and bagged ranker; Kaggle run v3k.1 (0.84913); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.1-addons20-2026-11-24` |

## Version 3k.5 (shortlist specialist)
| Member | Part | Commits |
|---|---|---|
| Lakshay | Shortlist specialist (LightGBM) and its out-of-fold training | branch `v3k.5-shortlist-2026-11-25` |
| Bhawna | Recall printout for the shortlist specialist | branch `v3k.5-shortlist-2026-11-25` |
| Himanshu | Specialist candidates and features wired into the ranker; Kaggle run v3k.5 (0.85022); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.5-shortlist-2026-11-25` |

## Version 3k.8b (geometry)
| Member | Part | Commits |
|---|---|---|
| Varun | Keep the new_individual-first share inside the band | branch `v3k.8b-geometry-safe-2026-11-25` |
| Himanshu | LNBNN keypoint index (faiss) and geometry-checked matches (RANSAC); Kaggle run v3k.8b (0.86089); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.8b-geometry-safe-2026-11-25` |

## Version 3k.11 (RootSIFT)
| Member | Part | Commits |
|---|---|---|
| Lakshay | v3l graph features | branch `v3k.11-rootsift-2026-11-25` |
| Varun | Verified twins among the test photos | branch `v3k.11-rootsift-2026-11-25` |
| Bhawna | Validation-to-test shift report | branch `v3k.11-rootsift-2026-11-25` |
| Himanshu | RootSIFT with mutual check, feature-group ablation; Kaggle run v3k.11 (0.86204); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.11-rootsift-2026-11-25` |

## Version 3k.13 (hyena views)
| Member | Part | Commits |
|---|---|---|
| Lakshay | Hyena whole-animal evidence by photo type | branch `v3k.13-hyena-views-2026-11-26` |
| Himanshu | v3k.13 started from the v3k.11 code; Kaggle run v3k.13 (0.86775); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.13-hyena-views-2026-11-26` |

## Version 3k.14.2 (specialist check)
| Member | Part | Commits |
|---|---|---|
| Varun | Specialist self-check | branch `v3k.14.2-hyena-rerank-specialist-check-2026-11-26` |
| Bhawna | Specialist-check printout | branch `v3k.14.2-hyena-rerank-specialist-check-2026-11-26` |
| Himanshu | Hyena re-ranker test with safety checks; Kaggle run v3k.14.2 (0.86805); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.14.2-hyena-rerank-specialist-check-2026-11-26` |

## Version 3k.15 (five splits)
| Member | Part | Commits |
|---|---|---|
| Bhawna | Five matched splits | branch `v3k.15-five-splits-2026-11-26` |
| Himanshu | v3k.15 started from the v3k.14.2 code; Kaggle run v3k.15 (0.86943); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.15-five-splits-2026-11-26` |

## Version 3k.16 (pass-2 sibling votes)
| Member | Part | Commits |
|---|---|---|
| Lakshay | Eight matched splits | branch `v3k.16-sibling-pass2-8splits-2026-11-26` |
| Bhawna | MLP weight 0.2 and pass-2 check 2 | branch `v3k.16-sibling-pass2-8splits-2026-11-26` |
| Himanshu | Pass-2 sibling votes with CV check and test checks 1 and 3; Kaggle run v3k.16 (0.87925); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.16-sibling-pass2-8splits-2026-11-26` |

## Version 3k.17 (saved artifacts, inference)
| Member | Part | Commits |
|---|---|---|
| Varun | Pass-3 attempt with CV check (rejected by CV) | branch `v3k.17-train-8splits-2026-11-27` |
| Bhawna | List the saved artifact files | branch `v3k.17-train-8splits-2026-11-27` |
| Himanshu | Training notebook that saves the artifacts; Kaggle runs v3k.17 8 splits (0.87754), 5 splits (0.87590), t2t 5 splits (0.87631); inference notebook (0.87754, same score as the training run); the file renamed to the version name, with the teammates' parts marked where they go | branch `v3k.17-train-8splits-2026-11-27` |

## Use of AI assistance
An AI coding agent helped Himanshu build the notebooks, run experiments and prepare the branches and these documents. Two agent-run experiments (a notebook run by Kaggle user leo039 and a merge of the v3k.15 and v3k.16 submissions) were done only for comparison and were never selected as final submissions. No test labels were assigned by hand, by inspection or by an agent.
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

## Version 2b (identity centroids)
| Member | Part | Commits |
|---|---|---|
| Varun | Centroid blend in `identity_scores` (`CENTROID_W`: the best-image score moves towards the similarity to the identity centroid) | `d106e7a` |
| Bhawna | `CENTROID_W = 0.5` setting and the `v2b-centroid` run name | `6fad7c9` |
| Lakshay | Table of the centroid weight (0, 0.3, 0.5, 0.7) on the whitened features; comments and version label for 2b | `c4e17c4`, `4311724` |
| Himanshu | Kaggle run and submission v2b-centroid-2026-11-22 (0.79463); notebook, tag and release | see the tag `v2b-centroid-2026-11-22` |

## Version 2c (tuned whitening strength)
| Member | Part | Commits |
|---|---|---|
| Bhawna | Table of the whitening strength `WHITEN_REG` (0.003, 0.01, 0.03, 0.1) | `dc907ba` |
| Varun | `agg` option in `score_features` and the table of max against mean of the two best images | `c2a5dc6` |
| Lakshay | Finer table of the centroid weight around 0.5; `WHITEN_REG = 0.03` and the 2c label | `5055908`, `267e00f` |
| Himanshu | Kaggle run and submission v2c-tune-2026-11-22 (0.79332); notebook, tag and release | see the tag `v2c-tune-2026-11-22` |

## Version 3a (SIFT keypoint check)
| Member | Part | Commits |
|---|---|---|
| Bhawna | SIFT settings, the `PCA_FIT` option and `TRAIN_ROWS`, the loader `load_sift` for the provided keypoints | `03e2148` |
| Lakshay | `match_pair` ; `pick_pairs` and the bonus code (which gallery images are matched, bonus for the identity score); `RUN_NAME` and `PCA_FIT` for v3a-pcaall | `f26164c`, `ea49b36`, `334dea4` |
| Himanshu | `sift_inliers` and the tuning of the SIFT bonus; loader fixes for the Kaggle layout; Kaggle runs and submissions v3a-sift (0.78066) and v3a-pcaall (0.82332); notebooks, tags and releases | `bb5a162`, `8de7cbc`, `42c6f36`, `98aaca3` |
| Varun |  | |

v3a-pcaall differs from v3a-sift only in the PCA fit (train and test descriptors, no labels used).

## Version 3b (MLP embedding score)
| Member | Part | Commits |
|---|---|---|
| Bhawna | v3b pipeline started from v3a-pcaall; MLP settings (hidden units, penalty, epochs, input dimensions, weights tried) | `1a3a9fd` |
| Varun | `mlp_scores` (one MLPClassifier per species trained from scratch; hidden-layer similarity, best image blended with the identity centroid); `with_mlp`, the MLP weight grid and the per-species tau on the validation splits | `5311917` |
| Lakshay | Final fit with SIFT bonus and MLP score, submission file, notebook `v3b-mlp-2026-11-23`, tag and release | `15df45a` |
| Himanshu | Kaggle run and submission v3b-mlp-2026-11-23 (0.82554) | see the tag `v3b-mlp-2026-11-23` |

`v3b_pipeline.py` at the tag `v3b-mlp-2026-11-23` is identical to the code of the Kaggle notebook version `v3b-mlp-2026-11-23`.
