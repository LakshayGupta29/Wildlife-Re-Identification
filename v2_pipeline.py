"""Wildlife Re-ID, Version 2a (whitened features). Team: Spot On.

Each TODO marker names the owner. Fill your part, test it, and commit it from your own account.
  TODO[Varun]    PCA whitening of the features
  TODO[Lakshay]  config wiring and the finer tau grid (whitened similarities are much smaller than raw cosines)
  TODO[Himanshu] validation checks and the before/after comparison table; Kaggle notebook and submission
  TODO[Bhawna]   data exploration notes, PCA variance plot, directions-kept table, error analysis notes

ONE pipeline file. Sections run in pipeline order:
  setup -> data exploration -> metric and validation split -> predictor
  -> tau tuning, checks and error analysis -> final fit and submission file
"""
import os, glob, numpy as np, pandas as pd
import matplotlib
if os.environ.get('HEADLESS'): matplotlib.use('Agg')
import matplotlib.pyplot as plt
pd.set_option('display.width', 140)
SEED = 0
rng = np.random.default_rng(SEED)

# ===== CONFIG (change between submissions; commit each change with the tag) =====
FEATURE_MODE = 'pca_whiten'  # 'raw', 'center' or 'pca_whiten'
PCA_DIM = 2000           # used only when FEATURE_MODE == 'pca_whiten'
WHITEN_REG = 0.01        # added to every PCA variance (relative to the mean variance) before dividing
RUN_NAME = 'v2a-whiten'  # shows up in the output file name
# TODO[Lakshay] (config wiring): check that PCA_DIM and WHITEN_REG are the only knobs the whitening block uses, and that the
#   'config:' print at the end of the file shows them; add a short comment on what each knob does.

def find_data_dir():
    if os.environ.get('DATA_DIR'): return os.environ['DATA_DIR']
    for root in ['/kaggle/input', './data', '.']:
        hits = glob.glob(os.path.join(root, '**', 'train.csv'), recursive=True)
        if hits: return os.path.dirname(hits[0])
    raise FileNotFoundError('train.csv not found; set DATA_DIR')
DATA_DIR = find_data_dir(); print('DATA_DIR =', DATA_DIR)

# ===== load data (shared setup, same for everyone) =====
train = pd.read_csv(f'{DATA_DIR}/train.csv')
test  = pd.read_csv(f'{DATA_DIR}/test.csv')
ids   = pd.read_csv(f'{DATA_DIR}/miewid_ids.csv')
feat  = np.load(f'{DATA_DIR}/miewid_features.npy').astype(np.float32)
id_col = ids.columns[0]
row_of = {i: r for r, i in enumerate(ids[id_col].astype(str))}   # image id -> row in feature file
assert len(row_of) == len(feat)
feat_raw = feat.copy()   # original descriptors, kept for the comparison tables below

def whiten(feat, n_components, reg, seed=0):
    """PCA whitening, one small step per line"""
    from sklearn.decomposition import PCA
    # step 1: learn the PCA directions from the descriptors (no labels are used)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(feat)
    # step 2: write every descriptor in terms of those directions (2152 numbers -> n_components numbers)
    projected = pca.transform(feat)
    # step 3: how much the descriptors vary along each direction
    variance = pca.explained_variance_
    # step 4: add a small number to every variance, so directions with almost no variation are not blown up
    small_extra = reg * variance.mean()
    # step 5: standard deviation of each direction
    std = np.sqrt(variance + small_extra)
    # step 6: divide each direction by its standard deviation, so every direction has about the same size (whitening)
    whitened = projected / std
    return whitened.astype(np.float32), pca

def check_whitened(z, pca):
    """sanity checks printed in the log"""
    # check 1: no broken numbers
    assert np.isfinite(z).all(), 'whitened features contain NaN or inf'
    # check 2: shape and how much of the total variation the kept directions cover
    kept = pca.explained_variance_ratio_.sum()
    print('whitened shape', z.shape, '| variance kept by these directions:', round(float(kept), 4))
    # check 3: after whitening every direction should have variance close to 1
    first = z[:, 0].var()
    last = z[:, -1].var()
    print('variance of first / last direction after whitening:', round(float(first), 3), '/', round(float(last), 3))

if FEATURE_MODE == 'pca_whiten':
    feat, pca = whiten(feat, PCA_DIM, WHITEN_REG, SEED)
    check_whitened(feat, pca)
if FEATURE_MODE == 'center':
    feat = feat - feat[[row_of[str(i)] for i in train['id']]].mean(0, keepdims=True)   # subtract the mean training vector
# L2-normalise so that dot product = cosine similarity
feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-12)
def X(df): return feat[[row_of[str(i)] for i in df['id']]]
print(train.shape, test.shape, feat.shape)


print(train.groupby('species')['identity'].nunique().rename('identities'))
print(test['species'].value_counts().rename('test images'))
per_id = train.groupby('identity').size()
print('images per identity: min', per_id.min(), 'median', per_id.median(), 'max', per_id.max())
print('identities with 1 image:', (per_id == 1).sum(), 'of', len(per_id))
print(train['viewpoint'].value_counts(dropna=False).head(12))
per_id.hist(bins=40); plt.xlabel('train images per identity'); plt.ylabel('identities'); plt.show()
# TODO[Bhawna] (data exploration): add 3-4 lines of notes under this plot: class balance per species, share of identities
#   with a single image, most common viewpoints, and why single-image identities make the task hard.
# TODO[Bhawna] (feature analysis): fit PCA on the descriptors, plot the cumulative explained variance against the number of
#   components, then add a small table "directions kept (500, 1000, 2000, all) vs validation MAP@5" (change PCA_DIM and rerun).

def map5(preds, truth):
    tot = 0.0
    for p, y in zip(preds, truth):
        for k, lab in enumerate(p[:5], start=1):
            if lab == y:
                tot += 1.0 / k; break
    return tot / len(truth)

print(round(map5([['LEO0317','LEO0102'], ['HYE0007','HYE0042','new_individual'],
                  ['LEO0102','LEO0009','new_individual'], ['new_individual','HYE0198']],
                 ['LEO0317','HYE0042','new_individual','HYE0011']), 3))

NEW_FRAC, KNOWN_FRAC, NEW_MAX_IMGS = 0.15, 0.50, 2

def make_split(train, seed=SEED):
    r = np.random.default_rng(seed)
    val_idx, val_label, drop_idx = [], [], []
    for sp, g in train.groupby('species'):
        idents = np.array(g['identity'].unique(), dtype=object); r.shuffle(idents)
        n_new = max(1, int(round(NEW_FRAC * len(idents))))
        for ident in idents[:n_new]:
            rows = g.index[g['identity'] == ident].to_numpy()
            keep = r.choice(rows, size=min(NEW_MAX_IMGS, len(rows)), replace=False)
            for i in keep:
                val_idx.append(i); val_label.append('new_individual')
            drop_idx += [i for i in rows if i not in set(keep)]   # remaining images of a new identity stay out of the gallery
        for ident in idents[n_new:]:
            rows = g.index[g['identity'] == ident].to_numpy()
            if len(rows) >= 2 and r.random() < KNOWN_FRAC:
                i = r.choice(rows); val_idx.append(i); val_label.append(ident)
    val = train.loc[val_idx].copy(); val['truth'] = val_label
    gal = train.drop(index=val_idx + drop_idx)
    return gal.reset_index(drop=True), val.reset_index(drop=True)

gal, val = make_split(train)
print('gallery', len(gal), '| validation', len(val), '| val new_individual share', round((val.truth == 'new_individual').mean(), 3))

def identity_scores(gal, query, agg='max'):
    res = {}
    Xg_all, Xq_all = X(gal), X(query)
    for sp in query['species'].unique():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        qi = np.where(query['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        uniq, start = np.unique(labs_s, return_index=True)
        S = Xq_all[qi] @ Xg_all[gi][order].T
        if agg == 'max':
            best = np.maximum.reduceat(S, start, axis=1)
        elif agg == 'mean2':
            ends = np.append(start[1:], S.shape[1]); cols = []
            for s0, e0 in zip(start, ends):
                blk = S[:, s0:e0]
                cols.append(np.partition(blk, -2, axis=1)[:, -2:].mean(1) if blk.shape[1] >= 2 else blk[:, 0])
            best = np.stack(cols, axis=1)
        else:
            raise ValueError(agg)
        res[sp] = (qi, uniq, best)
    return res

def rank_top5(res, n_queries, tau, topk=5, with_scores=False):
    out = [None] * n_queries; sc = [None] * n_queries
    for sp, (qi, uniq, best) in res.items():
        t = tau[sp] if isinstance(tau, dict) else tau
        cand = np.concatenate([best, np.full((len(qi), 1), t, dtype=best.dtype)], axis=1)
        names = np.concatenate([uniq, ['new_individual']])
        top = np.argsort(-cand, axis=1)[:, :topk]
        for a, q in enumerate(qi):
            out[q] = [names[j] for j in top[a]]; sc[q] = [float(cand[a, j]) for j in top[a]]
    return (out, sc) if with_scores else out

# ===== tau tuning, checks and error analysis =====
# --- predict wrapper ---
def predict(gal, query, tau, agg='max', topk=5, with_scores=False):
    return rank_top5(identity_scores(gal, query, agg), len(query), tau, topk, with_scores)

# --- leakage checks and metric tests ---
# PCA is fitted on feature vectors only (train and test descriptors together) and never sees an identity label,
# so the validation answers cannot leak into it; the validation gallery/query split only decides which identities are compared.
assert set(gal['id']).isdisjoint(set(val['id'])), 'val images must not be in the gallery'
assert not set(val[val.truth == 'new_individual']['identity']) & set(gal['identity']), 'new individuals must have NO gallery images'
assert val[val.truth != 'new_individual']['identity'].isin(gal['identity']).all()
assert map5([['A','B']], ['A']) == 1.0 and abs(map5([['B','A']], ['A']) - 0.5) < 1e-9 and map5([['B','C']], ['A']) == 0.0
print('checks passed')

# --- experiment: max vs mean of two best images ---
rows = []
for agg in ['max', 'mean2']:
    res_v = identity_scores(gal, val, agg)
    for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        rows.append((agg, t, map5(rank_top5(res_v, len(val), t), val['truth'].tolist())))
print(pd.DataFrame(rows, columns=['agg', 'tau', 'val MAP@5']).pivot(index='tau', columns='agg', values='val MAP@5').round(4))

# --- tune tau per species, pooled over several validation splits ---
taus = np.round(np.arange(0.0, 1.0001, 0.02), 2)
# TODO[Lakshay] (tau grid): whitened similarities are small (best tau is around 0.1, not 0.44), so a step of 0.02 is coarse.
#   Use a finer grid, for example np.arange(0.0, 1.0001, 0.01), and print a warning if a best tau lies at the edge of the grid.
splits = [make_split(train, seed=sd) for sd in range(4)]
res_all = [identity_scores(g, v, 'max') for g, v in splits]   # similarities computed once, reused for every tau
best_tau, rows = {}, []
for sp in sorted(train['species'].unique()):
    curve = np.zeros(len(taus)); n_sp = 0
    for (g, v), rs in zip(splits, res_all):
        idx = np.where(v['species'].to_numpy() == sp)[0]; truth_sp = [v['truth'].iloc[i] for i in idx]; n_sp += len(idx)
        for a, t in enumerate(taus):
            preds = rank_top5(rs, len(v), {s: (t if s == sp else 0.0) for s in rs})
            curve[a] += map5([preds[i] for i in idx], truth_sp) * len(idx)
    curve /= n_sp; j = curve.argmax(); best_tau[sp] = float(taus[j])
    rows.append((sp, n_sp, curve[0], curve[j], taus[j]))
    plt.plot(taus, curve, label=sp)
plt.xlabel('tau (score given to new_individual)'); plt.ylabel('val MAP@5 (4 splits)'); plt.legend(); plt.show()
print(pd.DataFrame(rows, columns=['species', 'n_val (4 splits)', 'MAP@5 tau=0', 'MAP@5 tuned', 'best tau']))

# --- extremes of tau ---
res_val = identity_scores(gal, val, 'max')
truth_l = val['truth'].tolist()
print('tau=-1 (never new):', round(map5(rank_top5(res_val, len(val), -1.0), truth_l), 4))
print('tau=9  (always new first):', round(map5(rank_top5(res_val, len(val), 9.0), truth_l), 4))
print('tuned:', round(map5(rank_top5(res_val, len(val), best_tau), truth_l), 4), best_tau)

# --- before/after: centred features (v1c) vs whitened features, same validation splits ---
def l2norm(a):
    """scale every row to length 1, so a dot product between two rows is their cosine similarity"""
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    return a / (lengths + 1e-12)

def score_features(F, taus=np.round(np.arange(0.0, 1.0001, 0.02), 2)):
    """tuned validation MAP@5 for any feature matrix F, always scored the same way"""
    global feat
    old_feat = feat
    feat = F                                              # step 1: use F as the features for a moment
    try:
        res = [identity_scores(g, v, 'max') for g, v in splits]       # step 2: similarities on every validation split
        best, table = tune_tau(splits, res, taus, plot=False)         # step 3: best tau per species
    finally:
        feat = old_feat                                   # step 4: put the original features back
    weighted = table['MAP@5 tuned'] * table['n_val (4 splits)']       # step 5: average over the two species,
    pooled = float(weighted.sum() / table['n_val (4 splits)'].sum())  #         weighted by their number of queries
    return pooled, best

# features 1: centred (v1c): subtract the average training descriptor, then scale to length 1
train_rows = [row_of[str(i)] for i in train['id']]
mean_vector = feat_raw[train_rows].mean(0, keepdims=True)
F_center = l2norm(feat_raw - mean_vector)
# features 2: whitened (v2a): whiten the raw descriptors, then scale to length 1
whitened, _ = whiten(feat_raw, PCA_DIM, WHITEN_REG, SEED)
F_white = l2norm(whitened)
# score both the same way and print the table
score_center, taus_center = score_features(F_center)
score_white, taus_white = score_features(F_white)
cmp_rows = [('centred (v1c)', score_center, taus_center), ('whitened (v2a)', score_white, taus_white)]
print(pd.DataFrame(cmp_rows, columns=['features', 'validation MAP@5 (tuned)', 'best taus']))

# --- error analysis ---
# TODO[Bhawna] (error analysis): the groupby tables below give MAP@5 by species, known/new and viewpoint; add 2-3 lines saying
#   which group is weakest and why (for example leopards, rare viewpoints, single-image identities).
vp, vs = predict(gal, val, best_tau, agg='max', with_scores=True)
val['pred'] = vp
def one(p, y):
    for k, lab in enumerate(p, 1):
        if lab == y: return 1.0 / k
    return 0.0
val['ap'] = [one(p, y) for p, y in zip(val['pred'], val['truth'])]
val['kind'] = np.where(val['truth'] == 'new_individual', 'new', 'known')
print('overall val MAP@5:', round(val['ap'].mean(), 4))
print(val.groupby('species')['ap'].agg(['mean', 'size']).round(3), '\n')
print(val.groupby('kind')['ap'].agg(['mean', 'size']).round(3), '\n')
print(val.groupby(val['viewpoint'].fillna('missing'))['ap'].agg(['mean', 'size']).sort_values('size', ascending=False).round(3))

# ===== final fit and submission file =====
# --- final fit on all training data and submission file ---
test_pred = predict(train, test, best_tau, agg='max')
sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
# format checks from the problem statement
assert len(sub) == len(test) and sub['id'].is_unique
assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
out = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else 'submission.csv'
print('config:', RUN_NAME, FEATURE_MODE, (PCA_DIM, WHITEN_REG) if FEATURE_MODE == 'pca_whiten' else '-')
sub.to_csv(out, index=False); print('wrote', out, sub.shape); print(sub.head())
