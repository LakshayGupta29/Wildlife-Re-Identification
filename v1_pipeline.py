"""Wildlife Re-ID, Version 1 (cosine nearest-identity baseline). Team: Spot On.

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
FEATURE_MODE = 'raw'     # 'raw' or 'pca_whiten'
PCA_DIM = 256            # used only when FEATURE_MODE == 'pca_whiten'
RUN_NAME = 'v1b-raw-mean2'      # shows up in the output file name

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

if FEATURE_MODE == 'pca_whiten':
    from sklearn.decomposition import PCA
    feat = PCA(n_components=PCA_DIM, whiten=True, random_state=SEED).fit_transform(feat).astype(np.float32)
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

def make_split(train, seed=SEED):
    r = np.random.default_rng(seed)
    val_idx, val_label = [], []
    for sp, g in train.groupby('species'):
        idents = np.array(g['identity'].unique(), dtype=object); r.shuffle(idents)
        n_new = max(1, int(round(NEW_FRAC * len(idents))))
        new_ids = set(idents[:n_new])
        for i in g.index[g['identity'].isin(new_ids)]:
            val_idx.append(i); val_label.append('new_individual')
        for ident in idents[n_new:]:
            rows = g.index[g['identity'] == ident].to_numpy()
            if len(rows) >= 2 and r.random() < KNOWN_FRAC:
                i = r.choice(rows); val_idx.append(i); val_label.append(ident)
    val = train.loc[val_idx].copy(); val['truth'] = val_label
    gal = train.drop(index=val_idx)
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

# --- tune tau per species on validation ---
taus = np.round(np.arange(0.0, 1.0001, 0.02), 2)
res_val = identity_scores(gal, val, 'mean2')                  # similarities computed once, reused for every tau
truth_all = val['truth'].tolist(); species_all = val['species'].to_numpy()
best_tau, rows = {}, []
for sp in sorted(val['species'].unique()):
    idx = np.where(species_all == sp)[0]; truth_sp = [truth_all[i] for i in idx]; res = []
    for t in taus:
        preds = rank_top5(res_val, len(val), {s: (t if s == sp else 0.0) for s in res_val})
        res.append((t, map5([preds[i] for i in idx], truth_sp)))
    res = np.array(res); j = res[:, 1].argmax(); best_tau[sp] = float(res[j, 0])
    never = rank_top5(res_val, len(val), {s: -1.0 for s in res_val})
    rows.append((sp, len(idx), map5([never[i] for i in idx], truth_sp), res[j, 1], res[j, 0]))
    plt.plot(res[:, 0], res[:, 1], label=sp)
plt.xlabel('tau (score given to new_individual)'); plt.ylabel('val MAP@5'); plt.legend(); plt.show()
print(pd.DataFrame(rows, columns=['species', 'n_val', 'MAP@5 never new', 'MAP@5 tuned', 'best tau']))

# --- extremes of tau ---
res_val = identity_scores(gal, val, 'mean2')
truth_l = val['truth'].tolist()
print('tau=-1 (never new):', round(map5(rank_top5(res_val, len(val), -1.0), truth_l), 4))
print('tau=9  (always new first):', round(map5(rank_top5(res_val, len(val), 9.0), truth_l), 4))
print('tuned:', round(map5(rank_top5(res_val, len(val), best_tau), truth_l), 4), best_tau)

# --- error analysis ---
vp, vs = predict(gal, val, best_tau, agg='mean2', with_scores=True)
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
test_pred = predict(train, test, best_tau, agg='mean2')
sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
# format checks from the problem statement
assert len(sub) == len(test) and sub['id'].is_unique
assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
out = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else 'submission.csv'
print('config:', RUN_NAME, FEATURE_MODE, PCA_DIM if FEATURE_MODE == 'pca_whiten' else '-')
sub.to_csv(out, index=False); print('wrote', out, sub.shape); print(sub.head())

