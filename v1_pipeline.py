"""Wildlife Re-ID, Version 1 (cosine nearest-identity baseline). Team: Spot On.

ONE pipeline file. Every section between BEGIN/END markers belongs to ONE member.
Each member opens this file on GitHub (pencil icon), pastes their snippet between
their own markers, and commits from their OWN account. Do not edit other people's sections.

Order of execution (this is why sections are not next to each other by owner):
  setup -> EDA (Bhawna) -> metric+split (Varun) -> predictor (Lakshay) -> experiment (Varun)
  -> tau tuning (Himanshu) -> error analysis + final fit (Bhawna)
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
RUN_NAME = 'v1-raw'      # shows up in the output file name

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

# ===== BEGIN part3a_bhawna - owner: Bhawna - data exploration =====
# TODO(Bhawna): paste the code from snippets/part3a_bhawna.py here
# ===== END part3a_bhawna =====

# ===== BEGIN part2_varun - owner: Varun - metric + validation split + checks =====
# TODO(Varun): paste the code from snippets/part2_varun.py here
# ===== END part2_varun =====

# ===== BEGIN part1_lakshay - owner: Lakshay - identity_scores and rank_top5/predict =====
# TODO(Lakshay): paste the code from snippets/part1_lakshay.py here
# ===== END part1_lakshay =====

# ===== BEGIN part2b_varun - owner: Varun - max-vs-mean2 experiment =====
# TODO(Varun): paste the code from snippets/part2b_varun.py here
# ===== END part2b_varun =====

# ===== BEGIN part4_himanshu - owner: Himanshu - tau tuning + extremes of tau =====
# --- predict wrapper (Himanshu) ---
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
res_val = identity_scores(gal, val)                  # similarities computed once, reused for every tau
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
res_val = identity_scores(gal, val)
truth_l = val['truth'].tolist()
print('tau=-1 (never new):', round(map5(rank_top5(res_val, len(val), -1.0), truth_l), 4))
print('tau=9  (always new first):', round(map5(rank_top5(res_val, len(val), 9.0), truth_l), 4))
print('tuned:', round(map5(rank_top5(res_val, len(val), best_tau), truth_l), 4), best_tau)

# --- error analysis ---
vp, vs = predict(gal, val, best_tau, with_scores=True)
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
# ===== END part4_himanshu =====

# ===== BEGIN part3b_bhawna - owner: Bhawna - error analysis, final fit, submission file =====
# TODO(Bhawna): paste the code from snippets/part3b_bhawna.py here
# ===== END part3b_bhawna =====
