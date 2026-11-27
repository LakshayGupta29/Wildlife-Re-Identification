"""Wildlife Re-ID, Version 2c (tuned whitening strength). Team: Spot On.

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
WHITEN_REG = 0.03         # added to every PCA variance (relative to the mean variance) before dividing; v2c: 0.8151 vs 0.8124 at 0.01
CENTROID_W = 0.5         # weight of the identity-centroid similarity in the identity score (0 = plain max, v2a)
RUN_NAME = 'v3h-tuned'     # shows up in the output file name
# --- v3a: SIFT matching on the provided keypoints (classical ratio test + RANSAC, no learned features) ---
SIFT_K = 20              # candidate identities per query that get SIFT-checked (the best K by the global score)
SIFT_M = 3               # images per candidate identity that are matched against the query (the M most similar by global score)
SIFT_RATIO = 0.8         # Lowe ratio test: best match must be this much closer than the second best
SIFT_RANSAC_PX = 8.0     # RANSAC inlier distance in pixels
SIFT_THR, SIFT_BETA = 3, 0.2   # bonus = BETA * min(max(inliers - THR, 0), 30) / 30 ; both are re-tuned on validation below
# --- v3e: raw match bonus = good SIFT matches (ratio test + mutual check) counted BEFORE RANSAC; across viewpoints the
#     head, legs and surroundings move differently, so RANSAC throws these matches away although they still carry identity ---
RAW_THR, RAW_CAP = 5, 20                    # bonus = RAW_W * min(max(good matches - RAW_THR, 0), RAW_CAP) / RAW_CAP
RAW_WEIGHTS = [0.0, 0.03, 0.06, 0.1]        # tried on validation below (0 = plain v3b)
PCA_FIT = 'all'          # PCA is fitted on train and test descriptors together (as in v2c); no labels are used
# PCA_DIM: how many PCA directions are kept (the descriptor has 2152 numbers; 2000 keeps more than 99% of the variance).
# WHITEN_REG: small number added to every direction's variance before dividing, so tiny directions are not blown up.
# Both are used only in the whitening block below; the 'config:' line at the end of the file prints them.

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
TRAIN_ROWS = np.array([row_of[str(i)] for i in train['id']])   # rows of the training images in the feature file

def whiten(feat, n_components, reg, seed=0):
    """PCA whitening, one small step per line"""
    from sklearn.decomposition import PCA
    # step 1: learn the PCA directions from the descriptors (no labels are used)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(feat[TRAIN_ROWS] if PCA_FIT == 'train' else feat)    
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

def explore(train, test):
    """summary of the data, one small step at a time"""
    # step 1: images and identities per species in train
    summary = train.groupby('species').agg(images=('id', 'size'), identities=('identity', 'nunique'))
    # step 2: images per species in test
    summary['test images'] = test['species'].value_counts()
    # step 3: how many images each identity has, and how many identities have only one image
    per_id = train.groupby('identity').size()
    only_one = per_id[per_id == 1].index
    single = train[train['identity'].isin(only_one)]
    summary['single-image identities'] = single.groupby('species')['identity'].nunique()
    summary = summary.fillna(0).astype(int)
    print(summary)
    print('images per identity: min', per_id.min(), 'median', per_id.median(), 'max', per_id.max())
    # step 4: how common each viewpoint is
    viewpoints = train['viewpoint'].fillna('missing')
    shares = viewpoints.value_counts(normalize=True).round(3)
    print('viewpoint shares:'); print(shares.head(6).to_string())
    # step 5: histogram of images per identity
    per_id.hist(bins=40); plt.xlabel('train images per identity'); plt.ylabel('identities'); plt.show()
    return per_id
per_id = explore(train, test)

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
        if CENTROID_W:
            # centroid of an identity = its gallery descriptors added up and scaled to length 1; compare the query with it too
            G = Xg_all[gi][order]
            centroids = np.add.reduceat(G, start, axis=0)
            centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
            sim_centroid = Xq_all[qi] @ centroids.T
            best = best + CENTROID_W * (sim_centroid - best)  # blend: max similarity moves towards the centroid similarity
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

# --- [Bhawna] loader for the provided SIFT keypoints ---
def scan_sift(data_dir):
    """returns two dicts: image id -> descriptors (n x 128, uint8) and image id -> keypoint positions (n x 2)"""
    desc, xy = {}, {}
    # case 1: bundle files with arrays desc, xy, off (start of every image) and ids
    for path in sorted(glob.glob(f'{data_dir}/**/sift*.npz', recursive=True)):
        if not os.path.isfile(path): continue   # on Kaggle, sift_features_*.npz are folders of per-image files (case 2 below)
        z = np.load(path, allow_pickle=True)
        if not {'desc', 'xy', 'off', 'ids'} <= set(z.files): continue
        d, p, off, names = z['desc'], z['xy'], z['off'], z['ids']
        for i, name in enumerate(names):
            desc[str(name)] = d[off[i]:off[i + 1]]; xy[str(name)] = p[off[i]:off[i + 1]]
    # case 2: one small file per image, <id>_desc.npy and <id>_xy.npy
    for path in glob.glob(f'{data_dir}/**/*_desc.npy', recursive=True):
        name = os.path.basename(path)[:-len('_desc.npy')]
        desc[name] = np.load(path); xy[name] = np.load(path.replace('_desc.npy', '_xy.npy'))
    return desc, xy

def load_sift(data_dir):
    desc, xy = scan_sift(data_dir)
    if not desc:   # on Kaggle the sift_features_* folders sit next to the data folder, one level up
        desc, xy = scan_sift(os.path.dirname(os.path.abspath(data_dir)))
    return desc, xy

SIFT_DESC, SIFT_XY = load_sift(DATA_DIR)
n_have = sum(str(i) in SIFT_DESC for i in list(train['id']) + list(test['id']))
print('SIFT loaded for', n_have, 'of', len(train) + len(test), 'images | median keypoints per image:',
      int(np.median([len(v) for v in SIFT_DESC.values()])) if SIFT_DESC else 0)

# --- [Varun] match two images: ratio test + mutual check + RANSAC ---
import cv2
SIFT_CACHE = {}
RAW_CACHE = {}   # v3e: good matches before RANSAC, filled by match_pair
def match_pair(q_id, g_id):
    """number of RANSAC-consistent keypoint matches between two images (0 if something is missing)"""
    key = (q_id, g_id)
    if key in SIFT_CACHE: return SIFT_CACHE[key]
    inliers = 0
    dq, dg = SIFT_DESC.get(q_id), SIFT_DESC.get(g_id)
    if dq is not None and dg is not None and len(dq) >= 5 and len(dg) >= 5:
        # step 1: scale every descriptor to length 1, so a dot product is a cosine
        a = dq.astype(np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        b = dg.astype(np.float32); b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
        sim = a @ b.T                                         # query keypoints x gallery keypoints
        # step 2: for every query keypoint, its two most similar gallery keypoints
        two = np.argpartition(-sim, 1, axis=1)[:, :2]
        s2 = np.take_along_axis(sim, two, 1)
        o = np.argsort(-s2, 1); s2 = np.take_along_axis(s2, o, 1); two = np.take_along_axis(two, o, 1)
        # step 3: ratio test on the distances (distance between unit vectors = sqrt(2 - 2 cos))
        d1 = np.sqrt(np.maximum(2 - 2 * s2[:, 0], 0)); d2 = np.sqrt(np.maximum(2 - 2 * s2[:, 1], 0))
        ratio_ok = d1 < SIFT_RATIO * d2
        # step 4: mutual check: the gallery keypoint must also prefer this query keypoint
        mutual = sim.argmax(0)[two[:, 0]] == np.arange(len(a))
        keep = np.where(ratio_ok & mutual)[0]
        RAW_CACHE[key] = len(keep)                                # v3e: count of good matches, kept for the raw match bonus
        # step 5: RANSAC: how many of the matches agree on one shift/rotation/scale between the two images
        if len(keep) >= 4:
            p = SIFT_XY[q_id][keep].astype(np.float32); r = SIFT_XY[g_id][two[keep, 0]].astype(np.float32)
            _, mask = cv2.estimateAffinePartial2D(p, r, method=cv2.RANSAC, ransacReprojThreshold=SIFT_RANSAC_PX, maxIters=500)
            inliers = int(mask.sum()) if mask is not None else 0
    SIFT_CACHE[key] = inliers
    RAW_CACHE.setdefault(key, 0)
    return inliers

# --- [Lakshay] which pairs get matched for one query ---
def pick_pairs(best_row, sim_row, start, ends, k, m):
    """best_row: score of every identity; sim_row: cosine to every gallery image (grouped by identity).
    returns [(identity column, [gallery columns of its m most similar images])] for the k best identities"""
    pairs = []
    for j in np.argsort(-best_row)[:k]:
        block = sim_row[start[j]:ends[j]]
        pairs.append((j, [start[j] + c for c in np.argsort(-block)[:m]]))
    return pairs

def bonus_form(inl, thr):
    """0 up to thr inliers, then grows linearly and stops growing at thr + 30"""
    return np.minimum(np.maximum(inl - thr, 0), 30) / 30

def with_bonus(res, inl, beta, thr):
    """same structure as res, with beta * bonus added to the score of every checked identity"""
    return {sp: (qi, uniq, best + beta * bonus_form(inl[sp], thr)) for sp, (qi, uniq, best) in res.items()}

# [Himanshu] v3a: wrote sift_inliers, tuned the bonus on validation, and re-did the final fit with the bonus
# --- [Himanshu] inlier matrix for all queries, bonus, and tuning ---
def sift_inliers(gal, query, res, k=None, m=None):
    """for every species: matrix (queries x identities) with the best inlier count among the checked images (0 = not checked)"""
    k = SIFT_K if k is None else k; m = SIFT_M if m is None else m
    out = {}
    for sp, (qi, uniq, best) in res.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True); ends = np.append(start[1:], len(labs_s))
        g_ids = gal['id'].astype(str).to_numpy()[gi][order]
        q_ids = query['id'].astype(str).to_numpy()[qi]
        sim = X(query.iloc[qi]) @ X(gal.iloc[gi[order]]).T
        inl = np.zeros(best.shape, dtype=np.float32)
        for a in range(len(qi)):
            for j, cols in pick_pairs(best[a], sim[a], start, ends, k, m):
                inl[a, j] = max(match_pair(q_ids[a], g_ids[c]) for c in cols)
        out[sp] = inl
    return out

# [Himanshu] v3e: raw match matrix, same pairs as sift_inliers (read from the cache filled there)
def raw_matches(gal, query, res, k=None, m=None):
    """for every species: matrix (queries x identities) with the most good matches (before RANSAC) among the checked images"""
    k = SIFT_K if k is None else k; m = SIFT_M if m is None else m
    out = {}
    for sp, (qi, uniq, best) in res.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True); ends = np.append(start[1:], len(labs_s))
        g_ids = gal['id'].astype(str).to_numpy()[gi][order]
        q_ids = query['id'].astype(str).to_numpy()[qi]
        sim = X(query.iloc[qi]) @ X(gal.iloc[gi[order]]).T
        raw = np.zeros(best.shape, dtype=np.float32)
        for a in range(len(qi)):
            for j, cols in pick_pairs(best[a], sim[a], start, ends, k, m):
                for c in cols:
                    key = (q_ids[a], g_ids[c])
                    if key not in RAW_CACHE: match_pair(*key)
                    raw[a, j] = max(raw[a, j], RAW_CACHE[key])
        out[sp] = raw
    return out

def with_raw(res, raw, w):
    """same structure as res, with w * raw match bonus added to the score of every checked identity"""
    return {sp: (qi, uniq, best + w * np.minimum(np.maximum(raw[sp] - RAW_THR, 0), RAW_CAP) / RAW_CAP) for sp, (qi, uniq, best) in res.items()}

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
def map5_for_species(rs, v, sp, t):
    """validation MAP@5 for the queries of one species, if new_individual gets the score t for that species"""
    # step 1: which validation queries belong to this species, and what their true answers are
    rows_of_species = np.where(v['species'].to_numpy() == sp)[0]
    truths = [v['truth'].iloc[i] for i in rows_of_species]
    # step 2: tau is t for this species and 0 for the other one (the other species is ignored here anyway)
    tau_for_species = {s: (t if s == sp else 0.0) for s in rs}
    # step 3: top-5 predictions for all queries, then keep only the ones of this species
    all_preds = rank_top5(rs, len(v), tau_for_species)
    preds = [all_preds[i] for i in rows_of_species]
    # step 4: score them
    return map5(preds, truths)

def tune_tau(splits, res_all, taus, plot=True):
    """pick tau per species: the tau with the best validation MAP@5 pooled over all splits"""
    best, rows = {}, []
    for sp in sorted(train['species'].unique()):
        total = np.zeros(len(taus))      # sum of (MAP@5 x number of queries) for every tau
        n_queries = 0
        for (g, v), rs in zip(splits, res_all):
            n_split = int((v['species'] == sp).sum())
            for a, t in enumerate(taus):
                score = map5_for_species(rs, v, sp, t)
                total[a] += score * n_split
            n_queries += n_split
        curve = total / n_queries        # average MAP@5 for every tau
        j = curve.argmax()               # index of the best tau
        best[sp] = float(taus[j])
        if j == 0 or j == len(taus) - 1:
            print('WARNING: best tau for', sp, 'is at the edge of the grid')
        rows.append((sp, n_queries, curve[0], curve[j], taus[j]))
        if plot: plt.plot(taus, curve, label=sp)
    if plot:
        plt.xlabel('tau (score given to new_individual)'); plt.ylabel('val MAP@5 (4 splits)'); plt.legend(); plt.show()
    table = pd.DataFrame(rows, columns=['species', 'n_val (4 splits)', 'MAP@5 tau=0', 'MAP@5 tuned', 'best tau'])
    return best, table

taus = np.round(np.arange(0.0, 1.0001, 0.01), 2)        # whitened similarities are small (best tau ~0.1), so a fine grid
splits = [make_split(train, seed=sd) for sd in range(4)]
res_all = [identity_scores(g, v, 'max') for g, v in splits]   # similarities computed once, reused for every tau
best_tau, tau_table = tune_tau(splits, res_all, taus)
print(tau_table)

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

def score_features(F, taus=np.round(np.arange(0.0, 1.0001, 0.02), 2), agg = 'max'):
    """tuned validation MAP@5 for any feature matrix F, always scored the same way"""
    global feat
    old_feat = feat
    feat = F                                              # step 1: use F as the features for a moment
    try:
        res = [identity_scores(g, v, agg) for g, v in splits]       # step 2: similarities on every validation split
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

# --- effect of the centroid weight (0 = v2a) on the whitened features ---
w_rows = []
for w in [0.0, 0.3, 0.5, 0.7]:
    CENTROID_W_BACKUP, CENTROID_W = CENTROID_W, w
    sc, tb = score_features(F_white)
    CENTROID_W = CENTROID_W_BACKUP
    w_rows.append((w, sc, tb))
print(pd.DataFrame(w_rows, columns=['CENTROID_W', 'validation MAP@5 (tuned)', 'best taus']))

# --- effect of the whitening strength WHITEN_REG (CENTROID_W as set in the config) ---
reg_rows = []
for r in [0.003, 0.01, 0.03, 0.1]:
    whitened_r, _ = whiten(feat_raw, PCA_DIM, r, SEED)
    sc, tb = score_features(l2norm(whitened_r))
    reg_rows.append((r, sc, tb))
print(pd.DataFrame(reg_rows, columns=['WHITEN_REG', 'validation MAP@5 (tuned)', 'best taus']))

# --- effect of how the images of one identity are combined (CENTROID_W as set in the config) ---
agg_rows = []
for a in ['max', 'mean2']:
    sc, tb = score_features(F_white, agg=a)
    agg_rows.append((a, sc, tb))
print(pd.DataFrame(agg_rows, columns=['agg', 'validation MAP@5 (tuned)', 'best taus']))

# --- finer look at the centroid weight around 0.5 ---
w2_rows = []
for w in [0.40, 0.45, 0.50, 0.55, 0.60]:
    CENTROID_W_BACKUP, CENTROID_W = CENTROID_W, w
    sc, tb = score_features(F_white)
    CENTROID_W = CENTROID_W_BACKUP
    w2_rows.append((w, sc, tb))
print(pd.DataFrame(w2_rows, columns=['CENTROID_W', 'validation MAP@5 (tuned)', 'best taus']))

# --- feature analysis: how many PCA directions are needed, and how the score depends on it ---
from sklearn.decomposition import PCA
def pca_variance_report(raw, thresholds=(0.90, 0.95, 0.99)):
    # step 1: fit PCA with all directions and take the share of variance of each direction
    pca_all = PCA(random_state=SEED)
    pca_all.fit(raw)
    share = pca_all.explained_variance_ratio_
    # step 2: running total: how much variance the first k directions cover together
    cum = np.cumsum(share)
    # step 3: plot the running total
    plt.plot(np.arange(1, len(cum) + 1), cum)
    plt.xlabel('number of PCA directions kept'); plt.ylabel('cumulative variance explained'); plt.show()
    # step 4: how many directions are needed to reach 90%, 95% and 99%
    for q in thresholds:
        k = int(np.searchsorted(cum, q)) + 1
        print(f'{int(q * 100)}% of the variance needs', k, 'directions')
    return cum
cum = pca_variance_report(feat_raw)

def dims_table(dims=(500, 1000, 2000)):
    """validation score when only the first d PCA directions are kept"""
    rows = []
    for d in dims:
        whitened, _ = whiten(feat_raw, d, WHITEN_REG, SEED)    # whiten with d directions
        F = l2norm(whitened)                                   # scale to length 1
        score, best = score_features(F)                        # score it like every other feature set
        rows.append((d, score))
    return pd.DataFrame(rows, columns=['PCA_DIM', 'validation MAP@5 (tuned)'])
print(dims_table())

# --- error analysis ---
vp, vs = predict(gal, val, best_tau, agg='max', with_scores=True)
val['pred'] = vp
def one(p, y):
    for k, lab in enumerate(p, 1):
        if lab == y: return 1.0 / k
    return 0.0
val['ap'] = [one(p, y) for p, y in zip(val['pred'], val['truth'])]
val['kind'] = np.where(val['truth'] == 'new_individual', 'new', 'known')
def group_table(val, key):
    """average MAP@5 and number of queries for every group in key (e.g. every species)"""
    t = val.groupby(key)['ap'].agg(['mean', 'size'])
    return t.sort_values('size', ascending=False).round(3)

def error_report(val, min_size=20):
    """MAP@5 by species, known/new and viewpoint, and the weakest group (with at least min_size examples) in each"""
    print('overall val MAP@5:', round(val['ap'].mean(), 4))
    groups = [('species', val['species']), ('known / new', val['kind']), ('viewpoint', val['viewpoint'].fillna('missing'))]
    for name, key in groups:
        t = group_table(val, key)
        print(t, '\n')
        big = t[t['size'] >= min_size]            # ignore groups with very few examples, their numbers are noisy
        weakest = big['mean'].idxmin()
        print(f'weakest {name} (at least {min_size} examples):', weakest, round(big['mean'].min(), 3), '\n')
error_report(val)

# ===== v3a: tune the SIFT bonus on the validation splits =====
import time
t0 = time.time()
res_plain = res_all                                    # global-score results of the 4 splits (no SIFT)
inl_all = [sift_inliers(g, v, r) for (g, v), r in zip(splits, res_plain)]
print('SIFT inliers computed for 4 validation splits in', round(time.time() - t0), 's | pairs matched:', len(SIFT_CACHE))

def pooled_score(res_list, taus_grid):
    best, table = tune_tau(splits, res_list, taus_grid, plot=False)
    w = table['MAP@5 tuned'] * table['n_val (4 splits)']
    return float(w.sum() / table['n_val (4 splits)'].sum()), best

coarse = np.round(np.arange(0.0, 1.5001, 0.03), 2)
base_score, _ = pooled_score(res_plain, coarse)
print('no SIFT bonus (v2c-like, PCA on train and test descriptors):', round(base_score, 4))
grid_rows = []
for thr in [2, 3, 4]:
    for beta in [0.1, 0.2, 0.3, 0.4]:
        sc, bt = pooled_score([with_bonus(r, i, beta, thr) for r, i in zip(res_plain, inl_all)], coarse)
        grid_rows.append((thr, beta, round(sc, 4)))
grid = pd.DataFrame(grid_rows, columns=['THR', 'BETA', 'val MAP@5'])
print(grid.pivot(index='THR', columns='BETA', values='val MAP@5'))
top = grid.sort_values('val MAP@5', ascending=False).iloc[0]
SIFT_THR, SIFT_BETA = int(top['THR']), float(top['BETA'])
print('chosen SIFT_THR, SIFT_BETA =', SIFT_THR, SIFT_BETA)

res_sift = [with_bonus(r, i, SIFT_BETA, SIFT_THR) for r, i in zip(res_plain, inl_all)]
taus3 = np.round(np.arange(0.0, 1.5001, 0.01), 2)
best_tau3, tau_table3 = tune_tau(splits, res_sift, taus3)
print(tau_table3)

# --- error analysis with the SIFT bonus (split 0) ---
res_v0 = res_sift[0]
vp3 = rank_top5(res_v0, len(val), best_tau3)
val['pred'] = vp3
val['ap'] = [one(p, y) for p, y in zip(val['pred'], val['truth'])]
error_report(val)

# ===== v3b: add an MLP embedding score to the v3a score =====
# One small fully connected network per species (scikit-learn MLPClassifier, trained from scratch on the whitened descriptors of the gallery,
# identities as classes). Its hidden layer is used as a second descriptor: images of the same animal should get similar hidden activations.
# The hidden-layer similarity is scored like the global score (best image blended with the identity centroid) and added with a weight.
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
MLP_HIDDEN = 256         # hidden units
MLP_ALPHA = 1e-2         # L2 penalty
MLP_ITERS = 150          # training epochs
MLP_DIMS = 500           # the first 500 whitened directions are the network input
MLP_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.5]   # weights tried for the MLP score (0 = plain v3a)

def mlp_scores(gal, query):
    """per species: (queries x identities) score from the hidden layer of an MLP trained on the gallery"""
    out = {}
    Xg_all, Xq_all = X(gal)[:, :MLP_DIMS], X(query)[:, :MLP_DIMS]
    for sp in query['species'].unique():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        qi = np.where(query['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        G, Q = Xg_all[gi], Xq_all[qi]
        net = MLPClassifier(hidden_layer_sizes=(MLP_HIDDEN,), alpha=MLP_ALPHA, max_iter=MLP_ITERS, random_state=SEED).fit(G, labs)
        hidden = lambda Z: l2norm(np.maximum(Z @ net.coefs_[0] + net.intercepts_[0], 0))   # ReLU hidden layer, scaled to length 1
        hg, hq = hidden(G), hidden(Q)
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True)
        best = np.maximum.reduceat((hq @ hg.T)[:, order], start, axis=1)
        centroids = l2norm(np.add.reduceat(hg[order], start, axis=0))
        out[sp] = best + CENTROID_W * (hq @ centroids.T - best)
    return out

def with_mlp(res, mlp, w):
    """same structure as res, with w * MLP score added to the score of every identity"""
    return {sp: (qi, uniq, best + w * mlp[sp]) for sp, (qi, uniq, best) in res.items()}

t0 = time.time()
mlp_val = [mlp_scores(g, v) for g, v in splits]
print('MLP scores for the 4 validation splits in', round(time.time() - t0), 's')
tau_grid_mlp = np.round(np.arange(0.0, 1.5001, 0.02), 2)
rows = []
for w in MLP_WEIGHTS:
    sc, bt = pooled_score([with_mlp(r, m, w) for r, m in zip(res_sift, mlp_val)], tau_grid_mlp)
    rows.append((w, round(sc, 4), bt))
mlp_table = pd.DataFrame(rows, columns=['MLP weight', 'val MAP@5', 'tau per species'])
print(mlp_table)
MLP_W = float(mlp_table.sort_values('val MAP@5', ascending=False, kind='stable').iloc[0]['MLP weight'])
print('chosen MLP weight:', MLP_W)
res_mlp = [with_mlp(r, m, MLP_W) for r, m in zip(res_sift, mlp_val)]
# --- [Himanshu] v3e: raw match bonus, weight tuned on the same validation splits ---
raw_val = [raw_matches(g, v, r) for (g, v), r in zip(splits, res_plain)]
rows = []
for w in RAW_WEIGHTS:
    sc, bt = pooled_score([with_raw(r, rw, w) for r, rw in zip(res_mlp, raw_val)], tau_grid_mlp)
    rows.append((w, round(sc, 4), bt))
raw_table = pd.DataFrame(rows, columns=['raw match weight', 'val MAP@5', 'tau per species'])
print(raw_table)
RAW_W = float(raw_table.sort_values('val MAP@5', ascending=False, kind='stable').iloc[0]['raw match weight'])
print('chosen raw match weight:', RAW_W)
res_final = [with_raw(r, rw, RAW_W) for r, rw in zip(res_mlp, raw_val)]
taus4 = np.round(np.arange(0.0, 1.5001, 0.01), 2)
best_tau4, tau_table4 = tune_tau(splits, res_final, taus4)
print(tau_table4)

# ===== final fit and submission file =====
# --- final fit on all training data and submission file ---
res_test = identity_scores(train, test, 'max')
t0 = time.time()
inl_test = sift_inliers(train, test, res_test)
print('SIFT inliers for the test queries in', round(time.time() - t0), 's')
raw_test = raw_matches(train, test, res_test)
mlp_test = mlp_scores(train, test)
print('MLP scores for the test queries done in', round(time.time() - t0), 's')
test_pred = rank_top5(with_raw(with_mlp(with_bonus(res_test, inl_test, SIFT_BETA, SIFT_THR), mlp_test, MLP_W), raw_test, RAW_W), len(test), best_tau4)
sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
# format checks from the problem statement
assert len(sub) == len(test) and sub['id'].is_unique
assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
print('share of test rows with new_individual ranked first:', round(float(np.mean([p[0] == 'new_individual' for p in test_pred])), 3))
out = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else 'submission.csv'
print('config:', RUN_NAME, FEATURE_MODE, (PCA_DIM, WHITEN_REG), 'PCA_FIT', PCA_FIT, 'SIFT', (SIFT_K, SIFT_M, SIFT_THR, SIFT_BETA), 'MLP', (MLP_HIDDEN, MLP_ALPHA, MLP_ITERS, MLP_DIMS, MLP_W), 'RAW', (RAW_THR, RAW_CAP, RAW_W))
sub.to_csv(out, index=False); print('wrote', out, sub.shape); print(sub.head())

# ===== v3f/v3h: LambdaRank stacker over all signals (raw match, pseudo-new animals), tuned and bagged in v3h =====
# [Himanshu] v3f: a LightGBM LambdaRank model orders, for every query, its 20 best candidate animals plus a new_individual candidate.
# It is trained on three matched validation splits (built to resemble the test), checked with identity-disjoint cross-validation,
# and only used for the submission if it beats the plain score on that check; otherwise the v3e predictions above are kept.
import lightgbm as lgb
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.model_selection import GroupKFold
STACK_SEEDS = [0, 1, 2]     # matched validation splits used as training data for the ranker
STACK_NC = 20               # candidate animals per query (plus new_individual)
STACK_RAW_W = 0.06          # raw match bonus inside the base score (value chosen on all three matched splits in local tests)
DECOY_CUT = 0.9             # cosine-distance cut for grouping confidently-new queries into pseudo-new animals

def matched_split(seed, new_frac=0.15, hold=0.15, link=0.5, single_share=0.5):
    """new animals: all their images. Known animals: a share `hold` of images held out, either whole near-duplicate groups or single images"""
    r = np.random.default_rng(seed); vi, vl = [], []
    for sp, g in train.groupby('species'):
        idents = np.array(g['identity'].unique(), dtype=object); r.shuffle(idents); nn = int(round(new_frac * len(idents)))
        for k, ident in enumerate(idents):
            rows = g.index[g['identity'] == ident].to_numpy()
            if k < nn: vi += list(rows); vl += ['new_individual'] * len(rows); continue
            if len(rows) < 2: continue
            target = hold * len(rows); held = []
            if r.random() < single_share:
                h = min(len(rows) - 1, max(1, int(round(target)))); held = list(r.choice(rows, h, replace=False))
            else:
                Z = X(train.loc[rows]); nc, lab = connected_components(csr_matrix((Z @ Z.T) > link), directed=False)
                if nc < 2: continue
                for c in r.permutation(nc)[:-1]:
                    if len(held) >= target: break
                    held += list(rows[lab == c])
            vi += held; vl += [ident] * len(held)
    v = train.loc[vi].copy(); v['truth'] = vl
    return train.drop(index=vi).reset_index(drop=True), v.reset_index(drop=True)

# per-image descriptor quality: original norm, PCA reconstruction error, keypoint count
_rawn = np.linalg.norm(feat_raw, axis=1); _rn = feat_raw / (_rawn[:, None] + 1e-12)
_p256 = PCA(256, random_state=SEED).fit(_rn); _recon = np.linalg.norm(_rn - _p256.inverse_transform(_p256.transform(_rn)), axis=1)
def _row(i): return row_of[str(i)]

def all_scores(gal, query):
    """the v3e score pieces for one gallery/query pair"""
    res = identity_scores(gal, query, 'max'); inl = sift_inliers(gal, query, res); raw = raw_matches(gal, query, res); mlp = mlp_scores(gal, query)
    score = with_raw(with_mlp(with_bonus(res, inl, SIFT_BETA, SIFT_THR), mlp, MLP_W), raw, STACK_RAW_W)
    return score, res, inl, raw, mlp

def decoy_support(Xq, top, tau_sp):
    """pseudo-new animals: confidently-new queries grouped into clusters of 2+; per query, how far the best such animal beats its best known animal"""
    conf = np.where(top < tau_sp)[0]; out = np.zeros(len(top))
    if len(conf) < 3: return out
    lab = fcluster(linkage(Xq[conf], 'average', metric='cosine'), t=DECOY_CUT, criterion='distance')
    multi = np.bincount(lab)[lab] >= 2
    if not multi.any(): return out
    S = Xq @ Xq[conf].T; S[conf, np.arange(len(conf))] = -9          # a query never supports itself
    dec = np.where(multi[None], S, -9).max(1)
    return np.maximum(dec - top, 0)

def stack_rows(gal, query, score, res, inl, raw, mlp, tau, truth=None, qid0=0):
    """one row per (query, candidate) and one new_individual row per query"""
    rows = []; Xg_all = X(gal); qcount = qid0
    for sp, (qi, uniq, b) in score.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]; labs = gal['identity'].to_numpy()[gi]; order = np.argsort(labs, kind='stable')
        _, start = np.unique(labs[order], return_index=True); ends = np.append(start[1:], len(labs))
        Xg = Xg_all[gi][order]; Xgr = _rn[[_row(i) for i in gal['id'].to_numpy()[gi][order]]]; gview = gal['viewpoint'].fillna('missing').to_numpy()[gi][order]
        Xq = X(query.iloc[qi]); Xqr = _rn[[_row(i) for i in query['id'].to_numpy()[qi]]]; qview = query['viewpoint'].fillna('missing').to_numpy()[qi]
        S = Xq @ Xg.T; srt = [np.sort(S[:, s0:e0], 1)[:, ::-1] for s0, e0 in zip(start, ends)]
        st = {n: np.stack([x[:, :kk].mean(1) for x in srt], 1) for n, kk in [('max', 1), ('top2', 2), ('top3', 3), ('top5', 5)]}
        st['gap'] = np.stack([x[:, 0] - (x[:, 1] if x.shape[1] > 1 else x[:, 0] - 0.2) for x in srt], 1)
        cen = np.add.reduceat(Xg, start, 0); cen /= np.linalg.norm(cen, axis=1, keepdims=True); st['cen'] = Xq @ cen.T
        st['rawcos'] = np.maximum.reduceat(Xqr @ Xgr.T, start, axis=1); st['glob'] = res[sp][2]
        nimg = np.diff(np.append(start, len(labs))); views = [set(gview[s0:e0]) for s0, e0 in zip(start, ends)]
        rank = lambda a: np.argsort(np.argsort(-a, 1), 1); Rv, Rg, Rm = rank(b), rank(st['glob']), rank(mlp[sp])
        dens = np.sort(S, 1)[:, -10:].mean(1); top = b.max(1); dec = decoy_support(Xq, top, tau[sp])
        tr = None if truth is None else truth[qi]; qids = query['id'].to_numpy()[qi]
        for a in range(len(qi)):
            o = np.sort(b[a])[::-1]; r_ = _row(qids[a])
            q = dict(qid=qcount, qrow=qi[a], sp=int(sp == 'leopard'), q_top1=o[0], q_mar=o[0] - o[1], q_glob1=st['glob'][a].max(), q_dens=dens[a], q_mlp1=mlp[sp][a].max(),
                     q_inl1=inl[sp][a].max(), q_raw1=raw[sp][a].max(), q_recon=_recon[r_], q_norm=_rawn[r_], q_nkp=len(SIFT_XY.get(str(qids[a]), [])), q_decoy=dec[a])
            for c in np.argsort(-b[a])[:STACK_NC]:
                rows.append(dict(q, is_new=0, cand=uniq[c], lab=int(tr is not None and uniq[c] == tr[a]), v3b=b[a, c], rel=b[a, c] - o[0], rank_v3b=Rv[a, c], rank_glob=Rg[a, c],
                                 **{f'c_{n}': st[n][a, c] for n in ['max', 'top2', 'top3', 'top5', 'cen', 'rawcos', 'gap', 'glob']},
                                 nimg=np.log(nimg[c]), nview=len(views[c]), sameview=int(qview[a] in views[c]), mlp=mlp[sp][a, c], rank_mlp=Rm[a, c], inl=inl[sp][a, c], raw=raw[sp][a, c]))
            rows.append(dict(q, is_new=1, cand='new_individual', lab=int(tr is not None and tr[a] == 'new_individual')))
            qcount += 1
    return pd.DataFrame(rows), qcount

STACK_FEATS = ['is_new', 'v3b', 'rel', 'rank_v3b', 'rank_glob', 'c_max', 'c_top2', 'c_top3', 'c_top5', 'c_cen', 'c_rawcos', 'c_gap', 'c_glob', 'nimg', 'nview', 'sameview',
               'mlp', 'rank_mlp', 'inl', 'raw', 'sp', 'q_top1', 'q_mar', 'q_glob1', 'q_dens', 'q_mlp1', 'q_inl1', 'q_raw1', 'q_recon', 'q_norm', 'q_nkp', 'q_decoy']
# >>> LAKSHAY v3h part 1/1: tuned ranker (7 leaves) and 5-seed rank averaging -- Lakshay adds 13 line(s) here
def map_from(T, col):
    s = []
    for _, d in T.groupby('qid', sort=False):
        lab = d.sort_values(col, ascending=False, kind='stable').head(5)['lab'].to_numpy(); h = np.where(lab == 1)[0]; s.append(1 / (h[0] + 1) if len(h) else 0)
    return float(np.mean(s))

# --- [Himanshu] v3f: training data from three matched splits ---
t0 = time.time(); stack_splits = [matched_split(s) for s in STACK_SEEDS]; stack_parts = []
for g_, v_ in stack_splits:
    stack_parts.append(all_scores(g_, v_)); print('matched split scored in', round(time.time() - t0), 's | queries', len(v_), '| new share', round(float((v_.truth == 'new_individual').mean()), 3))
stack_tau, _ = tune_tau(stack_splits, [p[0] for p in stack_parts], taus4, plot=False)
print('tau on the matched splits (base score incl. raw match bonus):', stack_tau)
TS, qc = [], 0
for k, ((g_, v_), p) in enumerate(zip(stack_splits, stack_parts)):
    T_, qc = stack_rows(g_, v_, *p, stack_tau, truth=v_['truth'].to_numpy(), qid0=qc); T_['split'] = k; T_['group'] = v_['identity'].to_numpy()[T_['qrow'].to_numpy()]; TS.append(T_)
TS = pd.concat(TS, ignore_index=True); print('ranker training rows', len(TS), '| queries', TS.qid.nunique())

# --- [Himanshu] v3f: identity-disjoint cross-validation: ranker vs the base score with tau ---
TS['base'] = np.where(TS.is_new == 1, TS.sp.map({0: stack_tau['hyena'], 1: stack_tau['leopard']}), TS.v3b)
TS['pred'] = 0.0; qg = TS.groupby('qid')['group'].first()
for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
    tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
cv_base, cv_stack = map_from(TS, 'base'), map_from(TS, 'pred')
# >>> BHAWNA v3h part 1/1: per-split comparison printout -- Bhawna adds 3 line(s) here
USE_STACK = cv_stack > cv_base
print('use the ranker for the submission:', USE_STACK)

# --- [Himanshu] v3f: final ranker and test predictions ---
if USE_STACK:
    ranker = fit_ranker(TS)
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ranker.models], 0), index=STACK_FEATS); print('ranker feature importance (gain share):', (imp / imp.sum()).sort_values(ascending=False).round(3).head(8).to_dict())
    test_parts = all_scores(train, test); TT, _ = stack_rows(train, test, *test_parts, stack_tau)
    TT['pred'] = ranker.predict(TT[STACK_FEATS], TT['qid'])
    top5 = TT.sort_values(['qid', 'pred'], ascending=[True, False], kind='stable').groupby('qid').head(5)
    lists = top5.groupby('qid').agg(qrow=('qrow', 'first'), cands=('cand', list))
    stack_pred = [None] * len(test)
    for qrow, cands in zip(lists['qrow'], lists['cands']): stack_pred[qrow] = cands
    assert all(p is not None for p in stack_pred)
    test_pred = stack_pred
    sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
    assert len(sub) == len(test) and sub['id'].is_unique
    assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
    print('v3h: share of test rows with new_individual ranked first:', round(float(np.mean([p[0] == 'new_individual' for p in test_pred])), 3))
    sub.to_csv(out, index=False); print('v3h wrote', out, sub.shape); print(sub.head())
else:
    print('v3h: ranker did not beat the base score on cross-validation, the v3e submission written above is kept')
"""Wildlife Re-ID, Version 2c (tuned whitening strength). Team: Spot On.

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
WHITEN_REG = 0.03         # added to every PCA variance (relative to the mean variance) before dividing; v2c: 0.8151 vs 0.8124 at 0.01
CENTROID_W = 0.5         # weight of the identity-centroid similarity in the identity score (0 = plain max, v2a)
RUN_NAME = 'v3h-tuned'     # shows up in the output file name
# --- v3a: SIFT matching on the provided keypoints (classical ratio test + RANSAC, no learned features) ---
SIFT_K = 20              # candidate identities per query that get SIFT-checked (the best K by the global score)
SIFT_M = 3               # images per candidate identity that are matched against the query (the M most similar by global score)
SIFT_RATIO = 0.8         # Lowe ratio test: best match must be this much closer than the second best
SIFT_RANSAC_PX = 8.0     # RANSAC inlier distance in pixels
SIFT_THR, SIFT_BETA = 3, 0.2   # bonus = BETA * min(max(inliers - THR, 0), 30) / 30 ; both are re-tuned on validation below
# --- v3e: raw match bonus = good SIFT matches (ratio test + mutual check) counted BEFORE RANSAC; across viewpoints the
#     head, legs and surroundings move differently, so RANSAC throws these matches away although they still carry identity ---
RAW_THR, RAW_CAP = 5, 20                    # bonus = RAW_W * min(max(good matches - RAW_THR, 0), RAW_CAP) / RAW_CAP
RAW_WEIGHTS = [0.0, 0.03, 0.06, 0.1]        # tried on validation below (0 = plain v3b)
PCA_FIT = 'all'          # PCA is fitted on train and test descriptors together (as in v2c); no labels are used
# PCA_DIM: how many PCA directions are kept (the descriptor has 2152 numbers; 2000 keeps more than 99% of the variance).
# WHITEN_REG: small number added to every direction's variance before dividing, so tiny directions are not blown up.
# Both are used only in the whitening block below; the 'config:' line at the end of the file prints them.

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
TRAIN_ROWS = np.array([row_of[str(i)] for i in train['id']])   # rows of the training images in the feature file

def whiten(feat, n_components, reg, seed=0):
    """PCA whitening, one small step per line"""
    from sklearn.decomposition import PCA
    # step 1: learn the PCA directions from the descriptors (no labels are used)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(feat[TRAIN_ROWS] if PCA_FIT == 'train' else feat)    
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

def explore(train, test):
    """summary of the data, one small step at a time"""
    # step 1: images and identities per species in train
    summary = train.groupby('species').agg(images=('id', 'size'), identities=('identity', 'nunique'))
    # step 2: images per species in test
    summary['test images'] = test['species'].value_counts()
    # step 3: how many images each identity has, and how many identities have only one image
    per_id = train.groupby('identity').size()
    only_one = per_id[per_id == 1].index
    single = train[train['identity'].isin(only_one)]
    summary['single-image identities'] = single.groupby('species')['identity'].nunique()
    summary = summary.fillna(0).astype(int)
    print(summary)
    print('images per identity: min', per_id.min(), 'median', per_id.median(), 'max', per_id.max())
    # step 4: how common each viewpoint is
    viewpoints = train['viewpoint'].fillna('missing')
    shares = viewpoints.value_counts(normalize=True).round(3)
    print('viewpoint shares:'); print(shares.head(6).to_string())
    # step 5: histogram of images per identity
    per_id.hist(bins=40); plt.xlabel('train images per identity'); plt.ylabel('identities'); plt.show()
    return per_id
per_id = explore(train, test)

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
        if CENTROID_W:
            # centroid of an identity = its gallery descriptors added up and scaled to length 1; compare the query with it too
            G = Xg_all[gi][order]
            centroids = np.add.reduceat(G, start, axis=0)
            centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
            sim_centroid = Xq_all[qi] @ centroids.T
            best = best + CENTROID_W * (sim_centroid - best)  # blend: max similarity moves towards the centroid similarity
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

# --- [Bhawna] loader for the provided SIFT keypoints ---
def scan_sift(data_dir):
    """returns two dicts: image id -> descriptors (n x 128, uint8) and image id -> keypoint positions (n x 2)"""
    desc, xy = {}, {}
    # case 1: bundle files with arrays desc, xy, off (start of every image) and ids
    for path in sorted(glob.glob(f'{data_dir}/**/sift*.npz', recursive=True)):
        if not os.path.isfile(path): continue   # on Kaggle, sift_features_*.npz are folders of per-image files (case 2 below)
        z = np.load(path, allow_pickle=True)
        if not {'desc', 'xy', 'off', 'ids'} <= set(z.files): continue
        d, p, off, names = z['desc'], z['xy'], z['off'], z['ids']
        for i, name in enumerate(names):
            desc[str(name)] = d[off[i]:off[i + 1]]; xy[str(name)] = p[off[i]:off[i + 1]]
    # case 2: one small file per image, <id>_desc.npy and <id>_xy.npy
    for path in glob.glob(f'{data_dir}/**/*_desc.npy', recursive=True):
        name = os.path.basename(path)[:-len('_desc.npy')]
        desc[name] = np.load(path); xy[name] = np.load(path.replace('_desc.npy', '_xy.npy'))
    return desc, xy

def load_sift(data_dir):
    desc, xy = scan_sift(data_dir)
    if not desc:   # on Kaggle the sift_features_* folders sit next to the data folder, one level up
        desc, xy = scan_sift(os.path.dirname(os.path.abspath(data_dir)))
    return desc, xy

SIFT_DESC, SIFT_XY = load_sift(DATA_DIR)
n_have = sum(str(i) in SIFT_DESC for i in list(train['id']) + list(test['id']))
print('SIFT loaded for', n_have, 'of', len(train) + len(test), 'images | median keypoints per image:',
      int(np.median([len(v) for v in SIFT_DESC.values()])) if SIFT_DESC else 0)

# --- [Varun] match two images: ratio test + mutual check + RANSAC ---
import cv2
SIFT_CACHE = {}
RAW_CACHE = {}   # v3e: good matches before RANSAC, filled by match_pair
def match_pair(q_id, g_id):
    """number of RANSAC-consistent keypoint matches between two images (0 if something is missing)"""
    key = (q_id, g_id)
    if key in SIFT_CACHE: return SIFT_CACHE[key]
    inliers = 0
    dq, dg = SIFT_DESC.get(q_id), SIFT_DESC.get(g_id)
    if dq is not None and dg is not None and len(dq) >= 5 and len(dg) >= 5:
        # step 1: scale every descriptor to length 1, so a dot product is a cosine
        a = dq.astype(np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        b = dg.astype(np.float32); b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
        sim = a @ b.T                                         # query keypoints x gallery keypoints
        # step 2: for every query keypoint, its two most similar gallery keypoints
        two = np.argpartition(-sim, 1, axis=1)[:, :2]
        s2 = np.take_along_axis(sim, two, 1)
        o = np.argsort(-s2, 1); s2 = np.take_along_axis(s2, o, 1); two = np.take_along_axis(two, o, 1)
        # step 3: ratio test on the distances (distance between unit vectors = sqrt(2 - 2 cos))
        d1 = np.sqrt(np.maximum(2 - 2 * s2[:, 0], 0)); d2 = np.sqrt(np.maximum(2 - 2 * s2[:, 1], 0))
        ratio_ok = d1 < SIFT_RATIO * d2
        # step 4: mutual check: the gallery keypoint must also prefer this query keypoint
        mutual = sim.argmax(0)[two[:, 0]] == np.arange(len(a))
        keep = np.where(ratio_ok & mutual)[0]
        RAW_CACHE[key] = len(keep)                                # v3e: count of good matches, kept for the raw match bonus
        # step 5: RANSAC: how many of the matches agree on one shift/rotation/scale between the two images
        if len(keep) >= 4:
            p = SIFT_XY[q_id][keep].astype(np.float32); r = SIFT_XY[g_id][two[keep, 0]].astype(np.float32)
            _, mask = cv2.estimateAffinePartial2D(p, r, method=cv2.RANSAC, ransacReprojThreshold=SIFT_RANSAC_PX, maxIters=500)
            inliers = int(mask.sum()) if mask is not None else 0
    SIFT_CACHE[key] = inliers
    RAW_CACHE.setdefault(key, 0)
    return inliers

# --- [Lakshay] which pairs get matched for one query ---
def pick_pairs(best_row, sim_row, start, ends, k, m):
    """best_row: score of every identity; sim_row: cosine to every gallery image (grouped by identity).
    returns [(identity column, [gallery columns of its m most similar images])] for the k best identities"""
    pairs = []
    for j in np.argsort(-best_row)[:k]:
        block = sim_row[start[j]:ends[j]]
        pairs.append((j, [start[j] + c for c in np.argsort(-block)[:m]]))
    return pairs

def bonus_form(inl, thr):
    """0 up to thr inliers, then grows linearly and stops growing at thr + 30"""
    return np.minimum(np.maximum(inl - thr, 0), 30) / 30

def with_bonus(res, inl, beta, thr):
    """same structure as res, with beta * bonus added to the score of every checked identity"""
    return {sp: (qi, uniq, best + beta * bonus_form(inl[sp], thr)) for sp, (qi, uniq, best) in res.items()}

# [Himanshu] v3a: wrote sift_inliers, tuned the bonus on validation, and re-did the final fit with the bonus
# --- [Himanshu] inlier matrix for all queries, bonus, and tuning ---
def sift_inliers(gal, query, res, k=None, m=None):
    """for every species: matrix (queries x identities) with the best inlier count among the checked images (0 = not checked)"""
    k = SIFT_K if k is None else k; m = SIFT_M if m is None else m
    out = {}
    for sp, (qi, uniq, best) in res.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True); ends = np.append(start[1:], len(labs_s))
        g_ids = gal['id'].astype(str).to_numpy()[gi][order]
        q_ids = query['id'].astype(str).to_numpy()[qi]
        sim = X(query.iloc[qi]) @ X(gal.iloc[gi[order]]).T
        inl = np.zeros(best.shape, dtype=np.float32)
        for a in range(len(qi)):
            for j, cols in pick_pairs(best[a], sim[a], start, ends, k, m):
                inl[a, j] = max(match_pair(q_ids[a], g_ids[c]) for c in cols)
        out[sp] = inl
    return out

# [Himanshu] v3e: raw match matrix, same pairs as sift_inliers (read from the cache filled there)
def raw_matches(gal, query, res, k=None, m=None):
    """for every species: matrix (queries x identities) with the most good matches (before RANSAC) among the checked images"""
    k = SIFT_K if k is None else k; m = SIFT_M if m is None else m
    out = {}
    for sp, (qi, uniq, best) in res.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True); ends = np.append(start[1:], len(labs_s))
        g_ids = gal['id'].astype(str).to_numpy()[gi][order]
        q_ids = query['id'].astype(str).to_numpy()[qi]
        sim = X(query.iloc[qi]) @ X(gal.iloc[gi[order]]).T
        raw = np.zeros(best.shape, dtype=np.float32)
        for a in range(len(qi)):
            for j, cols in pick_pairs(best[a], sim[a], start, ends, k, m):
                for c in cols:
                    key = (q_ids[a], g_ids[c])
                    if key not in RAW_CACHE: match_pair(*key)
                    raw[a, j] = max(raw[a, j], RAW_CACHE[key])
        out[sp] = raw
    return out

def with_raw(res, raw, w):
    """same structure as res, with w * raw match bonus added to the score of every checked identity"""
    return {sp: (qi, uniq, best + w * np.minimum(np.maximum(raw[sp] - RAW_THR, 0), RAW_CAP) / RAW_CAP) for sp, (qi, uniq, best) in res.items()}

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
def map5_for_species(rs, v, sp, t):
    """validation MAP@5 for the queries of one species, if new_individual gets the score t for that species"""
    # step 1: which validation queries belong to this species, and what their true answers are
    rows_of_species = np.where(v['species'].to_numpy() == sp)[0]
    truths = [v['truth'].iloc[i] for i in rows_of_species]
    # step 2: tau is t for this species and 0 for the other one (the other species is ignored here anyway)
    tau_for_species = {s: (t if s == sp else 0.0) for s in rs}
    # step 3: top-5 predictions for all queries, then keep only the ones of this species
    all_preds = rank_top5(rs, len(v), tau_for_species)
    preds = [all_preds[i] for i in rows_of_species]
    # step 4: score them
    return map5(preds, truths)

def tune_tau(splits, res_all, taus, plot=True):
    """pick tau per species: the tau with the best validation MAP@5 pooled over all splits"""
    best, rows = {}, []
    for sp in sorted(train['species'].unique()):
        total = np.zeros(len(taus))      # sum of (MAP@5 x number of queries) for every tau
        n_queries = 0
        for (g, v), rs in zip(splits, res_all):
            n_split = int((v['species'] == sp).sum())
            for a, t in enumerate(taus):
                score = map5_for_species(rs, v, sp, t)
                total[a] += score * n_split
            n_queries += n_split
        curve = total / n_queries        # average MAP@5 for every tau
        j = curve.argmax()               # index of the best tau
        best[sp] = float(taus[j])
        if j == 0 or j == len(taus) - 1:
            print('WARNING: best tau for', sp, 'is at the edge of the grid')
        rows.append((sp, n_queries, curve[0], curve[j], taus[j]))
        if plot: plt.plot(taus, curve, label=sp)
    if plot:
        plt.xlabel('tau (score given to new_individual)'); plt.ylabel('val MAP@5 (4 splits)'); plt.legend(); plt.show()
    table = pd.DataFrame(rows, columns=['species', 'n_val (4 splits)', 'MAP@5 tau=0', 'MAP@5 tuned', 'best tau'])
    return best, table

taus = np.round(np.arange(0.0, 1.0001, 0.01), 2)        # whitened similarities are small (best tau ~0.1), so a fine grid
splits = [make_split(train, seed=sd) for sd in range(4)]
res_all = [identity_scores(g, v, 'max') for g, v in splits]   # similarities computed once, reused for every tau
best_tau, tau_table = tune_tau(splits, res_all, taus)
print(tau_table)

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

def score_features(F, taus=np.round(np.arange(0.0, 1.0001, 0.02), 2), agg = 'max'):
    """tuned validation MAP@5 for any feature matrix F, always scored the same way"""
    global feat
    old_feat = feat
    feat = F                                              # step 1: use F as the features for a moment
    try:
        res = [identity_scores(g, v, agg) for g, v in splits]       # step 2: similarities on every validation split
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

# --- effect of the centroid weight (0 = v2a) on the whitened features ---
w_rows = []
for w in [0.0, 0.3, 0.5, 0.7]:
    CENTROID_W_BACKUP, CENTROID_W = CENTROID_W, w
    sc, tb = score_features(F_white)
    CENTROID_W = CENTROID_W_BACKUP
    w_rows.append((w, sc, tb))
print(pd.DataFrame(w_rows, columns=['CENTROID_W', 'validation MAP@5 (tuned)', 'best taus']))

# --- effect of the whitening strength WHITEN_REG (CENTROID_W as set in the config) ---
reg_rows = []
for r in [0.003, 0.01, 0.03, 0.1]:
    whitened_r, _ = whiten(feat_raw, PCA_DIM, r, SEED)
    sc, tb = score_features(l2norm(whitened_r))
    reg_rows.append((r, sc, tb))
print(pd.DataFrame(reg_rows, columns=['WHITEN_REG', 'validation MAP@5 (tuned)', 'best taus']))

# --- effect of how the images of one identity are combined (CENTROID_W as set in the config) ---
agg_rows = []
for a in ['max', 'mean2']:
    sc, tb = score_features(F_white, agg=a)
    agg_rows.append((a, sc, tb))
print(pd.DataFrame(agg_rows, columns=['agg', 'validation MAP@5 (tuned)', 'best taus']))

# --- finer look at the centroid weight around 0.5 ---
w2_rows = []
for w in [0.40, 0.45, 0.50, 0.55, 0.60]:
    CENTROID_W_BACKUP, CENTROID_W = CENTROID_W, w
    sc, tb = score_features(F_white)
    CENTROID_W = CENTROID_W_BACKUP
    w2_rows.append((w, sc, tb))
print(pd.DataFrame(w2_rows, columns=['CENTROID_W', 'validation MAP@5 (tuned)', 'best taus']))

# --- feature analysis: how many PCA directions are needed, and how the score depends on it ---
from sklearn.decomposition import PCA
def pca_variance_report(raw, thresholds=(0.90, 0.95, 0.99)):
    # step 1: fit PCA with all directions and take the share of variance of each direction
    pca_all = PCA(random_state=SEED)
    pca_all.fit(raw)
    share = pca_all.explained_variance_ratio_
    # step 2: running total: how much variance the first k directions cover together
    cum = np.cumsum(share)
    # step 3: plot the running total
    plt.plot(np.arange(1, len(cum) + 1), cum)
    plt.xlabel('number of PCA directions kept'); plt.ylabel('cumulative variance explained'); plt.show()
    # step 4: how many directions are needed to reach 90%, 95% and 99%
    for q in thresholds:
        k = int(np.searchsorted(cum, q)) + 1
        print(f'{int(q * 100)}% of the variance needs', k, 'directions')
    return cum
cum = pca_variance_report(feat_raw)

def dims_table(dims=(500, 1000, 2000)):
    """validation score when only the first d PCA directions are kept"""
    rows = []
    for d in dims:
        whitened, _ = whiten(feat_raw, d, WHITEN_REG, SEED)    # whiten with d directions
        F = l2norm(whitened)                                   # scale to length 1
        score, best = score_features(F)                        # score it like every other feature set
        rows.append((d, score))
    return pd.DataFrame(rows, columns=['PCA_DIM', 'validation MAP@5 (tuned)'])
print(dims_table())

# --- error analysis ---
vp, vs = predict(gal, val, best_tau, agg='max', with_scores=True)
val['pred'] = vp
def one(p, y):
    for k, lab in enumerate(p, 1):
        if lab == y: return 1.0 / k
    return 0.0
val['ap'] = [one(p, y) for p, y in zip(val['pred'], val['truth'])]
val['kind'] = np.where(val['truth'] == 'new_individual', 'new', 'known')
def group_table(val, key):
    """average MAP@5 and number of queries for every group in key (e.g. every species)"""
    t = val.groupby(key)['ap'].agg(['mean', 'size'])
    return t.sort_values('size', ascending=False).round(3)

def error_report(val, min_size=20):
    """MAP@5 by species, known/new and viewpoint, and the weakest group (with at least min_size examples) in each"""
    print('overall val MAP@5:', round(val['ap'].mean(), 4))
    groups = [('species', val['species']), ('known / new', val['kind']), ('viewpoint', val['viewpoint'].fillna('missing'))]
    for name, key in groups:
        t = group_table(val, key)
        print(t, '\n')
        big = t[t['size'] >= min_size]            # ignore groups with very few examples, their numbers are noisy
        weakest = big['mean'].idxmin()
        print(f'weakest {name} (at least {min_size} examples):', weakest, round(big['mean'].min(), 3), '\n')
error_report(val)

# ===== v3a: tune the SIFT bonus on the validation splits =====
import time
t0 = time.time()
res_plain = res_all                                    # global-score results of the 4 splits (no SIFT)
inl_all = [sift_inliers(g, v, r) for (g, v), r in zip(splits, res_plain)]
print('SIFT inliers computed for 4 validation splits in', round(time.time() - t0), 's | pairs matched:', len(SIFT_CACHE))

def pooled_score(res_list, taus_grid):
    best, table = tune_tau(splits, res_list, taus_grid, plot=False)
    w = table['MAP@5 tuned'] * table['n_val (4 splits)']
    return float(w.sum() / table['n_val (4 splits)'].sum()), best

coarse = np.round(np.arange(0.0, 1.5001, 0.03), 2)
base_score, _ = pooled_score(res_plain, coarse)
print('no SIFT bonus (v2c-like, PCA on train and test descriptors):', round(base_score, 4))
grid_rows = []
for thr in [2, 3, 4]:
    for beta in [0.1, 0.2, 0.3, 0.4]:
        sc, bt = pooled_score([with_bonus(r, i, beta, thr) for r, i in zip(res_plain, inl_all)], coarse)
        grid_rows.append((thr, beta, round(sc, 4)))
grid = pd.DataFrame(grid_rows, columns=['THR', 'BETA', 'val MAP@5'])
print(grid.pivot(index='THR', columns='BETA', values='val MAP@5'))
top = grid.sort_values('val MAP@5', ascending=False).iloc[0]
SIFT_THR, SIFT_BETA = int(top['THR']), float(top['BETA'])
print('chosen SIFT_THR, SIFT_BETA =', SIFT_THR, SIFT_BETA)

res_sift = [with_bonus(r, i, SIFT_BETA, SIFT_THR) for r, i in zip(res_plain, inl_all)]
taus3 = np.round(np.arange(0.0, 1.5001, 0.01), 2)
best_tau3, tau_table3 = tune_tau(splits, res_sift, taus3)
print(tau_table3)

# --- error analysis with the SIFT bonus (split 0) ---
res_v0 = res_sift[0]
vp3 = rank_top5(res_v0, len(val), best_tau3)
val['pred'] = vp3
val['ap'] = [one(p, y) for p, y in zip(val['pred'], val['truth'])]
error_report(val)

# ===== v3b: add an MLP embedding score to the v3a score =====
# One small fully connected network per species (scikit-learn MLPClassifier, trained from scratch on the whitened descriptors of the gallery,
# identities as classes). Its hidden layer is used as a second descriptor: images of the same animal should get similar hidden activations.
# The hidden-layer similarity is scored like the global score (best image blended with the identity centroid) and added with a weight.
import warnings
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
MLP_HIDDEN = 256         # hidden units
MLP_ALPHA = 1e-2         # L2 penalty
MLP_ITERS = 150          # training epochs
MLP_DIMS = 500           # the first 500 whitened directions are the network input
MLP_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.5]   # weights tried for the MLP score (0 = plain v3a)

def mlp_scores(gal, query):
    """per species: (queries x identities) score from the hidden layer of an MLP trained on the gallery"""
    out = {}
    Xg_all, Xq_all = X(gal)[:, :MLP_DIMS], X(query)[:, :MLP_DIMS]
    for sp in query['species'].unique():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        qi = np.where(query['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        G, Q = Xg_all[gi], Xq_all[qi]
        net = MLPClassifier(hidden_layer_sizes=(MLP_HIDDEN,), alpha=MLP_ALPHA, max_iter=MLP_ITERS, random_state=SEED).fit(G, labs)
        hidden = lambda Z: l2norm(np.maximum(Z @ net.coefs_[0] + net.intercepts_[0], 0))   # ReLU hidden layer, scaled to length 1
        hg, hq = hidden(G), hidden(Q)
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        _, start = np.unique(labs_s, return_index=True)
        best = np.maximum.reduceat((hq @ hg.T)[:, order], start, axis=1)
        centroids = l2norm(np.add.reduceat(hg[order], start, axis=0))
        out[sp] = best + CENTROID_W * (hq @ centroids.T - best)
    return out

def with_mlp(res, mlp, w):
    """same structure as res, with w * MLP score added to the score of every identity"""
    return {sp: (qi, uniq, best + w * mlp[sp]) for sp, (qi, uniq, best) in res.items()}

t0 = time.time()
mlp_val = [mlp_scores(g, v) for g, v in splits]
print('MLP scores for the 4 validation splits in', round(time.time() - t0), 's')
tau_grid_mlp = np.round(np.arange(0.0, 1.5001, 0.02), 2)
rows = []
for w in MLP_WEIGHTS:
    sc, bt = pooled_score([with_mlp(r, m, w) for r, m in zip(res_sift, mlp_val)], tau_grid_mlp)
    rows.append((w, round(sc, 4), bt))
mlp_table = pd.DataFrame(rows, columns=['MLP weight', 'val MAP@5', 'tau per species'])
print(mlp_table)
MLP_W = float(mlp_table.sort_values('val MAP@5', ascending=False, kind='stable').iloc[0]['MLP weight'])
print('chosen MLP weight:', MLP_W)
res_mlp = [with_mlp(r, m, MLP_W) for r, m in zip(res_sift, mlp_val)]
# --- [Himanshu] v3e: raw match bonus, weight tuned on the same validation splits ---
raw_val = [raw_matches(g, v, r) for (g, v), r in zip(splits, res_plain)]
rows = []
for w in RAW_WEIGHTS:
    sc, bt = pooled_score([with_raw(r, rw, w) for r, rw in zip(res_mlp, raw_val)], tau_grid_mlp)
    rows.append((w, round(sc, 4), bt))
raw_table = pd.DataFrame(rows, columns=['raw match weight', 'val MAP@5', 'tau per species'])
print(raw_table)
RAW_W = float(raw_table.sort_values('val MAP@5', ascending=False, kind='stable').iloc[0]['raw match weight'])
print('chosen raw match weight:', RAW_W)
res_final = [with_raw(r, rw, RAW_W) for r, rw in zip(res_mlp, raw_val)]
taus4 = np.round(np.arange(0.0, 1.5001, 0.01), 2)
best_tau4, tau_table4 = tune_tau(splits, res_final, taus4)
print(tau_table4)

# ===== final fit and submission file =====
# --- final fit on all training data and submission file ---
res_test = identity_scores(train, test, 'max')
t0 = time.time()
inl_test = sift_inliers(train, test, res_test)
print('SIFT inliers for the test queries in', round(time.time() - t0), 's')
raw_test = raw_matches(train, test, res_test)
mlp_test = mlp_scores(train, test)
print('MLP scores for the test queries done in', round(time.time() - t0), 's')
test_pred = rank_top5(with_raw(with_mlp(with_bonus(res_test, inl_test, SIFT_BETA, SIFT_THR), mlp_test, MLP_W), raw_test, RAW_W), len(test), best_tau4)
sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
# format checks from the problem statement
assert len(sub) == len(test) and sub['id'].is_unique
assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
print('share of test rows with new_individual ranked first:', round(float(np.mean([p[0] == 'new_individual' for p in test_pred])), 3))
out = '/kaggle/working/submission.csv' if os.path.isdir('/kaggle/working') else 'submission.csv'
print('config:', RUN_NAME, FEATURE_MODE, (PCA_DIM, WHITEN_REG), 'PCA_FIT', PCA_FIT, 'SIFT', (SIFT_K, SIFT_M, SIFT_THR, SIFT_BETA), 'MLP', (MLP_HIDDEN, MLP_ALPHA, MLP_ITERS, MLP_DIMS, MLP_W), 'RAW', (RAW_THR, RAW_CAP, RAW_W))
sub.to_csv(out, index=False); print('wrote', out, sub.shape); print(sub.head())

# ===== v3f/v3h: LambdaRank stacker over all signals (raw match, pseudo-new animals), tuned and bagged in v3h =====
# [Himanshu] v3f: a LightGBM LambdaRank model orders, for every query, its 20 best candidate animals plus a new_individual candidate.
# It is trained on three matched validation splits (built to resemble the test), checked with identity-disjoint cross-validation,
# and only used for the submission if it beats the plain score on that check; otherwise the v3e predictions above are kept.
import lightgbm as lgb
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.model_selection import GroupKFold
STACK_SEEDS = [0, 1, 2]     # matched validation splits used as training data for the ranker
STACK_NC = 20               # candidate animals per query (plus new_individual)
STACK_RAW_W = 0.06          # raw match bonus inside the base score (value chosen on all three matched splits in local tests)
DECOY_CUT = 0.9             # cosine-distance cut for grouping confidently-new queries into pseudo-new animals

def matched_split(seed, new_frac=0.15, hold=0.15, link=0.5, single_share=0.5):
    """new animals: all their images. Known animals: a share `hold` of images held out, either whole near-duplicate groups or single images"""
    r = np.random.default_rng(seed); vi, vl = [], []
    for sp, g in train.groupby('species'):
        idents = np.array(g['identity'].unique(), dtype=object); r.shuffle(idents); nn = int(round(new_frac * len(idents)))
        for k, ident in enumerate(idents):
            rows = g.index[g['identity'] == ident].to_numpy()
            if k < nn: vi += list(rows); vl += ['new_individual'] * len(rows); continue
            if len(rows) < 2: continue
            target = hold * len(rows); held = []
            if r.random() < single_share:
                h = min(len(rows) - 1, max(1, int(round(target)))); held = list(r.choice(rows, h, replace=False))
            else:
                Z = X(train.loc[rows]); nc, lab = connected_components(csr_matrix((Z @ Z.T) > link), directed=False)
                if nc < 2: continue
                for c in r.permutation(nc)[:-1]:
                    if len(held) >= target: break
                    held += list(rows[lab == c])
            vi += held; vl += [ident] * len(held)
    v = train.loc[vi].copy(); v['truth'] = vl
    return train.drop(index=vi).reset_index(drop=True), v.reset_index(drop=True)

# per-image descriptor quality: original norm, PCA reconstruction error, keypoint count
_rawn = np.linalg.norm(feat_raw, axis=1); _rn = feat_raw / (_rawn[:, None] + 1e-12)
_p256 = PCA(256, random_state=SEED).fit(_rn); _recon = np.linalg.norm(_rn - _p256.inverse_transform(_p256.transform(_rn)), axis=1)
def _row(i): return row_of[str(i)]

def all_scores(gal, query):
    """the v3e score pieces for one gallery/query pair"""
    res = identity_scores(gal, query, 'max'); inl = sift_inliers(gal, query, res); raw = raw_matches(gal, query, res); mlp = mlp_scores(gal, query)
    score = with_raw(with_mlp(with_bonus(res, inl, SIFT_BETA, SIFT_THR), mlp, MLP_W), raw, STACK_RAW_W)
    return score, res, inl, raw, mlp

def decoy_support(Xq, top, tau_sp):
    """pseudo-new animals: confidently-new queries grouped into clusters of 2+; per query, how far the best such animal beats its best known animal"""
    conf = np.where(top < tau_sp)[0]; out = np.zeros(len(top))
    if len(conf) < 3: return out
    lab = fcluster(linkage(Xq[conf], 'average', metric='cosine'), t=DECOY_CUT, criterion='distance')
    multi = np.bincount(lab)[lab] >= 2
    if not multi.any(): return out
    S = Xq @ Xq[conf].T; S[conf, np.arange(len(conf))] = -9          # a query never supports itself
    dec = np.where(multi[None], S, -9).max(1)
    return np.maximum(dec - top, 0)

def stack_rows(gal, query, score, res, inl, raw, mlp, tau, truth=None, qid0=0):
    """one row per (query, candidate) and one new_individual row per query"""
    rows = []; Xg_all = X(gal); qcount = qid0
    for sp, (qi, uniq, b) in score.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]; labs = gal['identity'].to_numpy()[gi]; order = np.argsort(labs, kind='stable')
        _, start = np.unique(labs[order], return_index=True); ends = np.append(start[1:], len(labs))
        Xg = Xg_all[gi][order]; Xgr = _rn[[_row(i) for i in gal['id'].to_numpy()[gi][order]]]; gview = gal['viewpoint'].fillna('missing').to_numpy()[gi][order]
        Xq = X(query.iloc[qi]); Xqr = _rn[[_row(i) for i in query['id'].to_numpy()[qi]]]; qview = query['viewpoint'].fillna('missing').to_numpy()[qi]
        S = Xq @ Xg.T; srt = [np.sort(S[:, s0:e0], 1)[:, ::-1] for s0, e0 in zip(start, ends)]
        st = {n: np.stack([x[:, :kk].mean(1) for x in srt], 1) for n, kk in [('max', 1), ('top2', 2), ('top3', 3), ('top5', 5)]}
        st['gap'] = np.stack([x[:, 0] - (x[:, 1] if x.shape[1] > 1 else x[:, 0] - 0.2) for x in srt], 1)
        cen = np.add.reduceat(Xg, start, 0); cen /= np.linalg.norm(cen, axis=1, keepdims=True); st['cen'] = Xq @ cen.T
        st['rawcos'] = np.maximum.reduceat(Xqr @ Xgr.T, start, axis=1); st['glob'] = res[sp][2]
        nimg = np.diff(np.append(start, len(labs))); views = [set(gview[s0:e0]) for s0, e0 in zip(start, ends)]
        rank = lambda a: np.argsort(np.argsort(-a, 1), 1); Rv, Rg, Rm = rank(b), rank(st['glob']), rank(mlp[sp])
        dens = np.sort(S, 1)[:, -10:].mean(1); top = b.max(1); dec = decoy_support(Xq, top, tau[sp])
        tr = None if truth is None else truth[qi]; qids = query['id'].to_numpy()[qi]
        for a in range(len(qi)):
            o = np.sort(b[a])[::-1]; r_ = _row(qids[a])
            q = dict(qid=qcount, qrow=qi[a], sp=int(sp == 'leopard'), q_top1=o[0], q_mar=o[0] - o[1], q_glob1=st['glob'][a].max(), q_dens=dens[a], q_mlp1=mlp[sp][a].max(),
                     q_inl1=inl[sp][a].max(), q_raw1=raw[sp][a].max(), q_recon=_recon[r_], q_norm=_rawn[r_], q_nkp=len(SIFT_XY.get(str(qids[a]), [])), q_decoy=dec[a])
            for c in np.argsort(-b[a])[:STACK_NC]:
                rows.append(dict(q, is_new=0, cand=uniq[c], lab=int(tr is not None and uniq[c] == tr[a]), v3b=b[a, c], rel=b[a, c] - o[0], rank_v3b=Rv[a, c], rank_glob=Rg[a, c],
                                 **{f'c_{n}': st[n][a, c] for n in ['max', 'top2', 'top3', 'top5', 'cen', 'rawcos', 'gap', 'glob']},
                                 nimg=np.log(nimg[c]), nview=len(views[c]), sameview=int(qview[a] in views[c]), mlp=mlp[sp][a, c], rank_mlp=Rm[a, c], inl=inl[sp][a, c], raw=raw[sp][a, c]))
            rows.append(dict(q, is_new=1, cand='new_individual', lab=int(tr is not None and tr[a] == 'new_individual')))
            qcount += 1
    return pd.DataFrame(rows), qcount

STACK_FEATS = ['is_new', 'v3b', 'rel', 'rank_v3b', 'rank_glob', 'c_max', 'c_top2', 'c_top3', 'c_top5', 'c_cen', 'c_rawcos', 'c_gap', 'c_glob', 'nimg', 'nview', 'sameview',
               'mlp', 'rank_mlp', 'inl', 'raw', 'sp', 'q_top1', 'q_mar', 'q_glob1', 'q_dens', 'q_mlp1', 'q_inl1', 'q_raw1', 'q_recon', 'q_norm', 'q_nkp', 'q_decoy']
def map_from(T, col):
    s = []
    for _, d in T.groupby('qid', sort=False):
        lab = d.sort_values(col, ascending=False, kind='stable').head(5)['lab'].to_numpy(); h = np.where(lab == 1)[0]; s.append(1 / (h[0] + 1) if len(h) else 0)
    return float(np.mean(s))

# --- [Himanshu] v3f: training data from three matched splits ---
t0 = time.time(); stack_splits = [matched_split(s) for s in STACK_SEEDS]; stack_parts = []
for g_, v_ in stack_splits:
    stack_parts.append(all_scores(g_, v_)); print('matched split scored in', round(time.time() - t0), 's | queries', len(v_), '| new share', round(float((v_.truth == 'new_individual').mean()), 3))
stack_tau, _ = tune_tau(stack_splits, [p[0] for p in stack_parts], taus4, plot=False)
print('tau on the matched splits (base score incl. raw match bonus):', stack_tau)
TS, qc = [], 0
for k, ((g_, v_), p) in enumerate(zip(stack_splits, stack_parts)):
    T_, qc = stack_rows(g_, v_, *p, stack_tau, truth=v_['truth'].to_numpy(), qid0=qc); T_['split'] = k; T_['group'] = v_['identity'].to_numpy()[T_['qrow'].to_numpy()]; TS.append(T_)
TS = pd.concat(TS, ignore_index=True); print('ranker training rows', len(TS), '| queries', TS.qid.nunique())

# --- [Himanshu] v3f: identity-disjoint cross-validation: ranker vs the base score with tau ---
TS['base'] = np.where(TS.is_new == 1, TS.sp.map({0: stack_tau['hyena'], 1: stack_tau['leopard']}), TS.v3b)
TS['pred'] = 0.0; qg = TS.groupby('qid')['group'].first()
for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
    tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
cv_base, cv_stack = map_from(TS, 'base'), map_from(TS, 'pred')
USE_STACK = cv_stack > cv_base
print('use the ranker for the submission:', USE_STACK)

# --- [Himanshu] v3f: final ranker and test predictions ---
if USE_STACK:
    ranker = fit_ranker(TS)
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ranker.models], 0), index=STACK_FEATS); print('ranker feature importance (gain share):', (imp / imp.sum()).sort_values(ascending=False).round(3).head(8).to_dict())
    test_parts = all_scores(train, test); TT, _ = stack_rows(train, test, *test_parts, stack_tau)
    TT['pred'] = ranker.predict(TT[STACK_FEATS], TT['qid'])
    top5 = TT.sort_values(['qid', 'pred'], ascending=[True, False], kind='stable').groupby('qid').head(5)
    lists = top5.groupby('qid').agg(qrow=('qrow', 'first'), cands=('cand', list))
    stack_pred = [None] * len(test)
    for qrow, cands in zip(lists['qrow'], lists['cands']): stack_pred[qrow] = cands
    assert all(p is not None for p in stack_pred)
    test_pred = stack_pred
    sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
    assert len(sub) == len(test) and sub['id'].is_unique
    assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
    print('v3h: share of test rows with new_individual ranked first:', round(float(np.mean([p[0] == 'new_individual' for p in test_pred])), 3))
    sub.to_csv(out, index=False); print('v3h wrote', out, sub.shape); print(sub.head())
else:
    print('v3h: ranker did not beat the base score on cross-validation, the v3e submission written above is kept')
