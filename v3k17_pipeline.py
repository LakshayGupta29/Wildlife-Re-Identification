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
RUN_NAME = 'v3k.17-train-8splits'     # shows up in the output file name
# --- v3a: SIFT matching on the provided keypoints (classical ratio test + RANSAC, no learned features) ---
SIFT_K = 20              # candidate identities per query that get SIFT-checked (the best K by the global score)
SIFT_M = 25              # images per candidate identity that are matched against the query (the M most similar by global score)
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
# [Himanshu] v3l: per-species mean alignment of the test descriptors. A classifier tells train from test descriptors with AUC 0.685;
# after shifting each species' test vectors so their mean equals that species' train mean it drops to 0.506 (covariance alignment, CORAL,
# changes nothing: 0.697). Only test rows move, so validation, tuning and the ranker's training are unchanged.
ALIGN_TEST_MEAN = True
if ALIGN_TEST_MEAN:
    _sp_of = dict(zip(pd.concat([train, test])['id'].astype(str), pd.concat([train, test])['species']))
    _ids = list(row_of.keys()); _trset = set(train['id'].astype(str)); _teset = set(test['id'].astype(str))
    for _s in ['hyena', 'leopard']:
        _tr = [row_of[i] for i in _ids if _sp_of.get(i) == _s and i in _trset]
        _te = [row_of[i] for i in _ids if _sp_of.get(i) == _s and i in _teset]
        _shift = feat[_tr].mean(0) - feat[_te].mean(0)
        feat[_te] = feat[_te] + _shift
        feat[_te] = feat[_te] / (np.linalg.norm(feat[_te], axis=1, keepdims=True) + 1e-12)   # re-normalise the moved test rows only
        print(f'test mean alignment ({_s}): shift length {np.linalg.norm(_shift):.4f} | train rows {len(_tr)} | test rows {len(_te)}')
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

# [Himanshu] v3k.6: LNBNN (HotSpotter-style) keypoint index. Every RootSIFT keypoint of every photo looks up its nearest keypoints
# among all photos of its species (faiss IVF); an animal gets credit when its keypoint is much closer than the background
# (the next non-matching neighbour). Independent of the global descriptor; used as ranker, specialist and union features.
import time
USE_LNBNN, LNB_K = True, 15
LN_KQ, LN_K, LN_NPROBE, LN_SUB = 30, 5, 8, 500   # v3k.12: all keypoints per photo (250 -> 500: geometry +0.0028 on all 3 splits locally)
LN_SPECIES = ['leopard']   # tested gain is on leopards; hyena LNBNN ranks the right animal first only ~39% of the time
LN, NBR = {}, {}
NBK, KXY = {}, {}   # v3k.8: neighbour keypoint ids and positions of the indexed keypoints, for geometric checks
USE_LGEO = True     # v3k.8: geometry-checked distinctive matches (LNBNN weights + RANSAC)
USE_TWIN = True     # v3k.9: verified twins among the other query photos (test-to-test, geometry-checked)
USE_GRAPH_V3L = True   # v3k.10: Lakshay's v3l graph features; kept only if they win on all 3 matched splits in the CV below
GRAPH_FEATS = ['diff_local', 'diff_wide', 'diff_adaptive', 'anchor_mass', 'anchor_rel']
# [Lakshay] v3l: local / wide / confidence-aware diffusion over the query graph, and gallery-anchored label propagation
def graph_features(SQ, S, b, start, tau):
    nq, nc = b.shape
    top = b.max(1)
    margin = top - np.partition(b, -2, axis=1)[:, -2] if nc > 1 else np.zeros(nq)
    # Smooth confidence proxy; not a calibrated probability.
    known = 1 / (1 + np.exp(-np.clip((top-tau)/0.05, -30, 30)))
    conf = known * (0.2 + 0.8*np.clip(margin/0.15, 0, 1))
    alpha = (0.1 + 0.5*(1-conf))*known
    def adjacency(k, reliable=False):
        k = min(k, max(0,nq-1))
        if not k: return csr_matrix((nq,nq), dtype=np.float32)
        ix = np.argsort(-SQ, axis=1)[:, :k]
        w = np.maximum(np.take_along_axis(SQ,ix,1)-T2T_THR,0)
        A = csr_matrix((w.ravel(),(np.repeat(np.arange(nq),k),ix.ravel())),shape=(nq,nq))
        A.eliminate_zeros(); A = A.multiply(A.T.sign()).tocsr()
        if reliable: A = A.multiply(conf[None,:]).tocsr()
        return A
    def propagate(A, a, steps, anchors=None):
        mass = np.asarray(A.sum(1)).ravel()
        if anchors is not None: mass = mass + anchors.sum(1)
        inv = 1/np.maximum(mass,1e-12)
        F = b.copy(); a = np.broadcast_to(a,(nq,))[:,None]
        for _ in range(steps):
            msg = A @ F
            if anchors is not None: msg = msg + anchors
            F = (1-a)*b + a*msg*inv[:,None]
            F[mass==0] = b[mass==0]
        return F
    A = adjacency(10,True)
    # Gallery anchors: known gallery labels contribute fixed one-hot evidence.
    # Use only strong top gallery edges, aggregate by identity, scale to base-score range.
    kg = min(5,S.shape[1]); ix = np.argsort(-S,axis=1)[:,:kg]
    sim = np.take_along_axis(S,ix,1)
    w = np.maximum(sim-0.1,0)**2
    labels = np.searchsorted(start,ix,side='right')-1
    anchors = np.zeros_like(b)
    np.add.at(anchors,(np.arange(nq)[:,None],labels),w)
    # Keep anchor evidence separate from raw score diffusion; normalized label mass.
    mass = np.asarray(A.sum(1)).ravel()+anchors.sum(1)
    F = np.zeros_like(b)
    for _ in range(5):
        F = (A @ F + anchors)/np.maximum(mass[:,None],1e-12)
    return {'diff_local':propagate(adjacency(3),0.3,2),
            'diff_wide':propagate(adjacency(20),0.5,5),
            'diff_adaptive':propagate(A,alpha,3),
            'anchor_mass':F, 'anchor_rel':F-F.max(1,keepdims=True)}
if USE_LNBNN:
    try:
        import faiss
    except ImportError:
        try:
            import subprocess, sys, glob
            _whl = sorted(glob.glob('/kaggle/input/**/faiss_cpu*.whl', recursive=True))
            if _whl:   # offline: wheel uploaded as a Kaggle dataset
                subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', _whl[-1]], check=True, timeout=300); print('v3k.6: faiss installed offline from', _whl[-1])
            else:      # online: needs Internet = On
                subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--retries', '0', '--timeout', '10', 'faiss-cpu'], check=True, timeout=120)
            import faiss
        except Exception as _e:
            USE_LNBNN = False
            print('v3k.6: faiss is not available (no internet for pip?) -> LNBNN switched off, the rest of the pipeline runs unchanged |', type(_e).__name__)
if USE_LNBNN:
    _rs = lambda d: (lambda x: np.sqrt(x / (x.sum(1, keepdims=True) + 1e-7)))(d.astype(np.float32))
    _all = pd.concat([train[['id', 'species']], test[['id', 'species']]]); _t0 = time.time(); _rng = np.random.default_rng(SEED)
    for _sp in LN_SPECIES:
        ids_sp = [str(i) for i in _all.loc[_all.species == _sp, 'id']]; pos = {i: k for k, i in enumerate(ids_sp)}
        have = [i for i in ids_sp if SIFT_DESC.get(i) is not None and len(SIFT_DESC[i])]
        Dx, own, kxy = [], [], []
        for i in have:
            d = SIFT_DESC[i]; sel = _rng.choice(len(d), min(LN_SUB, len(d)), replace=False); Dx.append(_rs(d[sel])); own.append(np.full(len(sel), pos[i], np.int32)); kxy.append(SIFT_XY[i][sel].astype(np.float32))
        Dx = np.vstack(Dx).astype(np.float32); own = np.concatenate(own); KXY[_sp] = np.vstack(kxy)
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, min(2048, max(64, len(Dx) // 400)))
        index.train(Dx[_rng.choice(len(Dx), min(len(Dx), 200000), replace=False)]); index.add(Dx); index.nprobe = LN_NPROBE
        for c0 in range(0, len(have), 300):
            chunk = have[c0:c0 + 300]; Qd = [_rs(SIFT_DESC[i]) for i in chunk]; bnd = np.cumsum([0] + [len(x) for x in Qd])
            dist, nb_ = index.search(np.vstack(Qd).astype(np.float32), LN_KQ)
            img = np.where(nb_ >= 0, own[np.maximum(nb_, 0)], -1).astype(np.int32); dist = np.sqrt(np.maximum(dist, 0)).astype(np.float32)
            for j, i in enumerate(chunk): NBR[i] = (img[bnd[j]:bnd[j + 1]], dist[bnd[j]:bnd[j + 1]])
            if USE_LGEO:
                nbk = nb_.astype(np.int32)
                for j, i in enumerate(chunk): NBK[i] = nbk[bnd[j]:bnd[j + 1]]
        LN[_sp] = dict(ids=ids_sp, pos=pos); del Dx, index
        print(f'v3k.6 LNBNN index {_sp}: {len(have)} photos, {len(own)} keypoints indexed, all keypoints searched | {round(time.time() - _t0)} s')
def lnbnn_matrix(sp, q_ids, g_ids, g_labs, uniq):
    """(queries x animals) LNBNN score using only the given gallery photos (self, held-out and test photos drop out)"""
    L_ = LN[sp]; col = {u: k for k, u in enumerate(uniq)}; nid = len(uniq)
    ident = np.full(len(L_['ids']) + 1, -1, np.int64)
    for gid, lab in zip(g_ids, g_labs): ident[L_['pos'][str(gid)]] = col[lab]
    S_ = np.zeros((len(q_ids), nid), np.float32)
    for a, qid in enumerate(q_ids):
        if str(qid) not in NBR: continue
        img, dist = NBR[str(qid)]; idn = ident[img]; ok = idn >= 0; cs = np.cumsum(ok, 1); use = ok & (cs <= LN_K); at = ok & (cs == LN_K + 1)
        norm = np.where(at.any(1), (dist * at).sum(1), dist[:, -1]); r, j = np.nonzero(use)
        if not len(r): continue
        c = idn[r, j]; v = np.maximum(norm[r] - dist[r, j], 0); _, first = np.unique(r * nid + c, return_index=True)
        S_[a] = np.bincount(c[first], weights=v[first], minlength=nid)
    return S_
LGEO_NAMES = ['lgeo', 'lgeo_n', 'lgeo_cov', 'lgeo_ratio', 'lgeo_lscale', 'lgeo_rot']
def lnbnn_ident(sp, g_ids, g_labs, uniq):
    L_ = LN[sp]; col = {u: k for k, u in enumerate(uniq)}; ident = np.full(len(L_['ids']) + 1, -1, np.int64)
    for gid, lab in zip(g_ids, g_labs): ident[L_['pos'][str(gid)]] = col[lab]
    return ident
def lgeo_one(qid, ident, cand, nid):
    """v3k.8: for each candidate animal, LNBNN matches (distinctive vs the other animals) that also agree in position (RANSAC).
    Returns {animal: (weighted inliers, inliers, coverage of the query's keypoint area, inlier ratio, |log scale|, |rotation|)} for the best photo."""
    qid = str(qid); res = {}
    if qid not in NBR or qid not in NBK or not len(NBR[qid][0]): return res
    img, dist = NBR[qid]; nbk = NBK[qid]; idn = ident[img]; ok = idn >= 0; cs = np.cumsum(ok, 1); use = ok & (cs <= LN_K); at = ok & (cs == LN_K + 1)
    norm = np.where(at.any(1), (dist * at).sum(1), dist[:, -1]); r, j = np.nonzero(use); c = idn[r, j]
    keep = np.isin(c, cand); r, j, c = r[keep], j[keep], c[keep]
    if not len(r): return res
    _, first = np.unique(r * nid + c, return_index=True); r, j, c = r[first], j[first], c[first]
    w = np.maximum(norm[r] - dist[r, j], 0); gk = nbk[r, j]; gimg = img[r, j]
    sp_ = 'leopard'; qxy = SIFT_XY[qid].astype(np.float32); KX = KXY[sp_]
    qhull = cv2.contourArea(cv2.convexHull(qxy)) if len(qxy) >= 3 else 1.0
    for cc in np.unique(c):
        m = c == cc; best = (0.0, 0, 0.0, 0.0, 0.0, 0.0)
        for im in np.unique(gimg[m]):
            mm = m & (gimg == im)
            if mm.sum() < 3: continue
            P = qxy[r[mm]]; Q = KX[gk[mm]]
            M, inl_ = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=8.0)
            if inl_ is None or M is None: continue
            inl_ = inl_.ravel().astype(bool); n = int(inl_.sum()); s = float(w[mm][inl_].sum())
            cov = cv2.contourArea(cv2.convexHull(P[inl_])) / max(qhull, 1.0) if n >= 3 else 0.0
            sc = float(np.hypot(M[0, 0], M[1, 0])); rot = float(abs(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
            best = max(best, (s, n, cov, n / mm.sum(), abs(np.log(max(sc, 1e-3))), rot))
        res[int(cc)] = best
    return res
def twin_feats(sp, qids, ident_g, b, SQ, k_nb=20, min_inl=6):
    """v3k.9: each query's verified score against its 20 best gallery animals, and its verified twins among its
    20 most similar other query photos (same distinctive + position-checked matching, other queries as the classes)."""
    qids = [str(x) for x in qids]
    LGB = [lgeo_one(qids[j], ident_g, np.argsort(-b[j])[:20], b.shape[1]) for j in range(len(qids))]
    ident_q = np.full(len(LN[sp]['ids']) + 1, -1, np.int64)
    for j, qq in enumerate(qids): ident_q[LN[sp]['pos'][qq]] = j
    nbq = np.argsort(-SQ, 1)[:, :k_nb]
    TW = [{bq: x for bq, x in lgeo_one(qids[j], ident_q, nbq[j], len(qids)).items() if x[1] >= min_inl} for j in range(len(qids))]
    return LGB, TW
# v3k.13: whole-animal evidence by photo type (hyenas only). For every pair of views (left-right, frontleft-left, ...) learn from the
# gallery's own labels how similar photos of the SAME animal are vs DIFFERENT animals; each gallery photo then gives a log-likelihood
# ratio for the query, summed over all photos of an animal (contradicting photos subtract). Local CV: +0.0016 on all 3 splits (hyenas +0.0045).
USE_LLR, LLR_SPECIES = True, ['hyena']
LLR_BINS = np.linspace(-0.3, 1.0, 27)
_LV = {'left', 'right', 'front', 'back', 'down', 'up', 'frontleft', 'frontright', 'backleft', 'backright'}
def llr_feats(Xg, gid, gview, Xq, qview, S, n_animals):
    gv = np.array([x if x in _LV else 'missing' for x in gview]); qv = np.array([x if x in _LV else 'missing' for x in qview])
    SG = Xg @ Xg.T; iu = np.triu_indices(len(gid), 1); same = (gid[iu[0]] == gid[iu[1]]); sg = SG[iu]; H = {}
    for a_ in sorted(set(gv) | set(qv)):
        for b_ in sorted(set(gv) | set(qv)):
            key = tuple(sorted((a_, b_)))
            if key in H: continue
            m = ((gv[iu[0]] == a_) & (gv[iu[1]] == b_)) | ((gv[iu[0]] == b_) & (gv[iu[1]] == a_))
            hs = np.histogram(sg[m & same], LLR_BINS)[0] + 0.5; hd = np.histogram(sg[m & ~same], LLR_BINS)[0] + 0.5
            H[key] = (np.log(hs / hs.sum()) - np.log(hd / hd.sum())) * min(1.0, (m & same).sum() / 30.0)
    bi = np.clip(np.digitize(S, LLR_BINS) - 1, 0, len(LLR_BINS) - 2); L_ = np.zeros_like(S)
    for qvv in set(qv):
        rq = qv == qvv
        for gvv in set(gv):
            cg = gv == gvv; L_[np.ix_(rq, cg)] = H[tuple(sorted((qvv, gvv)))][bi[np.ix_(rq, cg)]]
    Ls = np.zeros((len(Xq), n_animals)); Lmax = np.full((len(Xq), n_animals), -9.0); Lneg = np.zeros((len(Xq), n_animals))
    for a in range(len(Xq)):
        np.add.at(Ls[a], gid, np.clip(L_[a], -3, 3)); np.maximum.at(Lmax[a], gid, L_[a]); np.add.at(Lneg[a], gid, (L_[a] < -1.0).astype(float))
    return {'llr_sum': Ls, 'llr_max': Lmax, 'llr_neg': Lneg}
# v3k.14: re-ranking evidence from past retrieval competitions, used by a SECOND ranker for hyena queries only (leopards keep the v3k.13 ranker).
#  - k-reciprocal re-ranking (Zhong et al., CVPR 2017, person re-ID): a gallery photo counts more if the query is also among ITS nearest neighbours
#  - reverse nearest neighbours: rank of the query in each gallery photo's own neighbour list, and mutual top-20 counts
#  - database-side augmentation (DBA, Google Landmark Retrieval winners): every descriptor averaged with its top-3 neighbours before matching
#  - pair-model whole-animal evidence: a boosted same/different model on photo pairs (view-matched negatives), summed over an animal's photos
# Local CV (3 matched splits, re-ranking only): hyena queries +0.0032; all queries +0.0010 (+0.0006 / +0.0013 / +0.0009), bootstrap over animals P(gain>0) = 0.985.
USE_HYR, HYR_SPECIES = False, ['hyena']   # v3k.16: off (v3k.14.2: 0.9262 -> 0.9262, -0.0000)
# v3k.14.4: sibling support (candidate vs new). Diagnostic: of known leopards called new although they have 5+ photos incl. the same view,
# 92% have another test photo of the same animal that IS matched correctly, but at similarity ~0.05 -- below the 0.1 threshold of the
# test-to-test features. A rank-weighted vote of the 10 nearest queries, compared explicitly with their vote for new_individual:
# local CV +0.0014 (+0.0016 / +0.0020 / +0.0006), bootstrap P(gain>0)=0.985; that slice 0.403 -> 0.442.
USE_SUP, SUP_K = True, 10
SUP_FEATS = ['sup_c', 'sup_new', 'sup_ratio', 'sup_diff', 'sup_topc', 'ratio_top1', 'ratio_lnb1', 'ratio_lgeo1']   # + RAPID-style second/best ratios (local: with them +0.0015, +0.0011 / +0.0019 / +0.0014)
HYR_BASE = ['kr_jac', 'kr_fin', 'kr_cen', 'rev_rank', 'krec', 'dba_max', 'dba_cen']
PV_BASE = ['pv_sum', 'pv_max', 'pv_mean', 'pv_samev_max', 'pv_neg']
USE_PV = False   # pair-model evidence: +0.0005 with one random draw of negatives, -0.0001 with another -> left out (code kept for the report)
HYR_FEATS = HYR_BASE + [c + '_rel' for c in HYR_BASE] + ((PV_BASE + [c + '_rel' for c in PV_BASE]) if USE_PV else [])
def kreciprocal(Xall, nq, k1=20, k2=6):
    S_ = Xall @ Xall.T; D_ = np.sqrt(np.maximum(2 - 2 * S_, 0)); N_ = len(D_); D_ = D_ / D_.max(0, keepdims=True)
    R_ = np.argsort(D_, 1)[:, :k1 + 1]; V_ = np.zeros((N_, N_), np.float32)
    for i in range(N_):
        f = R_[i]; bk = R_[f]; rec = f[np.where((bk == i).any(1))[0]]; ex = rec.copy()
        for j in rec:
            fj = R_[j, :int(np.around(k1 / 2)) + 1]; bj = R_[fj, :int(np.around(k1 / 2)) + 1]; rj = fj[np.where((bj == j).any(1))[0]]
            if len(np.intersect1d(rj, rec)) > 2 / 3 * len(rj): ex = np.append(ex, rj)
        ex = np.unique(ex); w = np.exp(-D_[i, ex]); V_[i, ex] = w / w.sum()
    if k2 > 1: V_ = np.stack([V_[R_[i, :k2]].mean(0) for i in range(N_)])
    inv = [np.where(V_[:, i] != 0)[0] for i in range(N_)]; J_ = np.zeros((N_, N_), np.float32)
    for i in range(nq):
        tmp = np.zeros(N_, np.float32)
        for j in np.where(V_[i] != 0)[0]: tmp[inv[j]] += np.minimum(V_[i, j], V_[inv[j], j])
        J_[i] = 1 - tmp / (2 - tmp)
    return J_, D_
def hyr_feats(Xg, gid, Xq, n_animals):
    nq = len(Xq); Xa = np.vstack([Xq, Xg]); J_, D_ = kreciprocal(Xa, nq); Fin = 0.7 * J_ + 0.3 * D_
    jac = 1 - J_[:nq, nq:]; fin = -Fin[:nq, nq:]
    S_ = Xa @ Xa.T; np.fill_diagonal(S_, -9); RK = np.argsort(np.argsort(-S_, 1), 1)
    rev = RK[nq:, :nq].T.astype(float); fwd = RK[:nq, nq:].astype(float)
    nb_ = np.argsort(-(Xa @ Xa.T), 1)[:, :3]; w3 = (3 - np.arange(3)) / 3; Y = (Xa[nb_] * w3[None, :, None]).sum(1); Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    Yq, Yg = Y[:nq], Y[nq:]; SY = Yq @ Yg.T
    out = {n: np.zeros((nq, n_animals)) for n in HYR_BASE}
    for cc in range(n_animals):
        m = np.where(gid == cc)[0]
        if not len(m): continue
        out['kr_jac'][:, cc] = jac[:, m].max(1); out['kr_fin'][:, cc] = fin[:, m].max(1); out['kr_cen'][:, cc] = jac[:, m].mean(1)
        out['rev_rank'][:, cc] = -np.log1p(rev[:, m].min(1)); out['krec'][:, cc] = ((rev[:, m] < 20) & (fwd[:, m] < 20)).sum(1)
        out['dba_max'][:, cc] = SY[:, m].max(1); cv_ = Yg[m].mean(0); out['dba_cen'][:, cc] = Yq @ (cv_ / np.linalg.norm(cv_))
    return out
from sklearn.ensemble import HistGradientBoostingClassifier
_PVL = ['left', 'right', 'front', 'back', 'down', 'up', 'frontleft', 'frontright', 'backleft', 'backright', 'missing']; _PVI = {v: i for i, v in enumerate(_PVL)}
def _pvpf(A, B, va, vb):
    lo = np.minimum(va, vb); hi = np.maximum(va, vb)
    return np.hstack([A[:, :300] * B[:, :300], np.abs(A[:, :100] - B[:, :100]), (A * B).sum(1, keepdims=True), (lo * 11 + hi).astype(np.float32)[:, None]]).astype(np.float32)
def pv_feats(Xg, gid, gview, Xq, qview, b, S):
    rng_ = np.random.default_rng(0); gv = np.array([_PVI.get(str(x), 10) for x in gview]); qv = np.array([_PVI.get(str(x), 10) for x in qview])
    pos = []
    for c_, idx in pd.Series(np.arange(len(gid))).groupby(gid):
        idx = idx.to_numpy()
        if len(idx) < 2: continue
        pr = [(i, j) for ii, i in enumerate(idx) for j in idx[ii + 1:]]
        if len(pr) > 60: pr = [pr[t] for t in rng_.choice(len(pr), 60, replace=False)]
        pos += pr
    pos = np.array(pos); neg = []
    for (i, j) in pos:
        for _ in range(2):
            cand = np.flatnonzero((gv == gv[j]) & (gid != gid[i]))
            if len(cand): neg.append((i, rng_.choice(cand)))
    neg = np.array(neg); P_ = np.vstack([pos, neg]); y_ = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    m_ = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=6, random_state=0).fit(_pvpf(Xg[P_[:, 0]], Xg[P_[:, 1]], gv[P_[:, 0]], gv[P_[:, 1]]), y_)
    R_ = {n: np.full(b.shape, np.nan) for n in PV_BASE}
    for a0 in range(0, len(Xq), 100):
        rq, rg, rc = [], [], []
        for a in range(a0, min(a0 + 100, len(Xq))):
            for c in np.argsort(-b[a])[:20]:
                ph = np.flatnonzero(gid == c); ph = ph[np.argsort(-S[a, ph])][:25]; rq += [a] * len(ph); rg += list(ph); rc += [c] * len(ph)
        rq, rg, rc = np.array(rq), np.array(rg), np.array(rc)
        p_ = m_.predict_proba(_pvpf(Xq[rq], Xg[rg], qv[rq], gv[rg]))[:, 1]
        d_ = pd.DataFrame({'a': rq, 'c': rc, 'p': p_, 'same': qv[rq] == gv[rg]}); d_['lg'] = np.clip(np.log(np.clip(d_.p, 1e-4, 1 - 1e-4) / np.clip(1 - d_.p, 1e-4, 1)), -4, 4)
        G_ = d_.groupby(['a', 'c'])
        agg = pd.DataFrame({'pv_sum': G_['lg'].sum(), 'pv_max': G_['p'].max(), 'pv_mean': G_['p'].mean(), 'pv_neg': G_['p'].apply(lambda s: (s < 0.1).sum())})
        agg['pv_samev_max'] = d_[d_.same].groupby(['a', 'c'])['p'].max()
        ia, ic = agg.index.get_level_values(0).to_numpy(), agg.index.get_level_values(1).to_numpy()
        for n in PV_BASE: R_[n][ia, ic] = agg[n].to_numpy()
    return R_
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
        # v3k.11: RootSIFT (L1-normalise, square root; the result has length 1)
        a = dq.astype(np.float32); a = np.sqrt(a / (a.sum(1, keepdims=True) + 1e-7)); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        b = dg.astype(np.float32); b = np.sqrt(b / (b.sum(1, keepdims=True) + 1e-7)); b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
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
STACK_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7]   # v3k.16: eight matched splits (3 -> 5 splits gave +0.0008 on splits 0-2; learning curve still rising)
STACK_MLP_W = 0.2   # v3k.16: MLP weight inside the ranker's base score (was MLP_W; local test +0.0005, all 3 splits positive)
SL_AS_FEATURE = False   # v3k.16: specialist probability NOT a ranker feature (v3k.14.2: dropping it gave +0.0019, every split up); its candidates still join the union
STACK_NC = 20               # v3k: 20 candidates, as in v3i (50 gave no gain in v3j)
# v3k.3: Lakshay's retrieval additions (from v3k.2) on top of the v3k.1 add-ons
# Experiment switches: set all False to recover the original stacker features/candidates.
USE_UNION = True
USE_LDA_UNION, LDA_UNION_K = True, 15   # v3k.4: LDA's top candidates join the union
USE_XGB, XGB_BAG = True, 3             # v3k.4: XGBoost rankers averaged with the LightGBM rankers
USE_SL, SL_UNION_K = True, 20          # v3k.5: shortlist specialist (its top 20 join the union; its probability is a ranker feature)
USE_VIEW = True
USE_DIFFUSION = True
USE_RECIPROCAL = True
DIFF_ALPHA, DIFF_STEPS = 0.4, 3
RECIP_K = 15

def reciprocal_scores(Xq, Xg, start):
    # Sparse reciprocal-neighbour Jaccard similarity, without dense all-pairs Jaccard.
    Z = np.concatenate([Xq, Xg]); N = len(Z); k = min(RECIP_K, N-1)
    sim = Z @ Z.T; np.fill_diagonal(sim, -np.inf)
    nn = np.argpartition(-sim, k-1, axis=1)[:, :k]; del sim
    A = csr_matrix((np.ones(N*k, dtype=np.float32), (np.repeat(np.arange(N), k), nn.ravel())), shape=(N,N))
    A = A.multiply(A.T).tocsr(); A.setdiag(1); A.eliminate_zeros()
    degree = np.asarray(A.sum(1)).ravel()
    inter = (A[:len(Xq)] @ A[len(Xq):].T).toarray()
    jac = inter / np.maximum(degree[:len(Xq),None] + degree[None,len(Xq):] - inter, 1)
    return np.maximum.reduceat(jac, start, axis=1)
STACK_RAW_W = 0.06          # raw match bonus inside the base score (value chosen on all three matched splits in local tests)
DECOY_CUT = 0.9             # cosine-distance cut for grouping confidently-new queries into pseudo-new animals
T2T_K, T2T_THR = 10, 0.1     # v3i: neighbours and similarity floor for the test-to-test propagated score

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
    score = with_raw(with_mlp(with_bonus(res, inl, SIFT_BETA, SIFT_THR), mlp, STACK_MLP_W), raw, STACK_RAW_W)   # v3k.16: STACK_MLP_W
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

# [Himanshu] v3k: five extra evidence sources for the ranker, each small alone, +0.004 together in local identity-disjoint tests
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
K_PAIR_D1, K_PAIR_D2 = 300, 100            # pair model inputs: element-wise products / absolute differences of the first whitened dims
K_CRC_DIM, K_CRC_LAM, K_CRC_PHOTOS = 200, 0.1, 10
K_EX_TOP, K_EX_PHOTOS = 3, 10              # exhaustive SIFT: top 3 candidates, up to 10 photos each
K_QS_K = 10                                # test-to-test SIFT: each query vs its 10 most similar other queries
def _pf(A, B): return np.hstack([(A * B)[:, :K_PAIR_D1], np.abs(A - B)[:, :K_PAIR_D2], (A * B).sum(1, keepdims=True)])
def train_pair_model(Xg, lab, vp, cap=30000):
    """same-animal vs different-animal classifier on photo pairs: cross-view positives, viewpoint-matched negatives (gallery only)"""
    rng = np.random.default_rng(SEED); vcode = {v_: k for k, v_ in enumerate(sorted(set(vp)))}; vc = np.array([vcode[x] for x in vp]); P = []
    for _, ii in pd.Series(np.arange(len(lab))).groupby(lab):
        ii = ii.to_numpy()
        if len(ii) < 2: continue
        a, b_ = np.triu_indices(len(ii), 1); m = vc[ii[a]] != vc[ii[b_]]
        if m.any(): P.append(np.stack([ii[a][m], ii[b_][m]], 1))
    if not P: return None
    P = np.vstack(P)
    if len(P) > cap: P = P[rng.choice(len(P), cap, replace=False)]
    key = lambda x, y: (min(vc[x], vc[y]), max(vc[x], vc[y])); by_v = {k_: (np.where(vc == k_[0])[0], np.where(vc == k_[1])[0]) for k_ in set(key(a, b_) for a, b_ in P)}
    N = np.zeros_like(P)
    for t, (a, b_) in enumerate(P):
        A_, B_ = by_v[key(a, b_)]
        for _ in range(50):
            x = rng.choice(A_); y = rng.choice(B_)
            if lab[x] != lab[y]: break
        N[t] = (x, y)
    Xtr = np.vstack([_pf(Xg[P[:, 0]], Xg[P[:, 1]]), _pf(Xg[N[:, 0]], Xg[N[:, 1]])]); ytr = np.r_[np.ones(len(P)), np.zeros(len(N))]
    return HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200, max_depth=4, random_state=SEED).fit(Xtr, ytr)
def addon_features(Xg, labs_o, gview, start, ends, Xq, qview, b, S, SQ, conf, lab_q, g_ids, q_ids):
    """matrices (queries x identities): pair model, LDA, view-split, neighbour votes, CRC, exhaustive SIFT, test-to-test SIFT"""
    nq, nid = b.shape; idg = np.repeat(np.arange(nid), np.diff(np.append(start, len(labs_o)))); cand = np.argsort(-b, 1)[:, :STACK_NC]
    out = {n: np.full(b.shape, np.nan) for n in ['pairmax', 'pairmean', 'crc_res', 'crc_mass', 'ex_raw', 'ex_inl']}
    # pair model on each candidate's 3 closest photos
    pm = train_pair_model(Xg, labs_o, gview)
    if pm is not None:
        qa, ga, ca = [], [], []
        for a in range(nq):
            for c in cand[a]:
                ph = start[c] + np.argsort(-S[a, start[c]:ends[c]])[:3]; qa += [a] * len(ph); ga += list(ph); ca += [c] * len(ph)
        qa, ga, ca = np.array(qa), np.array(ga), np.array(ca)
        pp = np.concatenate([pm.predict_proba(_pf(Xq[qa[i:i + 20000]], Xg[ga[i:i + 20000]]))[:, 1] for i in range(0, len(qa), 20000)])
        d = pd.DataFrame(dict(a=qa, c=ca, p=pp)).groupby(['a', 'c'])['p'].agg(['max', 'mean']).reset_index()
        out['pairmax'][d.a, d.c] = d['max']; out['pairmean'][d.a, d.c] = d['mean']
    # LDA projection learned to separate the gallery animals
    lda = LinearDiscriminantAnalysis(n_components=min(100, nid - 1)).fit(Xg[:, :300], idg); Lq = lda.transform(Xq[:, :300]); Lg = lda.transform(Xg[:, :300])
    Lq /= np.linalg.norm(Lq, axis=1, keepdims=True); Lg /= np.linalg.norm(Lg, axis=1, keepdims=True); SL = Lq @ Lg.T
    out['ldamax'] = np.maximum.reduceat(SL, start, axis=1); Lc = np.add.reduceat(Lg, start, 0); Lc /= np.linalg.norm(Lc, axis=1, keepdims=True); out['ldacen'] = Lq @ Lc.T
    # best match among same-view and among other-view photos, and votes among the 10 nearest gallery photos
    out['samev'] = np.full(b.shape, -1.0); out['diffv'] = np.full(b.shape, -1.0)
    for a in range(nq):
        same = gview == qview[a]
        out['samev'][a] = np.maximum.reduceat(np.where(same, S[a], -1.0), start); out['diffv'][a] = np.maximum.reduceat(np.where(~same, S[a], -1.0), start)
    nn10 = np.argsort(-S, 1)[:, :10]; out['vote10'] = np.zeros(b.shape); np.add.at(out['vote10'], (np.repeat(np.arange(nq), 10), idg[nn10].ravel()), 1)
    # collaborative representation: ridge reconstruction of the query from the photos of its 20 best candidates
    Zg, Zq = Xg[:, :K_CRC_DIM], Xq[:, :K_CRC_DIM]
    for a in range(nq):
        cs = cand[a][:20]; cols, owner = [], []
        for c in cs:
            ph = start[c] + np.argsort(-(Zg[start[c]:ends[c]] @ Zq[a]))[:K_CRC_PHOTOS]; cols += list(ph); owner += [c] * len(ph)
        Dm = Zg[cols].T; owner = np.array(owner); al = np.linalg.solve(Dm.T @ Dm + K_CRC_LAM * np.eye(Dm.shape[1]), Dm.T @ Zq[a])
        for c in cs:
            m = owner == c; out['crc_res'][a, c] = np.linalg.norm(Zq[a] - Dm[:, m] @ al[m]); out['crc_mass'][a, c] = np.abs(al[m]).sum() / (np.abs(al).sum() + 1e-9)
    # exhaustive SIFT: top candidates against up to 10 of their photos
    for a in range(nq):
        for c in cand[a][:K_EX_TOP]:
            ph = start[c] + np.argsort(-S[a, start[c]:ends[c]])[:K_EX_PHOTOS]; bi = br = 0
            for p in ph:
                bi = max(bi, match_pair(q_ids[a], g_ids[p])); br = max(br, RAW_CACHE.get((q_ids[a], g_ids[p]), 0))
            out['ex_inl'][a, c] = bi; out['ex_raw'][a, c] = br
    # test-to-test SIFT: keypoint matches with the 10 most similar other queries; support for the candidates those queries are confidently assigned to
    out['qs_raw'] = np.zeros(b.shape); out['qs_inl'] = np.zeros(b.shape); out['qs_prop'] = b.copy()
    nbq = np.argsort(-SQ, 1)[:, :K_QS_K]
    for a in range(nq):
        w = []
        for j in nbq[a]:
            n2 = match_pair(q_ids[a], q_ids[j]); n1 = RAW_CACHE.get((q_ids[a], q_ids[j]), 0); w.append(max(n2 - 3, 0))
            if conf[j]: out['qs_raw'][a, lab_q[j]] = max(out['qs_raw'][a, lab_q[j]], n1); out['qs_inl'][a, lab_q[j]] = max(out['qs_inl'][a, lab_q[j]], n2)
        w = np.array(w, float)
        if w.sum() > 0: out['qs_prop'][a] = (w[:, None] * b[nbq[a]]).sum(0) / w.sum()
    return out


# [Himanshu] v3k.5: shortlist specialist. Known leopards whose animal misses the top 20 are mostly animals with 1-2 gallery photos,
# usually from another side; a max-over-photos score is biased against them. A LightGBM classifier scores the 150 best animals of a
# base+LDA rank fusion with every channel (base, LDA, MLP, plain similarity, best same-view / other-view photo, gallery size, view
# coverage, ranks); its top SL_UNION_K animals join the candidate union and its probability is a ranker feature.
SL_POOL = 150
SL_FEATS = ['b', 'lda', 'mlp', 'glob', 'samev', 'diffv', 'r_b', 'r_lda', 'r_mlp', 'r_glob', 'r_fus', 'nimg', 'nview', 'has_view', 'q_top1']
# v3k.8b: LNBNN removed from the specialist again (v3k.7 on the leaderboard: specialist weight 26% -> 63%, new-first 41.7% -> 46.1%, score 0.850 -> 0.833)
def sl_feats(gal, query, score, res, mlp, truth=None):
    """per species: (query index, candidate index, features, label) for the SL_POOL best animals of the base+LDA fusion"""
    out = {}; Xg_all = X(gal)
    for sp, (qi, uniq, b) in score.items():
        gi = np.where(gal['species'].to_numpy() == sp)[0]; labs = gal['identity'].to_numpy()[gi]; order = np.argsort(labs, kind='stable')
        _, start = np.unique(labs[order], return_index=True); nid = len(start); idg = np.repeat(np.arange(nid), np.diff(np.append(start, len(labs))))
        Xg = Xg_all[gi][order]; Xq = X(query.iloc[qi]); gview = gal['viewpoint'].fillna('missing').to_numpy()[gi][order]; qview = query['viewpoint'].fillna('missing').to_numpy()[qi]
        S = Xq @ Xg.T
        lda = LinearDiscriminantAnalysis(n_components=min(100, nid - 1)).fit(Xg[:, :300], idg); Lq = lda.transform(Xq[:, :300]); Lg = lda.transform(Xg[:, :300])
        Lq /= np.linalg.norm(Lq, axis=1, keepdims=True); Lg /= np.linalg.norm(Lg, axis=1, keepdims=True)
        Lc = np.add.reduceat(Lg, start, 0); Lc /= np.linalg.norm(Lc, axis=1, keepdims=True); LD = np.maximum.reduceat(Lq @ Lg.T, start, axis=1) + 0.5 * (Lq @ Lc.T)
        samev = np.full(b.shape, -1.0); diffv = np.full(b.shape, -1.0)
        for v in np.unique(qview):
            qq = np.flatnonzero(qview == v); m_same = gview == v
            samev[qq] = np.maximum.reduceat(np.where(m_same[None], S[qq], -1.0), start, axis=1); diffv[qq] = np.maximum.reduceat(np.where(~m_same[None], S[qq], -1.0), start, axis=1)
        nimg = np.bincount(idg, minlength=nid); nview = np.array([len(set(gview[idg == c])) for c in range(nid)])
        rk = lambda a: np.argsort(np.argsort(-a, 1), 1) + 1
        rb, rl, rm, rg = rk(b), rk(LD), rk(mlp[sp]), rk(res[sp][2]); rf = rk(1 / (60 + rb) + 1 / (60 + rl))
        qa, ca = np.where(rf <= min(SL_POOL, nid))
        F = pd.DataFrame(dict(b=b[qa, ca], lda=LD[qa, ca], mlp=mlp[sp][qa, ca], glob=res[sp][2][qa, ca], samev=samev[qa, ca], diffv=diffv[qa, ca],
                              r_b=rb[qa, ca], r_lda=rl[qa, ca], r_mlp=rm[qa, ca], r_glob=rg[qa, ca], r_fus=rf[qa, ca], nimg=nimg[ca], nview=nview[ca],
                              has_view=(samev[qa, ca] > -1).astype(int), q_top1=b.max(1)[qa]))
        if USE_LNBNN and sp not in LN: F['lnb'] = np.nan; F['r_lnb'] = np.nan; F['q_lnb1'] = np.nan
        if USE_LNBNN and sp in LN:   # v3k.6: LNBNN lifts the specialist's recovery of missed leopards from 36% to 50% in local tests
            LNBs = lnbnn_matrix(sp, query['id'].astype(str).to_numpy()[qi], gal['id'].astype(str).to_numpy()[gi][order], labs[order], uniq)
            F['lnb'] = LNBs[qa, ca]; F['r_lnb'] = rk(LNBs)[qa, ca]; F['q_lnb1'] = LNBs.max(1)[qa]
        F['a'] = qa; F['c'] = ca; F['sp'] = sp
        if truth is not None: F['y'] = (uniq[ca] == truth[qi][qa]).astype(int); F['grp'] = query['identity'].to_numpy()[qi][qa]
        out[sp] = (F, b.shape)
    return out
def sl_model(F):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              verbose=-1, random_state=SEED).fit(F[SL_FEATS], F['y'])
def sl_matrix(F, shape, p):
    M_ = np.zeros(shape); M_[F['a'].to_numpy(), F['c'].to_numpy()] = p; return M_

def stack_rows(gal, query, score, res, inl, raw, mlp, tau, truth=None, qid0=0, slp=None):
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
        # [Himanshu] v3i: test-to-test evidence. EXP: best similarity to another query confidently assigned to this candidate;
        # PROPS: the candidate's score averaged over the query's 10 most similar other queries (weights = similarity above 0.1)
        SQ = Xq @ Xq.T; np.fill_diagonal(SQ, -9); conf = top >= tau[sp]; lab_q = b.argmax(1)
        EXP = np.full(b.shape, -1.0)
        for j in np.where(conf)[0]: EXP[:, lab_q[j]] = np.maximum(EXP[:, lab_q[j]], SQ[:, j])
        nbr = np.argsort(-SQ, 1)[:, :T2T_K]; wq = np.take_along_axis(SQ, nbr, 1); wq = np.where(wq > T2T_THR, wq, 0)
        wq = wq / np.maximum(wq.sum(1, keepdims=True), 1e-9); PROPS = np.einsum('qk,qkc->qc', wq, b[nbr])
        if USE_SUP:   # v3k.14.4: sibling support -- how strongly the query's 10 nearest other queries (weighted 1/rank, no similarity threshold)
            # vote for each candidate (their top animal) vs for new_individual (their best base score below tau)
            _nbS = np.argsort(-SQ, 1)[:, :SUP_K]; _wS = 1.0 / np.arange(1, SUP_K + 1); _topS = b.argmax(1); _newS = b.max(1) < tau[sp]
            SUPM = np.zeros(b.shape); SUPN = np.zeros(len(qi))
            for _i in range(len(qi)):
                for _r, _j in enumerate(_nbS[_i]):
                    if _newS[_j]: SUPN[_i] += _wS[_r]
                    else: SUPM[_i, _topS[_j]] += _wS[_r]
            SUPM /= _wS.sum(); SUPN /= _wS.sum(); SUPT = SUPM.max(1)
        # Mutual query graph: isolated queries retain their original scores.
        if USE_DIFFUSION:
            A = csr_matrix((wq.ravel(), (np.repeat(np.arange(len(qi)), nbr.shape[1]), nbr.ravel())), shape=(len(qi),len(qi)))
            A = A.multiply(A.T.sign()).tocsr(); sums = np.asarray(A.sum(1)).ravel()
            A = A.multiply((1 / np.maximum(sums, 1e-9))[:,None]).tocsr()
            DIFF = b.copy()
            for _ in range(DIFF_STEPS):
                DIFF = (1-DIFF_ALPHA)*b + DIFF_ALPHA*(A @ DIFF)
                DIFF[sums == 0] = b[sums == 0]
        if USE_RECIPROCAL:
            REC = reciprocal_scores(Xq, Xg, start)
        if USE_VIEW:
            shape = b.shape
            VM = {key: np.full(shape, np.nan, dtype=np.float32) for key in ['view_max','view_top2','view_cen','other_max']}
            VM['view_count'] = np.zeros(shape, dtype=np.float32)
            for c, (lo, hi) in enumerate(zip(start, ends)):
                for v in np.unique(qview):
                    if v == 'missing': continue
                    qq = np.flatnonzero(qview == v); gg = np.flatnonzero(gview[lo:hi] == v) + lo
                    other = np.flatnonzero((gview[lo:hi] != v) & (gview[lo:hi] != 'missing')) + lo
                    if len(other): VM['other_max'][qq,c] = S[np.ix_(qq,other)].max(1)
                    if not len(gg): continue
                    block = S[np.ix_(qq,gg)]
                    VM['view_max'][qq,c] = block.max(1)
                    VM['view_top2'][qq,c] = np.sort(block,axis=1)[:,-2:].mean(1)
                    center = Xg[gg].mean(0); center /= max(np.linalg.norm(center),1e-12)
                    VM['view_cen'][qq,c] = Xq[qq] @ center
                    VM['view_count'][qq,c] = len(gg)
        LNB = None
        if USE_LNBNN and sp in LN:   # v3k.6
            LNB = lnbnn_matrix(sp, query['id'].astype(str).to_numpy()[qi], gal['id'].astype(str).to_numpy()[gi][order], labs[order], uniq)
            IDN_G = lnbnn_ident(sp, gal['id'].astype(str).to_numpy()[gi][order], labs[order], uniq) if USE_LGEO else None   # v3k.8
            LNBn = LNB / np.maximum(np.array([len(SIFT_DESC.get(str(i), [])) for i in query['id'].to_numpy()[qi]], np.float32), 1)[:, None]
        tr = None if truth is None else truth[qi]; qids = query['id'].to_numpy()[qi]
        SLP = None if slp is None else slp.get(sp)   # v3k.5: shortlist specialist probabilities (queries x animals)
        AD = addon_features(Xg, labs[order], gview, start, ends, Xq, qview, b, S, SQ, conf, lab_q, gal['id'].astype(str).to_numpy()[gi][order], query['id'].astype(str).to_numpy()[qi])   # v3k
        GF = graph_features(SQ, S, b, start, tau[sp]) if USE_GRAPH_V3L else None   # v3k.10 (Lakshay's v3l)
        LLRM = llr_feats(Xg, np.searchsorted(uniq, labs[order]), gview, Xq, qview, S, len(uniq)) if (USE_LLR and sp in LLR_SPECIES) else None   # v3k.13
        HYRM = PVM = None
        if USE_HYR:   # v3k.14: re-ranking evidence for hyenas (pair-model evidence only if USE_PV)
            _t14 = time.time(); PVM = pv_feats(Xg, np.searchsorted(uniq, labs[order]), gview, Xq, qview, b, S) if USE_PV else None
            if sp in HYR_SPECIES: HYRM = hyr_feats(Xg, np.searchsorted(uniq, labs[order]), Xq, len(uniq))
            print(f'v3k.14 evidence for {sp}: {len(Xq)} queries in {round(time.time() - _t14)} s', flush=True)
        LGB = TW = None
        if LNB is not None and USE_LGEO and USE_TWIN:   # v3k.9
            LGB, TW = twin_feats(sp, query['id'].astype(str).to_numpy()[qi], IDN_G, b, SQ)
        for a in range(len(qi)):
            o = np.sort(b[a])[::-1]; r_ = _row(qids[a])
            _supq = dict(sup_new=float(SUPN[a]), sup_topc=float(SUPT[a])) if USE_SUP else {}   # v3k.14.4
            q = dict(qid=qcount, qrow=qi[a], sp=int(sp == 'leopard'), q_top1=o[0], q_mar=o[0] - o[1], q_glob1=st['glob'][a].max(), q_dens=dens[a], q_mlp1=mlp[sp][a].max(),
                     q_inl1=inl[sp][a].max(), q_raw1=raw[sp][a].max(), q_recon=_recon[r_], q_norm=_rawn[r_], q_nkp=len(SIFT_XY.get(str(qids[a]), [])), q_decoy=dec[a])
            if LNB is not None: o_l = np.sort(LNB[a])[::-1]; q.update(q_lnb1=float(o_l[0]), q_lnb_mar=float(o_l[0] - (o_l[1] if len(o_l) > 1 else 0.0)))   # v3k.6
            base_candidates = np.argsort(-b[a])[:STACK_NC]
            candidates = base_candidates
            if USE_UNION:
                extra = [(PROPS[a],15), (EXP[a],15), (mlp[sp][a],15), (st['rawcos'][a],10)]
                if USE_LDA_UNION: extra.append((AD['ldamax'][a] + 0.5 * AD['ldacen'][a], LDA_UNION_K))   # v3k.4: LDA puts 24% of the missed leopards in its own top 20
                if SLP is not None: extra.append((SLP[a], SL_UNION_K))   # v3k.5: shortlist specialist
                if LNB is not None: extra.append((np.where(LNB[a] > 0, LNB[a], np.nan), LNB_K))   # v3k.6: LNBNN candidates
                if USE_DIFFUSION: extra.append((DIFF[a],15))
                if USE_RECIPROCAL: extra.append((REC[a],15))
                if USE_VIEW: extra.append((VM['view_max'][a],15))
                additions = [base_candidates]
                for values, k in extra:
                    valid = np.isfinite(values)
                    if values is extra[1][0]: valid &= values > -1
                    if USE_RECIPROCAL and values is extra[-(2 if USE_VIEW else 1)][0]: valid &= values > 0
                    if np.all(values == 0): continue
                    ix = np.flatnonzero(valid)
                    additions.append(ix[np.argsort(-values[ix])[:k]])
                candidates = np.unique(np.concatenate(additions))
            GEO = None
            if LNB is not None and USE_LGEO:   # v3k.8: geometry-checked distinctive matches for this query's candidates
                GEO = lgeo_one(qids[a], IDN_G, candidates, len(uniq)); _gs = sorted([x[0] for x in GEO.values()], reverse=True) + [0.0, 0.0]
                q.update(q_lgeo1=_gs[0], q_lgeo_mar=_gs[0] - _gs[1], q_lgeo_cnt=sum(x[1] >= 6 for x in GEO.values()))
            TWF = None
            if TW is not None:   # v3k.9: chain query -verified- twin -verified- animal, and the twin's base score
                TWF = {int(c): (max([min(x[0], LGB[bq].get(int(c), (0.0,))[0]) for bq, x in TW[a].items()] + [0.0]),
                                max([b[bq, c] for bq in TW[a]] + [-1.0])) for c in candidates}
                q.update(q_tt_n=len(TW[a]), q_tt_best=max([x[0] for x in TW[a].values()] + [0.0]))
            for c in candidates:
                rows.append(dict(q, is_new=0, cand=uniq[c], lab=int(tr is not None and uniq[c] == tr[a]), v3b=b[a, c], rel=b[a, c] - o[0], rank_v3b=Rv[a, c], rank_glob=Rg[a, c],
                                 **{f'c_{n}': st[n][a, c] for n in ['max', 'top2', 'top3', 'top5', 'cen', 'rawcos', 'gap', 'glob']},
                                 nimg=np.log(nimg[c]), nview=len(views[c]), sameview=int(qview[a] in views[c]), mlp=mlp[sp][a, c], rank_mlp=Rm[a, c], inl=inl[sp][a, c], raw=raw[sp][a, c],
                                 exp=EXP[a, c], prop=PROPS[a, c], exp_rel=EXP[a, c] - o[0], prop_rel=PROPS[a, c] - b[a, c],
                                 **{n: AD[n][a, c] for n in ['pairmax', 'pairmean', 'ldamax', 'ldacen', 'samev', 'diffv', 'vote10', 'crc_res', 'crc_mass', 'ex_raw', 'ex_inl', 'qs_raw', 'qs_inl']},
                                 qs_prop_rel=AD['qs_prop'][a, c] - b[a, c],
                                 **(dict(_supq, sup_c=SUPM[a, c], sup_ratio=(SUPM[a, c] + 0.05) / (SUPN[a] + 0.05), sup_diff=SUPM[a, c] - SUPN[a]) if USE_SUP else {}),   # v3k.14.4
                                 **({'sl_p': SLP[a, c], 'sl_rel': SLP[a, c] - SLP[a].max()} if SLP is not None else {}),
                                 **({'lnb': LNB[a, c], 'lnb_n': LNBn[a, c], 'lnb_rank': int((LNB[a] > LNB[a, c]).sum())} if LNB is not None else {}),
                                 **(dict(zip(LGEO_NAMES, GEO.get(int(c), (0.0, 0, 0.0, 0.0, np.nan, np.nan)))) if GEO is not None else {}),
                                 **(dict(tt_geo=TWF[int(c)][0], tt_bsc=TWF[int(c)][1]) if TWF is not None else {}),
                                 **({key: mat[a, c] for key, mat in GF.items()} if GF is not None else {}),
                                 **({key: mat[a, c] for key, mat in LLRM.items()} if LLRM is not None else {}),
                                 **({key: mat[a, c] for key, mat in HYRM.items()} if HYRM is not None else {}),
                                 **({key: mat[a, c] for key, mat in PVM.items()} if PVM is not None else {}),
                                 **({'diff': DIFF[a,c]} if USE_DIFFUSION else {}),
                                 **({'recip': REC[a,c]} if USE_RECIPROCAL else {}),
                                 **({key: mat[a,c] for key,mat in VM.items()} if USE_VIEW else {})))
            if tr is not None and tr[a] != 'new_individual':
                true_idx = np.flatnonzero(uniq == tr[a])
                if len(true_idx):
                    c = true_idx[0]
                    RETRIEVAL_LOG.append(dict(species=sp, view=('unknown' if qview[a]=='missing' else 'same' if qview[a] in views[c] else 'cross'), base_rank=int(Rv[a,c])+1, union_hit=int(c in candidates)))
            rows.append(dict(q, is_new=1, cand='new_individual', lab=int(tr is not None and tr[a] == 'new_individual'),
                             **(dict(_supq, sup_ratio=(SUPN[a] + 0.05) / (SUPT[a] + 0.05), sup_diff=SUPN[a] - SUPT[a]) if USE_SUP else {})))   # v3k.14.4
            qcount += 1
    df = pd.DataFrame(rows); g_ = df.groupby('qid')
    # v3k: each candidate relative to the best candidate of the same query
    df['pair_rel'] = df['pairmax'] - g_['pairmax'].transform('max'); df['q_pair1'] = g_['pairmax'].transform('max')
    df['ex_inl_rel'] = df['ex_inl'] - g_['ex_inl'].transform('max'); df['ex_raw_rel'] = df['ex_raw'] - g_['ex_raw'].transform('max'); df['q_exinl1'] = g_['ex_inl'].transform('max')
    df['crc_res_rel'] = g_['crc_res'].transform('min') - df['crc_res']; df['crc_mass_rel'] = df['crc_mass'] - g_['crc_mass'].transform('max')
    df['qs_inl_rel'] = df['qs_inl'] - g_['qs_inl'].transform('max')
    if USE_LNBNN:   # v3k.6 (hyena rows have no LNBNN values)
        for _c in ['lnb', 'lnb_n', 'lnb_rank', 'q_lnb1', 'q_lnb_mar']:
            if _c not in df: df[_c] = np.nan
        df['lnb_rel'] = df['lnb'] - df['q_lnb1']
    if USE_LNBNN and USE_LGEO:   # v3k.8 (hyena rows: NaN)
        for _c in LGEO_NAMES + ['q_lgeo1', 'q_lgeo_mar', 'q_lgeo_cnt']:
            if _c not in df: df[_c] = np.nan
        g_ = df.groupby('qid')
        for _c in ['lgeo', 'lgeo_n', 'lgeo_cov']: df[_c + '_rel'] = df[_c] - g_[_c].transform('max')
    if USE_LLR:   # v3k.13 (leopard rows: NaN)
        for _c in ['llr_sum', 'llr_max', 'llr_neg']:
            if _c not in df: df[_c] = np.nan
        g_ = df.groupby('qid')
        for _c in ['llr_sum', 'llr_max', 'llr_neg']: df[_c + '_rel'] = df[_c] - g_[_c].transform('max')
    if USE_HYR:   # v3k.14 (re-ranking columns: leopard rows NaN; pair-model columns: candidates outside the base top 20 NaN)
        for _c in HYR_BASE + PV_BASE:
            if _c not in df: df[_c] = np.nan
        g_ = df.groupby('qid')
        for _c in HYR_BASE + PV_BASE: df[_c + '_rel'] = df[_c] - g_[_c].transform('max')
    if USE_SUP:   # v3k.14.4: RAPID-style confidence -- second-best / best ratio per query, for the base score, LNBNN and geometry
        for _s1, _m, _n in [('q_top1', 'q_mar', 'ratio_top1'), ('q_lnb1', 'q_lnb_mar', 'ratio_lnb1'), ('q_lgeo1', 'q_lgeo_mar', 'ratio_lgeo1')]:
            if _s1 in df and _m in df: _v = df[_s1].astype(float); df[_n] = np.where(_v > 0, (_v - df[_m].astype(float)) / _v.where(_v != 0, np.nan), np.nan)
            else: df[_n] = np.nan
    if USE_LNBNN and USE_LGEO and USE_TWIN:   # v3k.9 (hyena rows: NaN)
        for _c in ['tt_geo', 'tt_bsc', 'q_tt_n', 'q_tt_best']:
            if _c not in df: df[_c] = np.nan
        g_ = df.groupby('qid')
        for _c in ['tt_geo', 'tt_bsc']: df[_c + '_rel'] = df[_c] - g_[_c].transform('max')
    return df, qcount
RETRIEVAL_LOG = []   # v3k.3: where the true animal sits for known validation queries

STACK_FEATS = ['is_new', 'v3b', 'rel', 'rank_v3b', 'rank_glob', 'c_max', 'c_top2', 'c_top3', 'c_top5', 'c_cen', 'c_rawcos', 'c_gap', 'c_glob', 'nimg', 'nview', 'sameview',
               'mlp', 'rank_mlp', 'inl', 'raw', 'sp', 'q_top1', 'q_mar', 'q_glob1', 'q_dens', 'q_mlp1', 'q_inl1', 'q_raw1', 'q_recon', 'q_norm', 'q_nkp', 'q_decoy',
               'exp', 'prop', 'exp_rel', 'prop_rel',
               'pairmax', 'pairmean', 'pair_rel', 'q_pair1', 'ldamax', 'ldacen', 'samev', 'diffv', 'vote10',
               'ex_raw', 'ex_inl', 'ex_inl_rel', 'ex_raw_rel', 'q_exinl1', 'crc_res', 'crc_mass', 'crc_res_rel', 'crc_mass_rel',
               'qs_raw', 'qs_inl', 'qs_inl_rel', 'qs_prop_rel']   # v3k
if USE_VIEW: STACK_FEATS += ['view_max','view_top2','view_cen','other_max','view_count']   # v3k.3
if USE_DIFFUSION: STACK_FEATS += ['diff']
if USE_RECIPROCAL: STACK_FEATS += ['recip']
if USE_SL and SL_AS_FEATURE: STACK_FEATS += ['sl_p', 'sl_rel']   # v3k.5 (v3k.16: off)
if USE_LNBNN: STACK_FEATS += ['lnb', 'lnb_n', 'lnb_rank', 'lnb_rel', 'q_lnb1', 'q_lnb_mar']   # v3k.6
if USE_GRAPH_V3L: STACK_FEATS += GRAPH_FEATS   # v3k.10
if USE_LLR: STACK_FEATS += ['llr_sum', 'llr_max', 'llr_neg', 'llr_sum_rel', 'llr_max_rel', 'llr_neg_rel']   # v3k.13
if USE_LNBNN and USE_LGEO and USE_TWIN: STACK_FEATS += ['tt_geo', 'tt_bsc', 'tt_geo_rel', 'tt_bsc_rel', 'q_tt_n', 'q_tt_best']   # v3k.9: +0.0012 on all 3 splits locally
if USE_LNBNN and USE_LGEO: STACK_FEATS += LGEO_NAMES + ['lgeo_rel', 'lgeo_n_rel', 'lgeo_cov_rel', 'q_lgeo1', 'q_lgeo_mar', 'q_lgeo_cnt']   # v3k.8: +0.0022 on all 3 splits locally
STACK_LEAVES = 7            # v3h: simpler trees (7 leaves beat 15 on all three local splits)
STACK_BAG = 5               # v3h: number of rankers (different seeds) whose per-query ranks are averaged
def new_ranker(seed=SEED):
    return lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.05, num_leaves=STACK_LEAVES, min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, lambdarank_truncation_level=5, verbose=-1, random_state=seed)
class BaggedRanker:
    """STACK_BAG rankers with different seeds; predict() returns, for every row, the mean of its within-query rank (0..1) over the rankers"""
    def __init__(self, models): self.models = models
    def predict(self, X, qid):
        return np.mean([pd.Series(m.predict(X)).groupby(np.asarray(qid)).rank(pct=True).to_numpy() for m in self.models], axis=0)
class MixRanker(BaggedRanker):
    """v3k.4: LightGBM rankers and XGBoost rankers; each family's within-query ranks are averaged, then the two families are averaged with equal weight"""
    def __init__(self, models, xmodels): self.models = models; self.xmodels = xmodels
    def predict(self, X, qid):
        lg = BaggedRanker.predict(self, X, qid)
        if not self.xmodels: return lg
        xg = np.mean([pd.Series(m.predict(X)).groupby(np.asarray(qid)).rank(pct=True).to_numpy() for m in self.xmodels], axis=0)
        return 0.5 * lg + 0.5 * xg
def fit_ranker(T):
    T = T.sort_values('qid', kind='stable'); grp = T.groupby('qid', sort=False).size().to_numpy()
    lgbs = [new_ranker(SEED + s).fit(T[STACK_FEATS], T['lab'], group=grp) for s in range(STACK_BAG)]
    xgbs = []
    if USE_XGB:
        import xgboost as xgb
        xgbs = [xgb.XGBRanker(objective='rank:ndcg', n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              lambdarank_num_pair_per_sample=8, random_state=SEED + s).fit(T[STACK_FEATS].astype(np.float32), T['lab'], group=grp) for s in range(XGB_BAG)]
    return MixRanker(lgbs, xgbs)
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
# --- [Himanshu] v3k.5: shortlist specialist, out-of-fold on the matched splits (grouped by animal), then one model on all splits for the test ---
SLP_SPLITS = [None] * len(stack_splits); sl_final = None
if USE_SL:
    SLF = []
    for k, ((g_, v_), p) in enumerate(zip(stack_splits, stack_parts)):
        for sp, (F, shape) in sl_feats(g_, v_, p[0], p[1], p[4], truth=v_['truth'].to_numpy()).items(): F['split'] = k; F['shape0'] = shape[0]; F['shape1'] = shape[1]; SLF.append(F)
    SLF = pd.concat(SLF, ignore_index=True); SLF['p'] = 0.0
    for trn, tst in GroupKFold(5).split(SLF, SLF['y'], SLF['grp']):
        SLF.loc[SLF.index[tst], 'p'] = sl_model(SLF.iloc[trn]).predict_proba(SLF.iloc[tst][SL_FEATS])[:, 1]
    SLP_SPLITS = [{sp: sl_matrix(d, (int(d.shape0.iloc[0]), int(d.shape1.iloc[0])), d['p'].to_numpy()) for sp, d in SLF[SLF.split == k].groupby('sp')} for k in range(len(stack_splits))]
    pos = SLF[SLF.y == 1].copy(); pos['r_sl'] = SLF.groupby(['split', 'sp', 'a'])['p'].rank(ascending=False, method='first').reindex(pos.index)
    for sp, d in pos.groupby('sp'):
        print(f'v3k.5 shortlist ({sp}, known queries whose animal is in the pool): top 20 by base {np.mean(d.r_b <= 20):.4f} | by specialist {np.mean(d.r_sl <= 20):.4f} | top 40: {np.mean(d.r_b <= 40):.4f} vs {np.mean(d.r_sl <= 40):.4f}')
    sl_final = sl_model(SLF)
TS, qc = [], 0
for k, ((g_, v_), p) in enumerate(zip(stack_splits, stack_parts)):
    T_, qc = stack_rows(g_, v_, *p, stack_tau, truth=v_['truth'].to_numpy(), qid0=qc, slp=SLP_SPLITS[k]); T_['split'] = k; T_['group'] = v_['identity'].to_numpy()[T_['qrow'].to_numpy()]; TS.append(T_)
TS = pd.concat(TS, ignore_index=True); print('ranker training rows', len(TS), '| queries', TS.qid.nunique())

# Known-query retrieval ceiling (pooled over matched splits).
D = pd.DataFrame(RETRIEVAL_LOG)
if len(D):
    for k in [5,20,50,100]: D[f'recall@{k}'] = D.base_rank <= k
    print(D.groupby(['species','view'])[[f'recall@{k}' for k in [5,20,50,100]]+['union_hit']].mean().round(4))

# --- [Himanshu] v3f: identity-disjoint cross-validation: ranker vs the base score with tau ---
TS['base'] = np.where(TS.is_new == 1, TS.sp.map({0: stack_tau['hyena'], 1: stack_tau['leopard']}), TS.v3b)
TS['pred'] = 0.0; qg = TS.groupby('qid')['group'].first()
for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
    tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
cv_base, cv_stack = map_from(TS, 'base'), map_from(TS, 'pred')
for k in range(len(STACK_SEEDS)):
    d = TS[TS.split == k]; print(f'  matched split {k}: base {map_from(d, "base"):.4f} | ranker {map_from(d, "pred"):.4f}')
print(f'cross-validated MAP@5: base score {cv_base:.4f} | ranker {cv_stack:.4f} | gain {cv_stack - cv_base:+.4f}')
if USE_GRAPH_V3L:   # v3k.10: paired check on the same folds -- keep Lakshay's graph features only if they help on every matched split
    _all = list(STACK_FEATS); STACK_FEATS = [f for f in _all if f not in GRAPH_FEATS]; TS['pred_ng'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred_ng'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
    _d = [map_from(TS[TS.split == k], 'pred') - map_from(TS[TS.split == k], 'pred_ng') for k in range(len(STACK_SEEDS))]
    _keep = min(_d) > 0 and (cv_stack - map_from(TS, 'pred_ng')) >= 0.0005
    print(f'v3k.10 graph features: with {cv_stack:.4f} | without {map_from(TS, "pred_ng"):.4f} | per split', [round(x, 4) for x in _d], '| keep:', _keep)
    if _keep: STACK_FEATS = _all
    else: USE_GRAPH_V3L = False; TS['pred'] = TS['pred_ng']; cv_stack = map_from(TS, 'pred')
if USE_SL and SL_AS_FEATURE:   # v3k.14: specialist self-check. In v3k.11 and v3k.13 the specialist was the 2nd-largest ranker input (sl_p gain 0.17-0.23; 0.63 in v3k.7)
    # yet removing it helped CV (-0.0005, -0.0009). Keep its two ranker features only if they help on every matched split (its candidates stay either way).
    _SLF_COLS = ['sl_p', 'sl_rel']; _all = list(STACK_FEATS); STACK_FEATS = [f for f in _all if f not in _SLF_COLS]; TS['pred_nsl'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred_nsl'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
    _d = [map_from(TS[TS.split == k], 'pred') - map_from(TS[TS.split == k], 'pred_nsl') for k in range(len(STACK_SEEDS))]
    _keep = min(_d) > 0 and (cv_stack - map_from(TS, 'pred_nsl')) >= 0.0005
    print(f'v3k.14 specialist features: with {cv_stack:.4f} | without {map_from(TS, "pred_nsl"):.4f} | per split', [round(x, 4) for x in _d], '| keep:', _keep)
    if _keep: STACK_FEATS = _all
    else: TS['pred'] = TS['pred_nsl']; cv_stack = map_from(TS, 'pred')
if USE_SUP:   # v3k.14.4: keep the sibling-support features only if they help overall and no split drops by more than 0.0005
    for _c in SUP_FEATS:
        if _c not in TS: TS[_c] = np.nan
    _base_feats = list(STACK_FEATS); STACK_FEATS = _base_feats + SUP_FEATS; TS['pred_sup'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred_sup'] = fit_ranker(tr_).predict(TS.loc[te_, STACK_FEATS], TS.loc[te_, 'qid'])
    _d = [map_from(TS[TS.split == k], 'pred_sup') - map_from(TS[TS.split == k], 'pred') for k in range(len(STACK_SEEDS))]
    _g = map_from(TS, 'pred_sup') - cv_stack; _keep = _g > 0 and min(_d) > -0.0005
    print(f'v3k.14.4 sibling-support features: without {cv_stack:.4f} | with {map_from(TS, "pred_sup"):.4f} ({_g:+.4f}) | per split', [round(x, 4) for x in _d], '| keep:', _keep)
    if _keep: TS['pred'] = TS['pred_sup']; cv_stack = map_from(TS, 'pred')
    else: STACK_FEATS = _base_feats; USE_SUP = False
USE_STACK = cv_stack > cv_base
print('use the ranker for the submission:', USE_STACK)
_s3 = TS[TS.split <= 2]; print(f'v3k.16: on matched splits 0-2 only (compare with v3k.14.2 = 0.9262, v3k.14.4, v3k.15.2): base {map_from(_s3, "base"):.4f} | ranker {map_from(_s3, "pred"):.4f}')

# v3k.11: which feature groups help and which hurt -- light ranker (1 seed, LightGBM), same folds, one group removed at a time
FAMILIES = {
    'SIFT inliers/raw': ['inl', 'raw', 'q_inl1', 'q_raw1', 'ex_raw', 'ex_inl', 'ex_inl_rel', 'ex_raw_rel', 'q_exinl1', 'qs_raw', 'qs_inl', 'qs_inl_rel'],
    'LNBNN (v3k.6)': ['lnb', 'lnb_n', 'lnb_rank', 'lnb_rel', 'q_lnb1', 'q_lnb_mar'],
    'geometry (v3k.8)': LGEO_NAMES + ['lgeo_rel', 'lgeo_n_rel', 'lgeo_cov_rel', 'q_lgeo1', 'q_lgeo_mar', 'q_lgeo_cnt'],
    'twins (v3k.9)': ['tt_geo', 'tt_bsc', 'tt_geo_rel', 'tt_bsc_rel', 'q_tt_n', 'q_tt_best'],
    'graph (Lakshay v3l)': GRAPH_FEATS,
    'specialist (v3k.5)': ['sl_p', 'sl_rel'],
    'older test-to-test': ['diff', 'exp', 'prop', 'exp_rel', 'prop_rel', 'qs_prop_rel', 'recip'],
    'MLP embedding': ['mlp', 'rank_mlp', 'q_mlp1'],
    'hyena whole-animal (v3k.13)': ['llr_sum', 'llr_max', 'llr_neg', 'llr_sum_rel', 'llr_max_rel', 'llr_neg_rel'],
}
FAMILIES = {k: [c for c in v if c in STACK_FEATS] for k, v in FAMILIES.items()}; FAMILIES = {k: v for k, v in FAMILIES.items() if v}
def _light_cv(feats):
    p = pd.Series(0.0, index=TS.index)
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))].sort_values('qid', kind='stable'); te_ = TS.qid.isin(set(qg.index[teq]))
        m_ = new_ranker(SEED).fit(tr_[feats], tr_['lab'], group=tr_.groupby('qid', sort=False).size().to_numpy())
        p[te_] = m_.predict(TS.loc[te_, feats])
    TS['_abl'] = p.to_numpy(); return [map_from(TS[TS.split == k], '_abl') for k in range(len(STACK_SEEDS))], map_from(TS, '_abl')
RUN_ABLATION = False   # v3k.16: diagnostic only, skipped to save time
if RUN_ABLATION:
  _t0 = time.time(); _ref_s, _ref = _light_cv(STACK_FEATS)
  print(f'v3k.11 ablation (light ranker, all features {_ref:.4f}); value of each group = MAP with it minus MAP without it:')
  for _fam, _cols in FAMILIES.items():
    _s, _m = _light_cv([f for f in STACK_FEATS if f not in _cols])
    _d = [round(a - b, 4) for a, b in zip(_ref_s, _s)]
    _verdict = 'HELPS' if min(_d) > 0 else ('HURTS' if max(_d) < 0 else 'mixed')
    print(f'  {_fam:22s} ({len(_cols):2d} feats): {_ref - _m:+.4f} | per split {_d} | {_verdict}')
  print(f'v3k.11 ablation done in {round(time.time() - _t0)} s')

# --- [Himanshu] v3k.7: second round of test-to-test evidence from the ranker's own scores ---
# Each query's 10 most similar other queries vote with their round-1 ranker scores (not base scores). On the matched splits only
# neighbours from other cross-validation folds vote, so a vote never comes from a model that saw the query's animal.
# Local test: +0.0015 on all three splits, test-like +0.0023.
USE_ROUND2, R2_K, R2_THR = False, 10, 0.1   # v3k.8b: off (small CV gain, test features built differently from training)
R2_FEATS = ['exp2', 'prop2', 'prop2_rel', 'newnb2']
def fit_ranker_f(T, feats):
    T = T.sort_values('qid', kind='stable'); grp = T.groupby('qid', sort=False).size().to_numpy()
    lgbs = [new_ranker(SEED + s).fit(T[feats], T['lab'], group=grp) for s in range(STACK_BAG)]
    xgbs = []
    if USE_XGB:
        import xgboost as xgb
        xgbs = [xgb.XGBRanker(objective='rank:ndcg', n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                              lambdarank_num_pair_per_sample=8, random_state=SEED + s).fit(T[feats].astype(np.float32), T['lab'], group=grp) for s in range(XGB_BAG)]
    return MixRanker(lgbs, xgbs)
def round2_feats(Tdf, qframe_of, fold_of=None):
    """round-2 columns aligned with Tdf (needs qid, qrow, cand, is_new, pred, sp; split on the matched splits)"""
    out = pd.DataFrame(np.nan, index=Tdf.index, columns=['exp2', 'prop2', 'newnb2'])
    keys = ['split', 'sp'] if 'split' in Tdf.columns else ['sp']
    for key, d in Tdf.groupby(keys):
        qframe = qframe_of(key); info = []
        for q, r in d.groupby('qid', sort=False):
            kn = r[r.is_new == 0]; nw = r[r.is_new == 1]; pn = float(nw['pred'].iloc[0]) if len(nw) else -np.inf
            sc = dict(zip(kn['cand'], kn['pred'])); best = max(sc, key=sc.get) if sc else None
            info.append((q, int(r['qrow'].iloc[0]), sc, best, bool(best is not None and sc[best] > pn), r.index, kn.index, kn['cand'].to_numpy()))
        Xq = X(qframe.iloc[[x[1] for x in info]]); S = Xq @ Xq.T; np.fill_diagonal(S, -9)
        if fold_of is not None:
            fq = np.array([fold_of[x[0]] for x in info]); S[fq[:, None] == fq[None, :]] = -9
        nbr = np.argsort(-S, 1)[:, :R2_K]
        for i, (q, qrow, sc, best, conf, rows_all, rows_kn, cands) in enumerate(info):
            e = np.full(len(cands), -1.0); pr = np.zeros(len(cands)); ws = nn = 0.0
            for j in nbr[i]:
                w = S[i, j]
                if w <= R2_THR: continue
                scj, bj, cj = info[j][2], info[j][3], info[j][4]
                if cj: e = np.where(cands == bj, np.maximum(e, w), e)
                mn = min(scj.values()) if scj else 0.0
                pr += w * np.array([scj.get(c, mn) for c in cands]); ws += w; nn += w * (not cj)
            out.loc[rows_kn, 'exp2'] = e
            if ws > 0: out.loc[rows_kn, 'prop2'] = pr / ws; out.loc[rows_all, 'newnb2'] = nn / ws
    out['prop2_rel'] = out['prop2'] - out.groupby(Tdf['qid'])['prop2'].transform('max')
    return out
if USE_HYR:   # v3k.14: second ranker (all v3k.13 features + re-ranking evidence); its ranks replace the main ranker's for hyena queries only
    HY_FEATS = STACK_FEATS + HYR_FEATS; TS['pred_h'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq])); TS.loc[te_, 'pred_h'] = fit_ranker_f(tr_, HY_FEATS).predict(TS.loc[te_, HY_FEATS], TS.loc[te_, 'qid'])
    TS['pred_c'] = np.where(TS.sp == 0, TS['pred_h'], TS['pred'])
    _d = [map_from(TS[TS.split == k], 'pred_c') - map_from(TS[TS.split == k], 'pred') for k in range(len(STACK_SEEDS))]
    _dh = [map_from(TS[(TS.split == k) & (TS.sp == 0)], 'pred_c') - map_from(TS[(TS.split == k) & (TS.sp == 0)], 'pred') for k in range(len(STACK_SEEDS))]
    _gain = map_from(TS, 'pred_c') - cv_stack
    print(f'v3k.14 hyena ranker: all queries {cv_stack:.4f} -> {map_from(TS, "pred_c"):.4f} ({_gain:+.4f}) | per split', [round(x, 4) for x in _d], '| hyena queries per split', [round(x, 4) for x in _dh])
    USE_HYR = USE_STACK and _gain > 0 and min(_d) > -0.0005
    print('v3k.14 use the hyena ranker for the test:', USE_HYR)

# --- [Himanshu] v3k.16: pass-2 sibling votes ---
# After the ranker's first pass, each query's 10 nearest other queries (weights 1/rank, no similarity threshold) vote again,
# now with the RANKER's top answer (an animal, or new_individual) instead of the base score's. Only the identity of each
# neighbour's top answer is used, never its raw score, so the different score scale of the final model cannot leak in (v3k.7 lesson).
# Local test on top of sibling + ratios: 0.9203 -> 0.9221 (+0.0017; splits +0.0007/+0.0021/+0.0025); a 4-point drift injected
# into the first-pass new_individual share moved pass-2's share by only +0.006.
USE_SUP2, S2_K = True, 10
S2_BASE = ['s2_c', 's2_new', 's2_ratio', 's2_diff', 's2_topc']; S2_FEATS = S2_BASE + [c + '_rel' for c in S2_BASE]
def sup2_feats(Tdf, qframe_of, col='pred'):
    out = pd.DataFrame(np.nan, index=Tdf.index, columns=S2_BASE)
    keys = ['split', 'sp'] if 'split' in Tdf.columns else ['sp']
    w = 1.0 / np.arange(1, S2_K + 1); ws = w.sum()
    for key, d in Tdf.groupby(keys):
        top = d.sort_values(['qid', col], ascending=[True, False], kind='stable').groupby('qid', sort=False).head(1)
        qids = top['qid'].to_numpy(); pos = {q: i for i, q in enumerate(qids)}
        vote = [None if n == 1 else c for n, c in zip(top['is_new'].to_numpy(), top['cand'].to_numpy())]
        Xq = X(qframe_of(key).iloc[top['qrow'].to_numpy()]); S = Xq @ Xq.T; np.fill_diagonal(S, -9)
        nbr = np.argsort(-S, 1)[:, :S2_K]; sup = [dict() for _ in qids]; sn = np.zeros(len(qids))
        for i in range(len(qids)):
            for r, j in enumerate(nbr[i]):
                if vote[j] is None: sn[i] += w[r]
                else: sup[i][vote[j]] = sup[i].get(vote[j], 0.0) + w[r]
        sn /= ws; tc = np.array([max(s.values()) / ws if s else 0.0 for s in sup])
        qi = d['qid'].map(pos).to_numpy(); isn = d['is_new'].to_numpy() == 1; cand = d['cand'].to_numpy()
        sc = np.array([np.nan if n else sup[i].get(c, 0.0) / ws for i, c, n in zip(qi, cand, isn)])
        s_new, s_tc = sn[qi], tc[qi]
        out.loc[d.index, 's2_new'] = s_new; out.loc[d.index, 's2_topc'] = s_tc
        out.loc[d.index, 's2_c'] = np.where(isn, s_new, sc)
        out.loc[d.index, 's2_ratio'] = np.where(isn, (s_new + 0.05) / (s_tc + 0.05), (sc + 0.05) / (s_new + 0.05))
        out.loc[d.index, 's2_diff'] = np.where(isn, s_new - s_tc, sc - s_new)
    for c in S2_BASE: out[c + '_rel'] = out[c] - out.groupby(Tdf['qid'])[c].transform('max')
    return out
def _top_new(df, col):
    s_ = df.sort_values(['qid', col], ascending=[True, False], kind='stable').groupby('qid').head(1).set_index('qid')
    return s_['cand'].where(s_['is_new'] == 0, 'new_individual'), float((s_['is_new'] == 1).mean())
if USE_STACK and USE_SUP2:   # self-check 1 (cross-validation): same folds; keep only if overall gain > 0 and no split drops by more than 0.0005
    _t0 = time.time(); _S2 = sup2_feats(TS, lambda key: stack_splits[key[0]][1])
    for c in S2_FEATS: TS[c] = _S2[c].to_numpy()
    TS['pred_s2'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq]))
        TS.loc[te_, 'pred_s2'] = fit_ranker_f(tr_, STACK_FEATS + S2_FEATS).predict(TS.loc[te_, STACK_FEATS + S2_FEATS], TS.loc[te_, 'qid'])
    _d = [map_from(TS[TS.split == k], 'pred_s2') - map_from(TS[TS.split == k], 'pred') for k in range(len(STACK_SEEDS))]
    cv_s2 = map_from(TS, 'pred_s2'); _g = cv_s2 - cv_stack
    _t1, _ = _top_new(TS, 'pred'); _t2, _ = _top_new(TS, 'pred_s2'); S2_CHG_CV = float((_t1 != _t2.reindex(_t1.index)).mean())
    USE_SUP2 = _g > 0 and min(_d) > -0.0005
    print(f'v3k.16 pass-2 sibling votes: ranker {cv_stack:.4f} -> pass 2 {cv_s2:.4f} ({_g:+.4f}) | per split', [round(x, 4) for x in _d],
          f'| top answer changed on {S2_CHG_CV:.3f} of queries | keep: {USE_SUP2} | {round(time.time() - _t0)} s')
    _s3 = TS[TS.split <= 2]; print(f'v3k.16: on matched splits 0-2 only: ranker {map_from(_s3, "pred"):.4f} | pass 2 {map_from(_s3, "pred_s2"):.4f}')
    if USE_SUP2: CV_FINAL = cv_s2
    else: print('v3k.16: pass 2 NOT used -> predictions from the first-pass ranker')

if USE_STACK and USE_ROUND2:
    fold_of = {}
    for f_, (trq, teq) in enumerate(GroupKFold(5).split(qg, groups=qg.values)):   # same folds as the cross-validation above
        for q in qg.index[teq]: fold_of[q] = f_
    R2 = round2_feats(TS, lambda key: stack_splits[key[0]][1], fold_of)
    for c in R2_FEATS: TS[c] = R2[c].to_numpy()
    TS['pred2'] = 0.0
    for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
        tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq]))
        TS.loc[te_, 'pred2'] = fit_ranker_f(tr_, STACK_FEATS + R2_FEATS).predict(TS.loc[te_, STACK_FEATS + R2_FEATS], TS.loc[te_, 'qid'])
    cv_r2 = map_from(TS, 'pred2')
    for k in range(len(STACK_SEEDS)):
        d = TS[TS.split == k]; print(f'  v3k.7 matched split {k}: ranker {map_from(d, "pred"):.4f} | round 2 {map_from(d, "pred2"):.4f}')
    print(f'v3k.7 round 2: ranker {cv_stack:.4f} -> round 2 {cv_r2:.4f} | gain {cv_r2 - cv_stack:+.4f}')
    USE_ROUND2 = cv_r2 > cv_stack
    print('use round 2 for the submission:', USE_ROUND2)

# --- [Himanshu] v3f: final ranker and test predictions ---
if USE_STACK:
    ranker = fit_ranker(TS)
    imp = pd.Series(np.mean([m.booster_.feature_importance('gain') for m in ranker.models], 0), index=STACK_FEATS); print('ranker feature importance (gain share):', (imp / imp.sum()).sort_values(ascending=False).round(3).head(8).to_dict())
    test_parts = all_scores(train, test); SLP_TEST = None
    if USE_SL:
        SLP_TEST = {sp: sl_matrix(F, shape, sl_final.predict_proba(F[SL_FEATS])[:, 1]) for sp, (F, shape) in sl_feats(train, test, test_parts[0], test_parts[1], test_parts[4]).items()}
    TT, _ = stack_rows(train, test, *test_parts, stack_tau, slp=SLP_TEST)
    TT['pred'] = ranker.predict(TT[STACK_FEATS], TT['qid'])
    if USE_SUP2:   # v3k.16: pass-2 sibling votes on the test -- used only if three safety checks pass, otherwise first-pass predictions exactly
        ranker_s2 = fit_ranker_f(TS, STACK_FEATS + S2_FEATS)
        _S2t = sup2_feats(TT, lambda key: test)
        for c in S2_FEATS: TT[c] = _S2t[c].to_numpy()
        _p2 = ranker_s2.predict(TT[STACK_FEATS + S2_FEATS], TT['qid'])
        # check 1: validation -> test shift of the pass-2 features, in validation standard deviations
        _z = {c: abs(TT[c].mean() - TS[c].mean()) / (TS[c].std() + 1e-9) for c in S2_FEATS if TS[c].notna().any()}
        _zmax = max(_z.values())
        # check 2: share of test queries with new_individual first must stay close to the first pass (v3k.7 went 0.417 -> 0.461)
        _tt = TT[['qid', 'cand', 'is_new', 'pred']].copy(); _tt['p2'] = _p2
        _top1, _new1 = _top_new(_tt, 'pred'); _top2, _new2 = _top_new(_tt, 'p2')
        # check 3: how often pass 2 changes the top answer on test vs in cross-validation
        _chg = float((_top1 != _top2.reindex(_top1.index)).mean())
        print('v3k.16 check 1: pass-2 feature shift (std units):', {k: round(v, 2) for k, v in sorted(_z.items(), key=lambda kv: -kv[1])[:5]})
        print(f'v3k.16 check 2: new_individual first: first pass {_new1:.3f} | pass 2 {_new2:.3f}')
        print(f'v3k.16 check 3: top answer changed by pass 2: cross-validation {S2_CHG_CV:.3f} | test {_chg:.3f}')
        _ok = (_zmax < 0.5) and (abs(_new2 - _new1) <= 0.03) and (_chg <= max(2 * S2_CHG_CV, S2_CHG_CV + 0.02))
        if _ok: TT['pred'] = _p2; TT['pred_p2'] = _p2; print(f'v3k.16: all checks passed -> test predictions from pass 2')
        else: USE_SUP2 = False; print('v3k.16: a safety check FAILED -> pass 2 NOT used; predictions from the first-pass ranker (check 1 < 0.5, check 2 within 0.03, check 3 within 2x CV)')
    if USE_ROUND2:   # v3k.7: round-2 features from the round-1 test scores, then the round-2 ranker
        ranker2 = fit_ranker_f(TS, STACK_FEATS + R2_FEATS)
        R2t = round2_feats(TT, lambda key: test)
        for c in R2_FEATS: TT[c] = R2t[c].to_numpy()
        TT['pred'] = ranker2.predict(TT[STACK_FEATS + R2_FEATS], TT['qid']); print('v3k.7: test predictions from the round-2 ranker')
    if USE_HYR:   # v3k.14: hyena queries ranked by the hyena ranker -- only if three safety checks pass, otherwise exactly v3k.13
        ranker_h = fit_ranker_f(TS, HY_FEATS); _mh = (TT.sp == 0).to_numpy(); _ph = ranker_h.predict(TT.loc[_mh, HY_FEATS], TT.loc[_mh, 'qid'])
        def _top_and_new(df, col):
            s_ = df.sort_values(['qid', col], ascending=[True, False], kind='stable').groupby('qid').head(1).set_index('qid')
            return s_['cand'], (s_['is_new'] == 1).mean()
        # check 1: feature shift between validation (hyena rows of TS) and test, in validation standard deviations (v3k.7 lesson)
        _hs = TS[TS.sp == 0]; _ht = TT[_mh]
        _z = {c: abs(_ht[c].mean() - _hs[c].mean()) / (_hs[c].std() + 1e-9) for c in HYR_FEATS if c in _ht and _hs[c].notna().any()}
        _zmax = max(_z.values()); print('v3k.14 check 1: test-vs-validation shift of the hyena re-ranking features (std units):', {k: round(v, 2) for k, v in sorted(_z.items(), key=lambda kv: -kv[1])[:5]})
        # check 2: share of hyena queries with new_individual first must stay close to the main ranker's
        _d1 = TT[_mh].copy(); _d1['ph'] = _ph
        _top_m, _new_m = _top_and_new(_d1, 'pred'); _top_h, _new_h = _top_and_new(_d1, 'ph')
        # check 3: how often the hyena ranker changes the top answer on test, against how often it did so in cross-validation
        _cv = TS[TS.sp == 0]; _tcm, _ = _top_and_new(_cv, 'pred'); _tch, _ = _top_and_new(_cv, 'pred_h')
        _chg_cv = float((_tcm != _tch.reindex(_tcm.index)).mean()); _chg_te = float((_top_m != _top_h.reindex(_top_m.index)).mean())
        print(f'v3k.14 check 2: hyena new_individual-first share: main ranker {_new_m:.3f} | hyena ranker {_new_h:.3f}')
        print(f'v3k.14 check 3: hyena top answer changed by the hyena ranker: cross-validation {_chg_cv:.3f} | test {_chg_te:.3f}')
        _ok = (_zmax < 0.5) and (abs(_new_h - _new_m) <= 0.03) and (_chg_te <= max(2 * _chg_cv, _chg_cv + 0.02))
        if _ok:
            TT.loc[_mh, 'pred'] = _ph; print(f'v3k.14: all checks passed -> {TT.loc[_mh, "qid"].nunique()} hyena test queries ranked by the hyena ranker')
        else:
            USE_HYR = False; print('v3k.14: a safety check FAILED -> hyena ranker NOT used; predictions are exactly v3k.13 (check 1 < 0.5, check 2 within 0.03, check 3 within 2x CV)')
    # v3k.8b: guard against a shift in how often new_individual is ranked first on test (v3k.5 = 41.7%, the level that scored best)
    # v3k.8b/9: keep the test share of new_individual-first inside the band where v3k.5 scored best (v3k.5 = 0.417; v3k.7 = 0.461 lost 0.017)
    NEW_FIRST_LO, NEW_FIRST_HI = 0.395, 0.425
    _nq = TT.qid.nunique(); _an = TT[TT.is_new == 0].groupby('qid')['pred'].max(); _nw = TT[TT.is_new == 1].set_index('qid')['pred']
    _mar = (_nw - _an.reindex(_nw.index)).dropna(); _first = _mar[_mar > 0]; _second = _mar[_mar <= 0]
    print(f'v3k.8b: new_individual first before the band: {len(_first) / _nq:.3f}')
    # v3k.11: shift detector -- how far each group's features move between validation (TS) and test (TT), in validation standard deviations
    _rows = []
    for _fam, _cols in FAMILIES.items():
        _z = [abs(TT[c].mean() - TS[c].mean()) / (TS[c].std() + 1e-9) for c in _cols if c in TT and TS[c].notna().any()]
        if _z: _rows.append((_fam, round(float(np.nanmax(_z)), 2), round(float(np.nanmean(_z)), 2)))
    print('v3k.11 validation->test shift per group (max | mean, in std units; above ~0.5 = watch):', sorted(_rows, key=lambda r: -r[1]))
    _excess = len(_first) - int(round(NEW_FIRST_HI * _nq)); _short = int(round(NEW_FIRST_LO * _nq)) - len(_first)
    if _excess > 0:      # too many new-first: the closest calls move new_individual to 2nd place
        _m = (TT.is_new == 1) & TT.qid.isin(_first.sort_values().index[:_excess])
        TT.loc[_m, 'pred'] = TT.loc[_m, 'qid'].map(_an).to_numpy() - 1e-9
        print(f'v3k.8b: band: moved new_individual from 1st to 2nd on {_excess} test queries')
    elif _short > 0:     # too few: the closest calls move new_individual from 2nd to 1st
        _m = (TT.is_new == 1) & TT.qid.isin(_second.sort_values(ascending=False).index[:_short])
        TT.loc[_m, 'pred'] = TT.loc[_m, 'qid'].map(_an).to_numpy() + 1e-9
        print(f'v3k.8b: band: moved new_individual up to 1st on {_short} test queries')
    _fin = (TT[TT.is_new == 1].set_index('qid')['pred'] > TT[TT.is_new == 0].groupby('qid')['pred'].max()).mean()
    print(f'v3k.8b: new_individual first after the band: {_fin:.3f}')
    top5 = TT.sort_values(['qid', 'pred'], ascending=[True, False], kind='stable').groupby('qid').head(5)
    lists = top5.groupby('qid').agg(qrow=('qrow', 'first'), cands=('cand', list))
    stack_pred = [None] * len(test)
    for qrow, cands in zip(lists['qrow'], lists['cands']): stack_pred[qrow] = cands
    assert all(p is not None for p in stack_pred)
    test_pred = stack_pred
    sub = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in test_pred]})
    assert len(sub) == len(test) and sub['id'].is_unique
    assert all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub['predictions'])
    print('v3k: share of test rows with new_individual ranked first:', round(float(np.mean([p[0] == 'new_individual' for p in test_pred])), 3))
    sub.to_csv(out, index=False); print('v3k wrote', out, sub.shape); print(sub.head())
else:
    print('v3k: ranker did not beat the base score on cross-validation, the v3e submission written above is kept')

# ===== [Himanshu] v3k.17: save every trained artifact for the inference notebook, then try pass 3 =====
# Nothing above this cell is changed: submission.csv is exactly the v3k.16 method (pass 2 if its checks passed).
import os, io, types, pickle, shutil, joblib, time
ART = '/kaggle/working/artifacts' if os.path.isdir('/kaggle/working') else 'artifacts'
os.makedirs(ART, exist_ok=True)
_SKIP_NAMES = {'TS', 'TT', 'SIFT_DESC', 'SIFT_XY', 'SIFT_CACHE', 'RAW_CACHE', 'feat', 'feat_raw', 'stack_parts', 'stack_splits',
               'splits', 'SLF', 'In', 'Out', 'LN', 'NBR', 'NBK', 'KXY', 'exit', 'quit', 'get_ipython'}
def _save_state(path):
    state, skipped = {}, []
    for k, v in list(globals().items()):
        if k.startswith('_') or k in _SKIP_NAMES: continue
        if isinstance(v, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)): continue
        try:
            if isinstance(v, np.ndarray) and v.nbytes > 150e6: skipped.append(k); continue
            if isinstance(v, pd.DataFrame) and v.memory_usage(deep=False).sum() > 150e6: skipped.append(k); continue
            b = pickle.dumps(v, protocol=4)
            if len(b) > 400e6: skipped.append(k); continue
            state[k] = v
        except Exception:
            skipped.append(k)
    joblib.dump(state, path, compress=3)
    print(f'v3k.17 saved {len(state)} objects to {path} ({os.path.getsize(path) / 1e6:.1f} MB) | skipped (too big or not picklable): {sorted(skipped)}')
_t0 = time.time()
# validation statistics the inference checks need (TS itself is too big to save)
try:
    TS_STATS = {c: (float(TS[c].mean()), float(TS[c].std()), bool(TS[c].notna().any())) for c in TS.columns if pd.api.types.is_numeric_dtype(TS[c])}
except Exception as _e: TS_STATS = {}; print('v3k.17: TS_STATS failed:', repr(_e))
STATE_PASS2_SUBMISSION = sub.copy()
try:
    _save_state(f'{ART}/v3k17_state.joblib')
except Exception as _e:   # fallback: save the essential pieces one by one, so the run never fails here
    import traceback; traceback.print_exc(); print('v3k.17: full save failed, saving essentials one by one:', repr(_e))
    for _k in ['ranker', 'ranker_s2', 'sl_final', 'STACK_FEATS', 'S2_FEATS', 'SUP_FEATS', 'stack_tau', 'best_tau4', 'MLP_W', 'STACK_MLP_W', 'SIFT_THR', 'SIFT_BETA',
               'RAW_W', 'STACK_RAW_W', 'USE_SUP', 'USE_SUP2', 'USE_GRAPH_V3L', 'USE_STACK', 'S2_CHG_CV', 'TS_STATS', 'NEW_FIRST_LO', 'NEW_FIRST_HI', 'pca', 'STATE_PASS2_SUBMISSION']:
        try:
            if _k in globals(): joblib.dump(globals()[_k], f'{ART}/{_k}.joblib', compress=3)
        except Exception as _e2: print('  could not save', _k, repr(_e2))
try:
    shutil.copy(out, f'{ART}/submission_pass2.csv')
except Exception as _e: print('v3k.17: could not copy submission.csv:', repr(_e))
print('v3k.17: pass-2 artifacts saved in', round(time.time() - _t0), 's')

# ----- pass 3: neighbours vote again, now with the PASS-2 answers (local test: +0.0005 over pass 2, mixed) -----
# Only if pass 2 was used. CV check (overall gain > 0, no split below -0.0005) + the same 3 test checks.
# Writes submission_pass3.csv; submission.csv stays the pass-2 file. Any error -> pass 3 skipped, nothing else changes.
USE_PASS3 = False
try:
    if USE_STACK and USE_SUP2 and 'pred_s2' in TS and 'pred_p2' in TT:
        _t0 = time.time()
        def _sup3(Tdf, qframe_of, col):
            S = sup2_feats(Tdf, qframe_of, col=col); S.columns = [c.replace('s2_', 's3_') for c in S.columns]; return S
        _S3 = _sup3(TS, lambda key: stack_splits[key[0]][1], 'pred_s2'); S3_FEATS = list(_S3.columns)
        for c in S3_FEATS: TS[c] = _S3[c].to_numpy()
        TS['pred_s3'] = 0.0
        for trq, teq in GroupKFold(5).split(qg, groups=qg.values):
            tr_ = TS[TS.qid.isin(set(qg.index[trq]))]; te_ = TS.qid.isin(set(qg.index[teq]))
            TS.loc[te_, 'pred_s3'] = fit_ranker_f(tr_, STACK_FEATS + S3_FEATS).predict(TS.loc[te_, STACK_FEATS + S3_FEATS], TS.loc[te_, 'qid'])
        cv_s2_ = map_from(TS, 'pred_s2'); cv_s3 = map_from(TS, 'pred_s3')
        _d3 = [map_from(TS[TS.split == k], 'pred_s3') - map_from(TS[TS.split == k], 'pred_s2') for k in range(len(STACK_SEEDS))]
        _a, _ = _top_new(TS, 'pred_s2'); _b, _ = _top_new(TS, 'pred_s3'); S3_CHG_CV = float((_a != _b.reindex(_a.index)).mean())
        _keep3 = (cv_s3 > cv_s2_) and (min(_d3) > -0.0005)
        print(f'v3k.17 pass 3: pass 2 {cv_s2_:.4f} -> pass 3 {cv_s3:.4f} ({cv_s3 - cv_s2_:+.4f}) | per split', [round(x, 4) for x in _d3],
              f'| top answer changed on {S3_CHG_CV:.3f} | keep: {_keep3} | {round(time.time() - _t0)} s')
        if _keep3:
            ranker_s3 = fit_ranker_f(TS, STACK_FEATS + S3_FEATS)
            _S3t = _sup3(TT, lambda key: test, 'pred_p2')
            for c in S3_FEATS: TT[c] = _S3t[c].to_numpy()
            _p3 = ranker_s3.predict(TT[STACK_FEATS + S3_FEATS], TT['qid'])
            _z = {c: abs(TT[c].mean() - TS[c].mean()) / (TS[c].std() + 1e-9) for c in S3_FEATS if TS[c].notna().any()}
            _tt = TT[['qid', 'cand', 'is_new']].copy(); _tt['p2'] = TT['pred_p2'].to_numpy(); _tt['p3'] = _p3
            _top2, _n2 = _top_new(_tt, 'p2'); _top3, _n3 = _top_new(_tt, 'p3'); _chg = float((_top2 != _top3.reindex(_top2.index)).mean())
            print('v3k.17 pass-3 check 1 (shift):', {k: round(v, 2) for k, v in sorted(_z.items(), key=lambda kv: -kv[1])[:5]})
            print(f'v3k.17 pass-3 check 2: new_individual first: pass 2 {_n2:.3f} | pass 3 {_n3:.3f}')
            print(f'v3k.17 pass-3 check 3: top answer changed: cross-validation {S3_CHG_CV:.3f} | test {_chg:.3f}')
            if (max(_z.values()) < 0.5) and (abs(_n3 - _n2) <= 0.03) and (_chg <= max(2 * S3_CHG_CV, S3_CHG_CV + 0.02)):
                USE_PASS3 = True
                T3 = TT.copy(); T3['pred'] = _p3
                _nq = T3.qid.nunique(); _an = T3[T3.is_new == 0].groupby('qid')['pred'].max(); _nw = T3[T3.is_new == 1].set_index('qid')['pred']
                _mar = (_nw - _an.reindex(_nw.index)).dropna(); _first = _mar[_mar > 0]; _second = _mar[_mar <= 0]
                _excess = len(_first) - int(round(NEW_FIRST_HI * _nq)); _short = int(round(NEW_FIRST_LO * _nq)) - len(_first)
                if _excess > 0:
                    _m = (T3.is_new == 1) & T3.qid.isin(_first.sort_values().index[:_excess]); T3.loc[_m, 'pred'] = T3.loc[_m, 'qid'].map(_an).to_numpy() - 1e-9
                elif _short > 0:
                    _m = (T3.is_new == 1) & T3.qid.isin(_second.sort_values(ascending=False).index[:_short]); T3.loc[_m, 'pred'] = T3.loc[_m, 'qid'].map(_an).to_numpy() + 1e-9
                _top5 = T3.sort_values(['qid', 'pred'], ascending=[True, False], kind='stable').groupby('qid').head(5)
                _lists = _top5.groupby('qid').agg(qrow=('qrow', 'first'), cands=('cand', list)); _pred3 = [None] * len(test)
                for _qr, _cs in zip(_lists['qrow'], _lists['cands']): _pred3[_qr] = _cs
                assert all(p is not None for p in _pred3)
                sub3 = pd.DataFrame({'id': test['id'], 'predictions': [' '.join(p) for p in _pred3]})
                assert len(sub3) == len(test) and sub3['id'].is_unique and all(1 <= len(p.split()) <= 5 and len(set(p.split())) == len(p.split()) for p in sub3['predictions'])
                _out3 = os.path.join(os.path.dirname(out) or '.', 'submission_pass3.csv'); sub3.to_csv(_out3, index=False); shutil.copy(_out3, f'{ART}/submission_pass3.csv')
                print(f'v3k.17: all pass-3 checks passed -> wrote {_out3} | new_individual first {np.mean([p[0] == "new_individual" for p in _pred3]):.3f} | rows whose top answer differs from pass 2: {int((sub3.predictions.str.split().str[0] != sub.predictions.str.split().str[0]).sum())}')
                joblib.dump({'ranker_s3': ranker_s3, 'S3_FEATS': S3_FEATS, 'S3_CHG_CV': S3_CHG_CV, 'USE_PASS3': True,
                             'TS_STATS_S3': {c: (float(TS[c].mean()), float(TS[c].std())) for c in S3_FEATS}}, f'{ART}/v3k17_pass3.joblib', compress=3)
                print('v3k.17: pass-3 artifacts saved')
            else:
                print('v3k.17: a pass-3 test check FAILED -> no pass-3 file; use submission.csv (pass 2)')
        else:
            print('v3k.17: pass 3 did not pass its CV check -> no pass-3 file; use submission.csv (pass 2)')
    else:
        print('v3k.17: pass 2 was not used, so pass 3 is skipped')
except Exception as _e:
    import traceback; traceback.print_exc()
    print('v3k.17: pass 3 hit an error and was skipped -- submission.csv (pass 2) and the saved artifacts are unaffected:', repr(_e))
print('v3k.17 files in', ART, ':', sorted(os.listdir(ART)))
