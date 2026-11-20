# PART part1_lakshay - owner: Lakshay
# identity_scores and rank_top5/predict
# Paste this block between the matching BEGIN/END markers in v1_pipeline.py (replace the placeholder line)

def identity_scores(gal, query, agg='max'):
    # For each species: cosine similarity of every query image to every gallery image of that species,
    # then ONE score per identity: its best-matching image ('max') or the mean of its two best ('mean2').
    res = {}
    Xg_all, Xq_all = X(gal), X(query)
    for sp in query['species'].unique():
        gi = np.where(gal['species'].to_numpy() == sp)[0]
        qi = np.where(query['species'].to_numpy() == sp)[0]
        labs = gal['identity'].to_numpy()[gi]
        order = np.argsort(labs, kind='stable'); labs_s = labs[order]
        uniq, start = np.unique(labs_s, return_index=True)
        S = Xq_all[qi] @ Xg_all[gi][order].T                       # (n_queries, n_gallery) cosine
        if agg == 'max':
            best = np.maximum.reduceat(S, start, axis=1)           # (n_queries, n_identities)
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
    # new_individual is added as one more candidate with score tau; the topk highest scores are returned.
    out = [None] * n_queries; sc = [None] * n_queries
    for sp, (qi, uniq, best) in res.items():
        t = tau[sp] if isinstance(tau, dict) else tau
        cand = np.concatenate([best, np.full((len(qi), 1), t, dtype=best.dtype)], axis=1)
        names = np.concatenate([uniq, ['new_individual']])
        top = np.argsort(-cand, axis=1)[:, :topk]
        for a, q in enumerate(qi):
            out[q] = [names[j] for j in top[a]]; sc[q] = [float(cand[a, j]) for j in top[a]]
    return (out, sc) if with_scores else out
