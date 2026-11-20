# PART part2_varun - owner: Varun
# metric, validation split, checks, max-vs-mean2 experiment
# Paste this block between the matching BEGIN/END markers in v1_pipeline.py (replace the placeholder line)

def map5(preds, truth):
    # preds: list of lists (<=5 labels, best first); truth: list of labels
    tot = 0.0
    for p, y in zip(preds, truth):
        for k, lab in enumerate(p[:5], start=1):
            if lab == y:
                tot += 1.0 / k; break
    return tot / len(truth)

# worked example from the problem statement (should print 0.458)
print(round(map5([['LEO0317','LEO0102'], ['HYE0007','HYE0042','new_individual'],
                  ['LEO0102','LEO0009','new_individual'], ['new_individual','HYE0198']],
                 ['LEO0317','HYE0042','new_individual','HYE0011']), 3))

NEW_FRAC, KNOWN_FRAC = 0.15, 0.30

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
