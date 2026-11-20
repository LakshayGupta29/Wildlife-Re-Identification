# PART part3a_bhawna - owner: Bhawna
# data exploration
# Paste this block between the matching BEGIN/END markers in v1_pipeline.py (replace the placeholder line)

print(train.groupby('species')['identity'].nunique().rename('identities'))
print(test['species'].value_counts().rename('test images'))
per_id = train.groupby('identity').size()
print('images per identity: min', per_id.min(), 'median', per_id.median(), 'max', per_id.max())
print('identities with 1 image:', (per_id == 1).sum(), 'of', len(per_id))
print(train['viewpoint'].value_counts(dropna=False).head(12))
per_id.hist(bins=40); plt.xlabel('train images per identity'); plt.ylabel('identities'); plt.show()
