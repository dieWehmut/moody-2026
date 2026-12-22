"""Validate local OOF scores against a local copy of the official evaluator."""
import argparse
import hashlib
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('private', type=Path)
parser.add_argument('official', type=Path)
parser.add_argument('--out', type=Path, default=Path('events'))
args = parser.parse_args()
if hashlib.sha256(args.official.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != (
        '227e40a45a7ddb918812c17fd4a8e678334134c965d488db763409d245802970'):
    raise ValueError('Use the documented upstream evaluator revision')
metric = runpy.run_path(str(args.official))['compute_auroc_age']
scores = pd.read_csv(args.out/'event_scores.csv')
raw = pd.read_csv(args.private/'patient_features.csv')
n = 0
for cohort, group in scores.groupby('cohort'):
    data = pd.read_csv(args.private/f'{cohort}_predictions.csv')
    ref = raw[raw.complete] if cohort == 'complete' else raw
    for protocol, rows in data.groupby('protocol'):
        assert sorted(rows.row) == list(ref.index)
        for column in ('age','target','site'):
            np.testing.assert_array_equal(rows.sort_values('row')[column], ref[column])
        if protocol == 'loso':
            assert (rows.site == rows.split).all()
    for record in group.itertuples():
        subset = data[(data.protocol == record.protocol) & (data.split == record.split)]
        assert len(subset) == record.n and subset.target.sum() == record.positives
        result = metric(subset.target.to_numpy(), subset[record.model].to_numpy(),
                        subset.age.to_numpy(), gap=2)
        np.testing.assert_allclose(result, record.age_auc, rtol=0, atol=1e-12)
        n += 1
assert n == 128
print('PASS: OOF coverage and all', n, 'age-conditioned AUROCs match the official function.')
