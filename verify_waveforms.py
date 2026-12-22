"""Check waveform results, compare paired age rankings, and export aggregates."""
import argparse
import hashlib
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from run_events import pairs, SEED
from waveforms import METHODS


def differences(df, rng, repeats=2000):
    y = df.target.to_numpy()
    pos, neg = pairs(y, df.age.to_numpy())
    p = df[list(METHODS)].to_numpy()
    c = (p[pos] > p[neg]) + .5*(p[pos] == p[neg])
    change = c - c[:, [list(METHODS).index('F')]]
    draws = []
    for start in range(0, repeats, 20):
        n = min(20,repeats-start)
        w = np.zeros((n,len(y)), dtype=int)
        for cls in (0,1):
            size = int((y == cls).sum())
            w[:,y == cls] = rng.multinomial(size, np.full(size,1/size),size=n)
        product = w[:,pos]*w[:,neg]
        count = product.sum(axis=1)
        valid = count > 0
        draws.append((product[valid] @ change)/count[valid,None])
    return change, np.vstack(draws)


def verify(data, out, version, official):
    # Official evaluator revision c0bcd78ddb892290b9d218be9be19660f4d8bdf3.
    if hashlib.sha256(official.read_bytes().replace(b'\r\n',b'\n')).hexdigest() != (
            '227e40a45a7ddb918812c17fd4a8e678334134c965d488db763409d245802970'):
        raise ValueError('Unexpected scoring code revision')
    metric = runpy.run_path(str(official))['compute_auroc_age']
    table = pd.read_csv(out/f'{version}_waveform_scores.csv')
    coverage = pd.read_csv(out/f'{version}_waveform_coverage.csv').set_index('site')
    held = pd.read_csv(data/'caisr'/version/'waveform_predictions.csv',float_precision='round_trip')
    if len(table)!=3*len(METHODS) or table.duplicated(['site','model']).any():
        raise ValueError('Incomplete result table')
    if set(held.site)!=set(coverage.index) or held.site.nunique()!=3:
        raise ValueError('Site coverage mismatch')
    rng = np.random.default_rng(SEED)
    draws, effects, flips = {}, {}, []
    for site,g in held.groupby('site'):
        y, ages = g.target.to_numpy(), g.age.to_numpy()
        a,b = pairs(y,ages)
        if len(g)!=coverage.loc[site,'tested']:
            raise ValueError('Prediction count mismatch')
        for name in METHODS:
            ref = table[(table.site==site)&(table.model==name)].iloc[0]
            if (len(g),y.sum(),len(a),coverage.usable.sum()-coverage.loc[site,'usable']) != (
                    ref.test_n,ref.positives,ref.pairs,ref.train_n):
                raise ValueError('Inconsistent denominators')
            pred = g[name].to_numpy()
            np.testing.assert_allclose(
                [metric(y,pred,ages,gap=2),average_precision_score(y,pred),roc_auc_score(y,pred)],
                [ref.age_auc,ref.ap,ref.auroc],rtol=0,atol=1e-12)
        diff,draws[site] = differences(g,rng)
        effects[site] = diff.mean(axis=0)
        for i,model in enumerate(METHODS):
            if model!='F':
                flips.append(dict(site=site,model=model,pairs=len(a),matched_positives=len(set(a)),
                                  corrected=(diff[:,i]==1).sum(),reversed=(diff[:,i]==-1).sum(),
                                  tie_changes=(abs(diff[:,i])==.5).sum()))
    valid = min(map(len,draws.values()))
    draws['macro'] = np.mean([d[:valid] for d in draws.values()],axis=0)
    effects['macro'] = np.mean(list(effects.values()),axis=0)
    intervals = []
    for site, d in draws.items():
        for i,model in enumerate(METHODS):
            if model=='F':
                continue
            lo,hi = np.quantile(d[:,i],[.025,.975])
            intervals.append(dict(site=site,model=model,delta_vs_F=effects[site][i],
                                  low=lo,high=hi,valid_draws=len(d)))
    pd.DataFrame(flips).to_csv(out/f'{version}_waveform_pairs.csv',index=False)
    pd.DataFrame(intervals).to_csv(out/f'{version}_waveform_intervals.csv',index=False)
    print('Verified',len(table),'scores. Equal site means:')
    print(table.groupby('model')[['age_auc','ap','auroc']].mean().round(5))
    print(pd.DataFrame(intervals).tail(4))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('version',choices=['small','large'])
    ap.add_argument('--out',type=Path,default=Path('work/waveforms'))
    ap.add_argument('--official',type=Path,default=Path('work/evaluate_model.py'))
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        verify(args.data,args.out,args.version,args.official)
