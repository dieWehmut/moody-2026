"""Sensitivity to Small subset composition and to effective L2 strength.

Keep the same Large-only held-out people, fold by fold. Re-draw subjects
only within other sites, matching original Small site x outcome counts.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from compare_scale import read_cohort
from run_events import D, F, lr, pairs, SEED


def run(root, out, repeats=200):
    small, large = [read_cohort(root/k) for k in ['small','large']]
    pd.testing.assert_frame_equal(small,large.loc[small.index],check_exact=True,check_like=True)
    new = large[large.complete & ~large.index.isin(small.index)]
    s, l = small[small.complete], large[large.complete]
    counts = s.groupby(['site','target']).size()
    blocks = [(group.index.to_numpy(),counts.loc[k]) for k, group in l.groupby(['site','target'])]
    rng = np.random.default_rng(SEED+5)
    samples = [np.concatenate([rng.choice(ids,size=n,replace=False) for ids,n in blocks])
               for _ in range(repeats)]
    results = []
    for site,test in new.groupby('site'):
        a,b = pairs(test.target.to_numpy(),test.age.to_numpy())
        tr = l[l.site!=site]
        size = (s.site!=site).sum()
        for name,cols in [('D',D),('F',F)]:
            x = test[cols].to_numpy()
            def fit(train,c):
                p = lr(c).fit(train[cols].to_numpy(),train.target).decision_function(x)
                return ((p[a]>p[b]).sum()+.5*(p[a]==p[b]).sum())/len(a)
            full = fit(tr,.01)
            adjusted = fit(tr,.01*size/len(tr))
            for iteration,ids in enumerate(samples):
                draw = l.loc[ids]
                train = draw[draw.site!=site]
                if len(train)!=size or len(test.index.intersection(train.index)):
                    raise ValueError('Bad resample')
                results.append(dict(site=site, model=name, draw=iteration, matched=fit(train,.01),
                                    full=full, adjusted=adjusted))
    frame = pd.DataFrame(results)
    macro = frame.groupby(['model','draw'])[['matched','full','adjusted']].mean().reset_index()
    macro['site']='macro'
    frame = pd.concat([frame,macro],ignore_index=True)
    rows = []
    for (site,name),g in frame.groupby(['site','model']):
        rows.append(dict(site=site,model=name,draws=len(g),matched_mean=g.matched.mean(),
                         matched_p025=g.matched.quantile(.025), matched_p975=g.matched.quantile(.975),
                         large=g.full.iloc[0], large_scaled_C=g.adjusted.iloc[0],
                         large_wins=int((g.full>g.matched).sum()),
                         scaled_C_wins=int((g.adjusted>g.matched).sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'scale_sensitivity.csv',index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--out',type=Path,default=Path('events'))
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        run(args.root,args.out)
