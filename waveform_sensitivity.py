"""Small-only coverage sensitivity and direct combined-vs-structure contrast."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from run_events import lr, SEED, age_auc, pairs, average_precision_score
from waveforms import read_cohort, collect, METHODS
from verify_waveforms import differences


def evaluate(root, out):
    d = root/'caisr/small'
    table = read_cohort(d).join(collect(root/'unpacked/small', d/'waveform_cache_v2'),
                                validate='one_to_one')
    if len(table) != 1103 or table.target.sum() != 84:
        raise ValueError('Unexpected release')
    rows = []
    for site, test in table.groupby('site'):
        train = table[table.site!=site]
        y,age = test.target.to_numpy(),test.age.to_numpy()
        a,b = pairs(y,age)
        for name,cols in METHODS.items():
            p = lr(.01).fit(train[cols],train.target).predict_proba(test[cols])[:,1]
            if not np.isfinite(p).all():
                raise ValueError('Nonfinite probability')
            score = age_auc(y,p,age)
            np.testing.assert_allclose(score,((p[a]>p[b]).sum()+.5*(p[a]==p[b]).sum())/len(a))
            rows.append(dict(site=site,model=name,test_n=len(y),positives=y.sum(),pairs=len(a),
                             age_auc=score,ap=average_precision_score(y,p)))
    df = pd.DataFrame(rows)
    df.to_csv(out/'small_waveform_all.csv',index=False)
    print('All 1103, within-fold imputation:')
    print(df.groupby('model')[['age_auc','ap']].mean())
    # With identical draws, subtracting contrasts vs F yields the contrast vs D.
    oof = pd.read_csv(d/'waveform_predictions.csv',float_precision='round_trip')
    rng = np.random.default_rng(SEED)
    contrasts = {}
    j,k = list(METHODS).index('F_both'),list(METHODS).index('D')
    for site,g in oof.groupby('site'):
        point, draws = differences(g,rng)
        contrasts[site] = ((point[:,j]-point[:,k]).mean(),draws[:,j]-draws[:,k])
    m = min(len(y) for _,y in contrasts.values())
    contrasts['macro'] = (np.mean([x for x,_ in contrasts.values()]),
                          np.mean([y[:m] for _,y in contrasts.values()],axis=0))
    direct = []
    for site,(delta,draws) in contrasts.items():
        lo,hi = np.quantile(draws,[.025,.975])
        direct.append(dict(site=site,both_minus_D=delta,low=lo,high=hi,valid_draws=len(draws)))
    print(pd.DataFrame(direct))
    pd.DataFrame(direct).to_csv(out/'small_waveform_vs_structure.csv',index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--out',type=Path,default=Path('work/waveforms'))
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        evaluate(args.data,args.out)
