"""Lock the same Large-only test patients for both training sizes in each LOSO rotation."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from run_events import MODELS, pairs, age_auc, lr, rank, SEED


def read_cohort(root):
    meta = pd.read_csv(root/'demographics.csv').sort_values(['SiteID','BDSPPatientID'])
    f = pd.read_csv(root/'patient_features.csv')
    assert meta.BDSPPatientID.is_unique
    for col, key in [('age','Age'), ('site','SiteID'), ('target','Cognitive_Impairment')]:
        np.testing.assert_array_equal(f[col], meta[key])
    f.index = meta.BDSPPatientID
    return f


def compare(small, large, out):
    s, l = read_cohort(small), read_cohort(large)
    if len(s) != 1103 or len(l) != 6600 or not s.index.isin(l.index).all():
        raise ValueError('Unexpected release or overlap')
    pd.testing.assert_frame_equal(s, l.loc[s.index], check_exact=True, check_like=True)
    s, l = s[s.complete], l[l.complete]
    fresh = l[~l.index.isin(s.index)]
    records, intervals, outputs = [], [], []
    rng = np.random.default_rng(SEED)
    for site, test in fresh.groupby('site'):
        y = test.target.to_numpy()
        ages = test.age.to_numpy()
        a, b = pairs(y, ages)
        preds = {}
        for version, data in [('Small', s), ('Large', l)]:
            tr = data[data.site != site]
            if len(tr.index.intersection(test.index)) or site in set(tr.site):
                raise ValueError('Holdout contamination')
            for name, cols in MODELS.items():
                x, z = tr[cols].to_numpy(), test[cols].to_numpy()
                if name.startswith('rank'):
                    p = rank(x, z, tr.target.to_numpy(), tr.age.to_numpy(), tr.site.to_numpy())
                else:
                    p = lr(.01).fit(x, tr.target.to_numpy()).predict_proba(z)[:, 1]
                assert np.isfinite(p).all()
                preds[version+'_'+name] = p
                records.append(dict(site=site, training=version, model=name, train_n=len(tr),
                                    train_pos=tr.target.sum(), test_n=len(test), test_pos=y.sum(),
                                    pairs=len(a), matched_pos=len(np.unique(a)),
                                    age_auc=age_auc(y,p,ages), ap=average_precision_score(y,p),
                                    auroc=roc_auc_score(y,p)))
        outputs.append(pd.DataFrame(dict(site=site, age=ages, target=y, **preds)))
        p = np.stack([preds[v+'_'+k] for v in ('Small','Large') for k in ('D','F')],axis=1)
        credit = (p[a] > p[b]) + .5*(p[a] == p[b])
        draws = []
        for _ in range(100):
            w = np.zeros((20,len(y)),dtype=int)
            for cls in (0,1):
                n = (y == cls).sum()
                w[:,y == cls] = rng.multinomial(n,np.full(n,1/n),size=20)
            weights = w[:,a]*w[:,b]
            if (weights.sum(axis=1) == 0).any():
                raise ValueError('No pairs in resample')
            draws.append((weights @ credit)/weights.sum(axis=1,keepdims=True))
        intervals.append((site,credit.mean(axis=0),np.vstack(draws)))
    pd.concat(outputs).to_csv(large/'fresh_predictions.csv',index=False)
    df = pd.DataFrame(records)
    df.to_csv(out/'scale_scores.csv',index=False)
    macro = df.groupby(['training','model'])[['age_auc','ap','auroc']].mean()
    macro.to_csv(out/'scale_summary.csv')
    print(macro.round(4))
    intervals.append(('macro',np.mean([v for _,v,_ in intervals],axis=0),
                      np.mean([w for _,_,w in intervals],axis=0)))
    rows = []
    for site, observed, draws in intervals:
        for label,i,j in [('more_data_D',0,2), ('more_data_F',1,3),
                          ('events_Small',0,1), ('events_Large',2,3)]:
            lo,hi = np.quantile(draws[:,j]-draws[:,i],[.025,.975])
            rows.append(dict(site=site,comparison=label,delta=observed[j]-observed[i],low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/'scale_intervals.csv',index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('small', type=Path)
    ap.add_argument('large', type=Path)
    ap.add_argument('--out', type=Path, default=Path('events'))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        compare(args.small, args.large, args.out)
