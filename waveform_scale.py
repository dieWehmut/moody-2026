"""Compare training scales on identical, site-held-out, Large-only waveform subjects."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from waveforms import read_cohort, collect, METHODS, OXY, EEG
from run_events import lr, age_auc, pairs, SEED

CONTRASTS = {
    'Large_both_vs_F': ('Large_F_both','Large_F'),
    'Large_both_vs_D': ('Large_F_both','Large_D'),
    'Large_both_vs_eeg': ('Large_F_both','Large_F_eeg'),
    'Large_eeg_vs_F': ('Large_F_eeg','Large_F'),
    'Large_oxygen_vs_F': ('Large_F_oxygen','Large_F'),
    'Small_both_vs_F': ('Small_F_both','Small_F'),
    'scale_both': ('Large_F_both','Small_F_both'),
    'scale_F': ('Large_F','Small_F'),
    'scale_D': ('Large_D','Small_D'),
}


def load_data(root, version):
    data = root/'caisr'/version
    base = read_cohort(data)
    raw = collect(root/'unpacked'/version, data/'waveform_cache_v2')
    return base.join(raw, validate='one_to_one')


def rotations(s, l, available):
    excluded = s.index
    if available:
        s,l = [d[d.complete & d[OXY+EEG].notna().all(axis=1)] for d in (s,l)]
    fresh = l[~l.index.isin(excluded)]
    if fresh.site.nunique()!=3 or not fresh.index.is_unique:
        raise ValueError('Unexpected test cohort')
    for site,test in fresh.groupby('site'):
        trains = {'Small':s[s.site!=site], 'Large':l[l.site!=site]}
        for t in trains.values():
            if site in set(t.site) or t.site.nunique()!=2 or len(test.index.intersection(t.index)):
                raise ValueError('Center overlap')
        yield site, test, trains


def paired(site, y, ages, pred, rng, repeats=2000):
    a,b = pairs(y,ages)
    credit = {k:(p[a]>p[b])+.5*(p[a]==p[b]) for k,p in pred.items()}
    delta = np.column_stack([credit[v]-credit[u] for v,u in CONTRASTS.values()])
    delta = np.column_stack([delta,delta[:,0]-delta[:,5]])
    changes = []
    for _ in range(repeats//20):
        w = np.zeros((20,len(y)),dtype=np.int32)
        for v in [0,1]:
            n = int((y==v).sum())
            w[:,y==v] = rng.multinomial(n,np.full(n,1/n),size=20)
        weights = w[:,a]*w[:,b]
        denom = weights.sum(axis=1)
        if (denom==0).any():
            raise ValueError('No eligible pairs in draw')
        changes.append(weights @ delta/denom[:,None])
    return site,delta.mean(axis=0),np.vstack(changes)


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    s,l = [load_data(root,v) for v in ('small','large')]
    if len(s)!=1103 or len(l)!=6600 or not s.index.isin(l.index).all():
        raise ValueError('Release mismatch')
    pd.testing.assert_frame_equal(s,l.loc[s.index],check_exact=True,check_like=True)
    held = pd.read_csv(root/'caisr/large/waveform_predictions.csv',float_precision='round_trip')
    if len(held) != sum(len(test) for _,test,_ in rotations(s,l,True)):
        raise ValueError('Incomplete Large holdout')
    rng = np.random.default_rng(SEED)
    rows, intervals = [], []
    for cohort in ('complete','all'):
        for site,test,trains in rotations(s,l,cohort=='complete'):
            pred = {}
            y, ages = test.target.to_numpy(),test.age.to_numpy()
            a,b = pairs(y,ages)
            for scale,tr in trains.items():
                for name,cols in METHODS.items():
                    p = lr(.01).fit(tr[cols],tr.target).predict_proba(test[cols])[:,1]
                    if not np.isfinite(p).all():
                        raise ValueError('Invalid predictions')
                    pred[scale+'_'+name] = p
                    score=age_auc(y,p,ages)
                    np.testing.assert_allclose(score,((p[a]>p[b]).sum()+.5*(p[a]==p[b]).sum())/len(a))
                    rows.append(dict(cohort=cohort,site=site,training=scale,model=name,
                                     train_n=len(tr),train_pos=tr.target.sum(),test_n=len(test),
                                     positives=y.sum(),pairs=len(a),age_auc=score,
                                     ap=average_precision_score(y,p),auroc=roc_auc_score(y,p)))
            if cohort=='complete':
                # Independently regenerate every score in the exact order of
                # the Large-only IDs after excluding all Small participants.
                saved = held[held.site==site]
                np.testing.assert_array_equal(saved.BDSPPatientID,test.index)
                for col in ['age','target']:
                    np.testing.assert_array_equal(saved[col],test[col])
                for name in METHODS:
                    np.testing.assert_allclose(saved[name],pred['Large_'+name],rtol=0,atol=1e-12)
                intervals.append(paired(site,y,ages,pred,rng))
    scores = pd.DataFrame(rows)
    check = scores.query("cohort=='complete' and training=='Large'").sort_values(['site','model'])
    ref = pd.read_csv(out/'large_waveform_scores.csv').sort_values(['site','model'])
    pd.testing.assert_frame_equal(check[ref.columns].reset_index(drop=True),ref.reset_index(drop=True),
                                  rtol=0,atol=1e-12)
    scores.to_csv(out/'waveform_scale_scores.csv', index=False)
    means = scores.groupby(['cohort','training','model'])[['age_auc','ap','auroc']].mean()
    means.to_csv(out/'waveform_scale_summary.csv')
    print(means.round(5))
    intervals.append(('macro',np.mean([v for _,v,_ in intervals],axis=0),
                      np.mean([d for _,_,d in intervals],axis=0)))
    stats=[]
    for site,obs,samples in intervals:
        for i,key in enumerate([*CONTRASTS,'interaction']):
            lo,hi = np.quantile(samples[:,i],[.025,.975])
            stats.append(dict(site=site,contrast=key,delta=obs[i],low=lo,high=hi,draws=len(samples)))
    pd.DataFrame(stats).to_csv(out/'waveform_scale_intervals.csv', index=False)
    print(pd.DataFrame(stats).tail(10))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--out',type=Path,default=Path('work/waveforms'))
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        run(args.data,args.out)
