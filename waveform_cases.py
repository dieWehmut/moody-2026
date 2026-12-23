"""Near-age ranking examples. Keep subject-level features, scores and keys local."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from waveform_scale import load_data, rotations, METHODS, lr, pairs
from waveforms import OXY, EEG


def analyze(root,out):
    s,l = [load_data(root,v) for v in ('small','large')]
    rows=[]
    for site,test,trains in rotations(s,l,True):
        tr=trains['Large']
        y,ages=test.target.to_numpy(),test.age.to_numpy()
        a,b=pairs(y,ages)
        logits={}
        for k in ('F','F_both'):
            cols=METHODS[k]
            model=lr(.01).fit(tr[cols],tr.target)
            logits[k]=model.decision_function(test[cols])
        z=model[:-1].transform(test[cols])
        coeff=model[-1].coef_[0]
        def contribution(names):
            ids=[cols.index(n) for n in names]
            part=z[:,ids] @ coeff[ids]
            return part[a]-part[b]
        before=logits['F'][a]-logits['F'][b]
        after=logits['F_both'][a]-logits['F_both'][b]
        oxy=contribution(OXY)
        eeg=contribution(EEG)
        refit=after-before-oxy-eeg
        for category,mask in [('corrected',(before<0)&(after>0)),
                              ('reversed',(before>0)&(after<0)),
                              ('both_wrong',(before<0)&(after<0)),
                              ('both_correct',(before>0)&(after>0))]:
            idx=np.flatnonzero(mask)
            if len(idx)<10:
                continue
            # A typical example nearest the two group medians in L1 distance.
            d=abs(before[idx]-np.median(before[idx]))+abs(after[idx]-np.median(after[idx]))
            j=idx[np.argmin(d)]
            rows.append(dict(site=site,category=category,n_pairs=len(idx),
                             mean_before=before[idx].mean(),mean_after=after[idx].mean(),
                             mean_oxygen=oxy[idx].mean(),mean_eeg=eeg[idx].mean(),
                             mean_refit=refit[idx].mean(),
                             example_before=round(before[j],3),example_after=round(after[j],3),
                             example_oxygen=round(oxy[j],3),example_eeg=round(eeg[j],3),
                             example_refit=round(refit[j],3)))
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df.mean_after-df.mean_before,
                               df.mean_oxygen+df.mean_eeg+df.mean_refit,atol=1e-10)
    counts=pd.read_csv(out/'large_waveform_pairs.csv')
    for r in df.itertuples():
        if r.category in ('corrected','reversed'):
            ref=counts[(counts.site==r.site)&(counts.model=='F_both')].iloc[0]
            assert r.n_pairs==ref[r.category]
    df.to_csv(out/'waveform_cases.csv',index=False)
    print(df.round(3).to_string(index=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('data',type=Path)
    ap.add_argument('--out',type=Path,default=Path('work/waveforms'))
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        analyze(args.data,args.out)
