"""Explore raw oxygen saturation and N2 EEG beyond CAISR. Never export individual rows."""
import argparse
from pathlib import Path
import json
import re
import edfio
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from run_events import age_auc, lr, F, D, pairs
from compare_scale import read_cohort

OXY = ['oxygen_p05','oxygen_median','below_90']
EEG = ['delta','theta','alpha','sigma','beta']
METHODS = {'D': D, 'F': F, 'F_oxygen': F+OXY, 'F_eeg': F+EEG,
           'F_both': F+OXY+EEG}


def oxygen(values):
    x = values.astype(float)
    if 0.65 <= np.nanmedian(x) <= 1.01:
        x *= 100
    valid = x[(x >= 50) & (x <= 100.1)]
    if not len(valid) or len(valid) < .8*len(x):
        return {}
    return dict(oxygen_p05=np.percentile(valid,5), oxygen_median=np.median(valid),
                below_90=(valid<90).mean())


def spectrum(signal, hz, stages):
    n = round(30*hz)
    if hz < 64 or abs(n-30*hz) > .001 or abs(len(signal)/hz-30*len(stages)) > 31:
        return {}
    idx = np.flatnonzero(stages[:len(signal)//n] == 2)
    if len(idx) < 10:
        return {}
    idx = idx[np.linspace(0, len(idx)-1, min(90,len(idx)), dtype=int)]
    segments = signal[:len(signal)//n*n].reshape(-1,n)[idx]
    amplitude = np.ptp(segments,axis=1)
    segments = segments[(amplitude > 5) & (amplitude < 500)]
    if len(segments) < 10:
        return {}
    freq, psd = welch(segments, fs=hz, nperseg=round(hz*4), axis=1)
    edges = [.5,4,8,12,16,30]
    bands = np.stack([psd[:, (freq>=lo)&(freq<hi)].sum(axis=1)
                      for lo,hi in zip(edges,edges[1:])],axis=1)
    valid = bands.sum(axis=1)>0
    if valid.sum() < 10:
        return {}
    ratios = bands[valid]/bands[valid].sum(axis=1, keepdims=True)
    return dict(zip(EEG,np.median(ratios,axis=0).tolist()))


def describe(psg, ann):
    edf = edfio.read_edf(psg, lazy_load_data=True)
    labels = {re.sub('[^A-Z0-9]','',s.label.upper().removeprefix('EEG').strip()):s
              for s in edf.signals}
    o = next((labels[k] for k in ('SPO2','SAO2','SAT','O2SAT','SPO2EG','SAO2EG') if k in labels),None)
    f = oxygen(o.data) if o is not None else {}
    if not ann.exists():
        return f
    auto = edfio.read_edf(ann)
    stages = np.rint(auto.get_signal('stage_caisr').data).astype(int)
    for key in ('C4M1','C4A1','C3M2','C3A2'):
        if key not in labels:
            continue
        s = labels[key]
        unit = s.physical_dimension.lower().replace('µ','u').replace('μ','u').strip()
        scale = {'uv':1., 'mv':1e3, 'v':1e6}.get(unit)
        if scale is not None:
            band = spectrum(s.data*scale, s.sampling_frequency, stages)
            if band:
                f.update(band)
                break
    return f


def collect(folder, cached):
    meta = pd.read_csv(folder/'demographics.csv').sort_values(['SiteID','BDSPPatientID'])
    cached.mkdir(exist_ok=True, parents=True)
    rows = []
    for i,r in enumerate(meta.itertuples()):
        key = f'{r.BidsFolder}_ses-{r.SessionID}'
        if not re.fullmatch('[a-zA-Z0-9_-]+',key) or r.SiteID not in ('S0001','I0002','I0006'):
            raise ValueError('Unexpected key')
        psg = folder/'physiological_data'/r.SiteID/(key+'.edf')
        ann = folder/'algorithmic_annotations'/r.SiteID/(key+'_caisr_annotations.edf')
        cache = cached/(key+'.json')
        if not cache.exists():
            f = describe(psg,ann)
            tmp = cache.with_suffix('.tmp')
            tmp.write_text(json.dumps(f,allow_nan=False))
            tmp.replace(cache)
        rows.append(json.loads(cache.read_text()))
        if i % 50 == 0:
            print('processed',i+1,'of',len(meta), flush=True)
    return pd.DataFrame(rows,index=meta.BDSPPatientID).reindex(columns=OXY+EEG)


def run(root, version, out):
    data = root/'caisr'/version
    unpacked = root/'unpacked'/version
    if (unpacked/'demographics.csv').read_bytes() != (data/'demographics.csv').read_bytes():
        raise ValueError('Metadata mismatch')
    base = read_cohort(data)
    raw = collect(unpacked, data/'waveform_cache_v1')
    df = base.join(raw,validate='one_to_one')
    usable = df.complete & df[OXY+EEG].notna().all(axis=1)
    subset = df[usable]
    if version == 'large':
        previous = read_cohort(root/'caisr'/'small')
        tests = subset[~subset.index.isin(previous.index)]
    else:
        tests = subset
    rows = []
    if tests.site.nunique()!=3:
        raise ValueError('Insufficient site coverage')
    for site, test in tests.groupby('site'):
        train = subset[subset.site!=site]
        assert not len(test.index.intersection(train.index))
        y, age = test.target.to_numpy(), test.age.to_numpy()
        a,b = pairs(y,age)
        for name,cols in METHODS.items():
            model = lr(.01).fit(train[cols],train.target)
            p = model.predict_proba(test[cols])[:,1]
            rows.append(dict(site=site,model=name,train_n=len(train),test_n=len(test),
                             positives=y.sum(),pairs=len(a),age_auc=age_auc(y,p,age),
                             ap=average_precision_score(y,p),auroc=roc_auc_score(y,p)))
    out.mkdir(exist_ok=True, parents=True)
    df.assign(oxygen_ok=df[OXY].notna().all(axis=1),eeg_ok=df[EEG].notna().all(axis=1),
              usable=usable).groupby('site')[['complete','oxygen_ok','eeg_ok','usable']].sum().to_csv(
        out/f'{version}_waveform_coverage.csv')
    scores = pd.DataFrame(rows)
    scores.to_csv(out/f'{version}_waveform_scores.csv',index=False)
    print(scores.groupby('model')[['age_auc','ap','auroc']].mean())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('version',choices=['small','large'])
    parser.add_argument('--out',type=Path,default=Path('work/waveforms'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root,args.version,args.out)
