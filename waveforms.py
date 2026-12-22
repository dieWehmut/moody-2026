"""Explore raw oxygen saturation and N2 EEG beyond CAISR. Never export individual rows."""
import argparse
from pathlib import Path
import json
import os
import re
import time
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


def microvolts(s):
    unit = s.physical_dimension.lower().replace('µ','u').replace('μ','u').strip()
    scale = {'uv':1., 'mv':1e3, 'v':1e6}.get(unit)
    return None if scale is None else s.data*scale


def central_leads(labels):
    """Prioritize a bipolar channel, or build it from compatible electrodes."""
    for a,b in [('C4','M1'),('C4','A1'),('C3','M2'),('C3','A2')]:
        if a+b in labels:
            s = labels[a+b]
            x = microvolts(s)
            if x is not None:
                yield x, s.sampling_frequency, 'recorded'
        if a in labels and b in labels:
            s, ref = labels[a],labels[b]
            if s.sampling_frequency != ref.sampling_frequency:
                continue
            x, y = microvolts(s), microvolts(ref)
            if x is not None and y is not None and len(x) == len(y):
                yield x-y, s.sampling_frequency, 'derived'


def describe(psg, ann):
    # Read ordinary PSGs sequentially; random page faults on interleaved EDF
    # records otherwise dominate on a busy mechanical drive.
    raw = psg.read_bytes() if psg.stat().st_size < 650_000_000 else psg
    edf = edfio.read_edf(raw, lazy_load_data=True)
    labels = {re.sub('[^A-Z0-9]','',s.label.upper().removeprefix('EEG').strip()):s
              for s in edf.signals}
    o = next((labels[k] for k in ('SPO2','SAO2','SAT','O2SAT','SPO2EG','SAO2EG') if k in labels),None)
    f = oxygen(o.data) if o is not None else {}
    if not ann.exists():
        return f
    auto = edfio.read_edf(ann)
    stages = np.rint(auto.get_signal('stage_caisr').data).astype(int)
    # CAISR headers use midnight. Match by session and relative elapsed time.
    for x, hz, origin in central_leads(labels):
        band = spectrum(x, hz, stages)
        if band:
            f.update(band)
            f['derived'] = int(origin == 'derived')
            break
    return f


def cache_record(psg, ann, cache):
    if not cache.exists():
        for retry in range(6):
            try:
                f = describe(psg,ann)
                break
            except PermissionError:
                if retry == 5:
                    raise
                time.sleep(2**retry)
        tmp = cache.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(f,allow_nan=False))
        tmp.replace(cache)
    return json.loads(cache.read_text())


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
        cache = cached/(r.SiteID+'_'+key+'.json')
        rows.append(cache_record(psg,ann,cache))
        if i % 50 == 0:
            print('processed',i+1,'of',len(meta), flush=True)
    return pd.DataFrame(rows,index=meta.BDSPPatientID).reindex(columns=OXY+EEG+['derived'])


def run(root, version, out):
    data = root/'caisr'/version
    unpacked = root/'unpacked'/version
    if (unpacked/'demographics.csv').read_bytes() != (data/'demographics.csv').read_bytes():
        raise ValueError('Metadata mismatch')
    base = read_cohort(data)
    raw = collect(unpacked, data/'waveform_cache_v2')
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
    private = []
    for site, test in tests.groupby('site'):
        train = subset[subset.site!=site]
        if len(test.index.intersection(train.index)) or site in set(train.site):
            raise ValueError('Test overlap')
        y, age = test.target.to_numpy(), test.age.to_numpy()
        a,b = pairs(y,age)
        predicted = test[['site','age','target']].copy()
        for name,cols in METHODS.items():
            model = lr(.01).fit(train[cols],train.target)
            p = model.predict_proba(test[cols])[:,1]
            if not np.isfinite(p).all():
                raise ValueError('Invalid prediction')
            predicted[name] = p
            rows.append(dict(site=site,model=name,train_n=len(train),test_n=len(test),
                             positives=y.sum(),pairs=len(a),age_auc=age_auc(y,p,age),
                             ap=average_precision_score(y,p),auroc=roc_auc_score(y,p)))
        private.append(predicted)
    held = pd.concat(private,verify_integrity=True)
    if not held.index.sort_values().equals(tests.index.sort_values()):
        raise ValueError('Incomplete test predictions')
    held.to_csv(data/'waveform_predictions.csv',index=False)
    out.mkdir(exist_ok=True, parents=True)
    df.assign(total=1,oxygen_ok=df[OXY].notna().all(axis=1),eeg_ok=df[EEG].notna().all(axis=1),
              usable=usable,tested=df.index.isin(tests.index)).groupby('site')[
              ['total','complete','oxygen_ok','eeg_ok','derived','usable','tested']].sum().to_csv(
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
