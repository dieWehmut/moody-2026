"""Extract only pre-outcome predictors from the unpacked 2026 Small dataset."""
from pathlib import Path
import argparse
import hashlib
import edfio
import numpy as np
import pandas as pd
from improve_sleep_models import SLEEP, label

GROUPS = {
    'arousal': {'arousal': (1,)},
    'resp': {'apnea': (1, 2, 3), 'hypopnea': (4,), 'rera': (5,)},
    'limb': {'isolated': (1,), 'periodic': (2,)},
}
EVENTS = {k: [f'{event}_{suffix}' for event in groups for suffix in ('rate', 'fraction')]
          for k, groups in GROUPS.items()}
ALL_EVENTS = sum(EVENTS.values(), [])


def bouts(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    length = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return np.median(length) / 2 if len(length) else 0.


def structure(s):
    """WASO excludes terminal wake. Wake bout medians cover the full recording."""
    valid = (s >= 1) & (s <= 5)
    asleep = valid & (s != 5)
    if not asleep.any():
        return {}
    start, end = np.flatnonzero(asleep)[[0, -1]]
    adj = valid[1:] & valid[:-1]
    rem = np.flatnonzero(s == 4)
    f = {key: (s == stage).sum() / valid.sum()
         for key, stage in zip(SLEEP[:5], (3, 2, 1, 4, 5))}
    f.update(total_sleep_minutes=asleep.sum()/2, stage_valid_fraction=valid.mean(),
             waso_minutes=(s[start:end+1] == 5).sum()/2,
             rem_latency_minutes=(rem[0]-start)/2 if rem.size else np.nan,
             transitions_per_valid_hour=((s[1:] != s[:-1]) & adj).sum()*120/valid.sum(),
             sleep_to_wake_per_sleep_hour=(asleep[:-1] & (s[1:] == 5)).sum()*120/asleep.sum())
    for key, stage in zip(SLEEP[11:15], (2, 1, 4, 5)):
        f[key] = bouts(s == stage)
    first, last = np.array_split(s[asleep], 2)
    for key, stage in zip(SLEEP[15:], (1, 4)):
        f[key] = (last == stage).mean() - (first == stage).mean() if len(last) else np.nan
    return f


def event_features(kind, codes, asleep):
    """Count run onsets in sleep, including all sleep overlap in duration.

    A transition within a pooled apnea category does not start another run.
    """
    hz = 2 if kind == 'arousal' else 1
    mask = np.repeat(asleep, 30*hz)
    if len(mask) != len(codes):
        raise ValueError('Duration mismatch')
    if not mask.any():
        return {}
    f = {}
    for event, group in GROUPS[kind].items():
        active = np.isin(codes, group)
        starts = active & ~np.r_[False, active[:-1]]
        f[event+'_rate'] = (starts & mask).sum() * (3600*hz) / mask.sum()
        f[event+'_fraction'] = (active & mask).sum() / mask.sum()
    return f


def extract(path):
    edf = edfio.read_edf(path)
    channels = {}
    for signal in edf.signals:
        if signal.label not in ('stage_caisr', 'arousal_caisr', 'resp_caisr', 'limb_caisr'):
            continue
        kind = signal.label.split('_')[0]
        hz = {'stage': 1/30, 'arousal': 2, 'resp': 1, 'limb': 1}[kind]
        if kind in channels or not np.isclose(signal.sampling_frequency, hz):
            raise ValueError('Unexpected channel or sampling rate')
        x = signal.data
        codes = np.rint(x).astype(int)
        allowed = {'stage': [0, 1, 2, 3, 4, 5, 9], 'arousal': [0, 1],
                   'resp': range(6), 'limb': [0, 1, 2]}[kind]
        if not np.allclose(x, codes, atol=0.001) or not np.isin(codes, allowed).all():
            raise ValueError('Unexpected event codes')
        channels[kind] = codes
    if 'stage' not in channels:
        return {}
    stages = channels['stage']
    f = structure(stages)
    for kind in GROUPS:
        if kind in channels:
            f.update(event_features(kind, channels[kind], (stages >= 1) & (stages <= 4)))
    return f


def build(root):
    meta = root/'demographics.csv'
    data = pd.read_csv(meta, usecols=['SiteID', 'BDSPPatientID', 'BidsFolder', 'SessionID',
                                      'Cognitive_Impairment', 'Age', 'Sex'])
    if data.isna().any().any() or not data.BDSPPatientID.is_unique:
        raise ValueError('Expected unique and complete Small cohort metadata')
    data = data.sort_values(['SiteID', 'BDSPPatientID']).reset_index(drop=True)
    table = pd.DataFrame(dict(site=data.SiteID, target=label(data.Cognitive_Impairment),
                              age=data.Age, sex=data.Sex.map({'Male': 1, 'Female': 0})))
    if table.isna().any().any():
        raise ValueError('Invalid metadata')
    features = []
    digest = hashlib.sha256(meta.read_bytes())
    for r in data.itertuples():
        path = root/'algorithmic_annotations'/r.SiteID/f'{r.BidsFolder}_ses-{r.SessionID}_caisr_annotations.edf'
        if path.is_file():
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            features.append(dict(edf=1, **extract(path)))
        else:
            features.append(dict(edf=0))
    columns = ['edf'] + SLEEP + ALL_EVENTS
    result = pd.concat([table, pd.DataFrame(features).reindex(columns=columns)], axis=1)
    result['complete'] = result[['total_sleep_minutes'] + ALL_EVENTS].notna().all(axis=1)
    return result, digest.hexdigest()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    ap.add_argument('private', type=Path)
    args = ap.parse_args()
    df, fingerprint = build(args.data)
    args.private.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.private/'patient_features.csv', index=False)
    (args.private/'input.sha256').write_text(fingerprint)
    print(df.groupby('site').agg(n=('target','size'), positive=('target','sum'),
                                 available=('edf','sum'), complete=('complete','sum')))
    print(df[df.complete].groupby('site').target.agg(['size','sum']))
    print(df.isna().sum())
