"""Refit bootstrap and aggregate explanations of ranking changes on complete cases."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_events import SEED, D, F, EVENTS, pairs, lr, age_auc


def parts(df, site, cols):
    tr = df.site != site
    model = lr(.01).fit(df.loc[tr, cols].to_numpy(), df.target[tr])
    x = df.loc[~tr, cols].to_numpy()
    z = model[:-1].transform(x)
    coef = model[-1].coef_.ravel()
    groups = {'base': list(range(len(D))) + list(range(len(cols), len(coef)))}
    # Only REM latency may be missing in the complete-channel cohort.
    if len(cols) > len(D):
        for name, names in EVENTS.items():
            groups[name] = [cols.index(n) for n in names]
    effects = {k: z[:, ix] @ coef[ix] for k, ix in groups.items()}
    np.testing.assert_allclose(sum(effects.values()) + model[-1].intercept_[0],
                               model.decision_function(x), atol=1e-10)
    return effects


def explain(df):
    if df[F].drop(columns='rem_latency_minutes').isna().any().any():
        raise ValueError('Unexpected missing data')
    for site, g in df.groupby('site'):
        a, b = pairs(g.target.to_numpy(), g.age.to_numpy())
        d = parts(df, site, D)['base']
        f = parts(df, site, F)
        before = d[a]-d[b]
        changes = {k: v[a]-v[b] for k, v in f.items()}
        after = sum(changes.values())
        changes['base'] -= before
        for category, mask in {'corrected': (before < 0) & (after > 0),
                               'reversed': (before > 0) & (after < 0),
                               'both_right': (before > 0) & (after > 0),
                               'both_wrong': (before < 0) & (after < 0)}.items():
            if mask.sum() < 10:
                continue
            yield dict(site=site, category=category, pairs=mask.sum(),
                       D_margin=before[mask].mean(), F_margin=after[mask].mean(),
                       **{k+'_change': v[mask].mean() for k, v in changes.items()})


def refit(df, repeats):
    rng = np.random.default_rng(SEED+1)
    x, y, sites = df[F].to_numpy(), df.target.to_numpy(), df.site.to_numpy()
    levels = np.unique(sites)
    blocks = [np.flatnonzero((sites == site) & (y == cls)) for site in levels for cls in (0,1)]
    samples = []
    for _ in range(repeats):
        # Reuse one participant resample across the three rotations and both models.
        idx = np.concatenate([rng.choice(block, len(block)) for block in blocks])
        delta = []
        for site in levels:
            train, test = idx[sites[idx] != site], idx[sites[idx] == site]
            score = []
            for width in (len(D), len(F)):
                model = lr(.01).fit(x[train, :width], y[train])
                p = model.predict_proba(x[test, :width])[:, 1]
                score.append(age_auc(y[test], p, x[test, 0]))
            delta.append(score[1]-score[0])
        if np.isfinite(delta).all():
            samples.append(delta + [np.mean(delta)])
    for name, values in zip([*levels, 'macro'], np.asarray(samples).T):
        lo, hi = np.quantile(values, [.025, .975])
        yield dict(site=name, attempted=repeats, valid=len(values), low=lo, high=hi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('private', type=Path)
    ap.add_argument('--out', type=Path, default=Path('events'))
    args = ap.parse_args()
    raw = pd.read_csv(args.private/'patient_features.csv')
    df = raw[raw.complete]
    args.out.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        pd.DataFrame(explain(df)).to_csv(args.out/'margin_changes.csv', index=False)
        pd.DataFrame(refit(df, 2000)).to_csv(args.out/'refit_intervals.csv', index=False)
