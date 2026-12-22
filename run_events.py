"""Fixed-model development comparisons, using only site-held-out or OOF scores."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from caisr_features import EVENTS, ALL_EVENTS, SLEEP
from improve_sleep_models import age_auc, lr

DEMO = ['age', 'sex']
D = DEMO + SLEEP
F = D + ALL_EVENTS
MODELS = {'A': DEMO, 'D': D, **{'D_'+k: D+v for k, v in EVENTS.items()},
          'F': F, 'rank_D': D, 'rank_F': F}
SEED = 20261222


def pairs(y, ages):
    a, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    i, j = np.where(abs(ages[a, None]-ages[b]) <= 2)
    if len(i) == 0:
        raise ValueError('No eligible pairs')
    return a[i], b[j]


def rank(train, test, y, ages, sites):
    # Within-site pairs remove center offsets. Keep total pair weight comparable
    # to a subject-level objective. Scores are for ranking, not probabilities.
    transform = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                              StandardScaler())
    z = transform.fit_transform(train)
    a, b = pairs(y, ages)
    keep = sites[a] == sites[b]
    diffs = z[a[keep]] - z[b[keep]]
    if not len(diffs):
        raise ValueError('No training pairs')
    x = np.vstack([diffs, -diffs])
    labels = np.repeat([1, 0], len(diffs))
    model = LogisticRegression(C=.01, fit_intercept=False, max_iter=4000)
    model.fit(x, labels, sample_weight=np.full(len(x), len(y)/len(x)))
    return model.decision_function(transform.transform(test))


def evaluate(df, cohort):
    y = df.target.to_numpy(int)
    ages, sites = df.age.to_numpy(float), df.site.to_numpy()
    kfold = StratifiedKFold(5, shuffle=True, random_state=SEED)
    protocols = {'loso': LeaveOneGroupOut().split(df, y, sites),
                 'fivefold': kfold.split(df, y)}
    rows, heldout = [], []
    for protocol, splits in protocols.items():
        coverage = np.zeros(len(df), int)
        for k, (train, test) in enumerate(splits, 1):
            if np.intersect1d(train, test).size or (protocol == 'loso' and
                    set(sites[train]) & set(sites[test])):
                raise ValueError('Split leakage')
            coverage[test] += 1
            split = sites[test[0]] if protocol == 'loso' else str(k)
            v, t = y[test], ages[test]
            a, b = pairs(v, t)
            block = df.iloc[test][['site', 'age', 'target']].copy()
            block['protocol'], block['split'] = protocol, split
            for name, cols in MODELS.items():
                x = df[cols].to_numpy(float)
                if name.startswith('rank'):
                    p = rank(x[train], x[test], y[train], ages[train], sites[train])
                else:
                    model = lr(.01).fit(x[train], y[train])
                    p = model.predict_proba(x[test])[:, 1]
                if not np.isfinite(p).all():
                    raise ValueError('Nonfinite predictions')
                block[name] = p
                value = age_auc(v, p, t)
                check = ((p[a] > p[b]).sum()+.5*(p[a] == p[b]).sum())/len(a)
                if not np.isclose(value, check):
                    raise ValueError('Inconsistent pair computation')
                rows.append(dict(cohort=cohort, protocol=protocol, split=split, model=name,
                                 n=len(test), positives=v.sum(), pairs=len(a),
                                 matched_positive=len(np.unique(a)), age_auc=value,
                                 ap=average_precision_score(v, p), auroc=roc_auc_score(v, p)))
            heldout.append(block)
        if not (coverage == 1).all():
            raise ValueError('Incomplete outer coverage')
    return pd.DataFrame(rows), pd.concat(heldout)


def bootstrap(oof, cohort, repeats=2000):
    # Stratified participant multiplicities. A pair is reweighted by the product
    # of both endpoint counts, preserving dependence across shared endpoints.
    rng = np.random.default_rng(SEED)
    groups, draws, estimates, counts = [], [], [], []
    names = list(MODELS)
    comparisons = [('A','D'), ('D','F'), ('D','rank_D'), ('F','rank_F'),
                   ('rank_D','rank_F')] + [('D','D_'+k) for k in EVENTS]
    for site, df in oof[oof.protocol == 'loso'].groupby('site'):
        y = df.target.to_numpy()
        a, b = pairs(y, df.age.to_numpy())
        p = df[names].to_numpy()
        credit = (p[a] > p[b]) + .5*(p[a] == p[b])
        estimates.append(credit.mean(axis=0))
        sample = []
        for offset in range(0, repeats, 100):
            batch = min(100, repeats-offset)
            weights = np.zeros((batch, len(df)), dtype=int)
            for cls in (0, 1):
                mask = y == cls
                size = mask.sum()
                weights[:, mask] = rng.multinomial(size, np.full(size, 1/size), size=batch)
            w = weights[:, a] * weights[:, b]
            valid = w.sum(axis=1) > 0
            sample.append((w[valid] @ credit)/w[valid].sum(axis=1, keepdims=True))
        groups.append(site)
        counts.append(len(df))
        draws.append(np.vstack(sample))
    m = min(map(len, draws))
    for label, weights in [('macro', None), ('size_weighted', counts)]:
        groups.append(label)
        draws.append(np.average([d[:m] for d in draws[:len(counts)]], axis=0, weights=weights))
        estimates.append(np.average(estimates[:len(counts)], axis=0, weights=weights))
    for site, values, center in zip(groups, draws, estimates):
        for before, after in comparisons:
            i, j = names.index(before), names.index(after)
            lo, hi = np.quantile(values[:,j]-values[:,i], [.025, .975])
            yield dict(cohort=cohort, site=site, before=before, after=after,
                       delta=center[j]-center[i], low=lo, high=hi, valid_draws=len(values))


def errors(oof):
    for site, df in oof[oof.protocol == 'loso'].groupby('site'):
        a, b = pairs(df.target.to_numpy(), df.age.to_numpy())
        d, f = df.D.to_numpy(), df.F.to_numpy()
        before, after = np.sign(d[a]-d[b]), np.sign(f[a]-f[b])
        for old in (-1, 0, 1):
            for new in (-1, 0, 1):
                yield dict(site=site, D_order=old, F_order=new,
                           n_pairs=int(((before == old) & (after == new)).sum()))


def run(private, out):
    raw = pd.read_csv(private/'patient_features.csv')
    if (len(raw), raw.target.sum(), raw.edf.sum(), raw.complete.sum()) != (1103,84,1090,1074):
        raise ValueError('Unexpected Small cohort')
    tables, intervals = [], []
    out.mkdir(parents=True, exist_ok=True)
    for cohort, df in [('complete', raw[raw.complete]), ('all', raw)]:
        results, oof = evaluate(df, cohort)
        tables.append(results)
        oof.to_csv(private/f'{cohort}_predictions.csv', index_label='row')
        intervals.extend(bootstrap(oof, cohort))
        if cohort == 'complete':
            pd.DataFrame(errors(oof)).to_csv(out/'pair_errors.csv', index=False)
    scores = pd.concat(tables)
    scores.to_csv(out/'event_scores.csv', index=False)
    summary = scores.groupby(['cohort','protocol','model'])[['age_auc','ap','auroc']].mean()
    summary.to_csv(out/'event_summary.csv')
    pd.DataFrame(intervals).to_csv(out/'event_bootstrap.csv', index=False)
    print(summary.round(4).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('private', type=Path)
    parser.add_argument('--out', type=Path, default=Path('events'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.private, args.out)
