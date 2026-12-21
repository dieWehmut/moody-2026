"""Bounded, nested model comparison. Run alongside the existing results directory.

Only inner-training predictions select candidates; outer test labels never do.
These remain developmental estimates because these cohorts were inspected before.
Requires numpy, pandas, scikit-learn. No GPU or new dependencies needed.
"""
from pathlib import Path
import argparse
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

SLEEP = ['n1_fraction', 'n2_fraction', 'n3_fraction', 'rem_fraction',
         'wake_fraction', 'total_sleep_minutes', 'stage_valid_fraction',
         'waso_minutes', 'rem_latency_minutes', 'transitions_per_valid_hour',
         'sleep_to_wake_per_sleep_hour', 'n2_bout_median_minutes',
         'n3_bout_median_minutes', 'rem_bout_median_minutes',
         'wake_bout_median_minutes', 'n3_second_minus_first', 'rem_second_minus_first']
KEY = ['site', 'patient_id']

def label(series):
    result = series.astype(str).str.strip().str.lower().map(
        {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0})
    if result.isna().any():
        raise ValueError('Unrecognized label')
    return result.to_numpy(dtype=int)

def age_auc(y, p, age):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    eligible = abs(age[pos, None] - age[None, neg]) <= 2
    if not eligible.any():
        return float('nan')
    delta = p[pos, None] - p[None, neg]
    return float(((delta > 0) + .5 * (delta == 0))[eligible].mean())

def load(results):
    frames = [pd.read_csv(results / name, dtype={'site': str, 'patient_id': str})
              for name in ['baseline_oof_predictions.csv', 'sleep_structure.csv', 'spo2_features.csv']]
    for f in frames:
        for key in KEY:
            f[key] = f[key].str.strip().str.lower()
        if f.duplicated(KEY).any():
            raise ValueError('Duplicate patient key')
    old, sleep, spo2 = frames
    table = old[KEY + ['fold', 'target']].merge(
        sleep[KEY + ['age', 'sex', 'target'] + SLEEP].rename(columns={'target': 'sleep_target'}),
        on=KEY, validate='one_to_one', how='left', indicator=True)
    if not table['_merge'].eq('both').all():
        raise ValueError('Unmatched sleep subjects')
    table = table.drop(columns='_merge').merge(
        spo2[KEY + ['target', 'qc', 'spo2_p05', 'spo2_median']].rename(columns={'target': 'spo2_target'}),
        on=KEY, validate='one_to_one', how='left', indicator=True)
    if not table['_merge'].eq('both').all() or not table.qc.eq('ok').all():
        raise ValueError('SpO2 cohort mismatch')
    y = label(table.target)
    if not np.array_equal(y, label(table.sleep_target)) or not np.array_equal(y, label(table.spo2_target)):
        raise ValueError('Labels disagree across tables')
    sex = table.sex.str.strip().str.lower().map({'male': 1., 'female': 0.})
    if sex.isna().any():
        raise ValueError('Unknown sex')
    features = table[['age'] + SLEEP + ['spo2_p05', 'spo2_median']].apply(pd.to_numeric, errors='raise')
    features.insert(1, 'sex', sex.to_numpy())
    x = features.to_numpy(dtype=float, copy=True)
    x[~np.isfinite(x)] = np.nan
    ages = table.age.to_numpy(dtype=float)
    if not np.isfinite(ages).all():
        raise ValueError('Missing age')
    return table, x, y, ages

def lr(c=1):
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                         StandardScaler(), LogisticRegression(C=c, max_iter=4000))

def candidates():
    models = {f'LR_C{c}': lr(c) for c in [.01, .1, 1.]}
    for leaf in [10, 30]:
        for name, cls in [('RF', RandomForestClassifier), ('ExtraTrees', ExtraTreesClassifier)]:
            models[f'{name}_leaf{leaf}'] = make_pipeline(
                SimpleImputer(strategy='median', add_indicator=True),
                cls(n_estimators=160, min_samples_leaf=leaf, max_features=.7,
                    random_state=2026, n_jobs=2))
    for leaves in [3, 7]:
        models[f'HGB_leaves{leaves}'] = make_pipeline(
            SimpleImputer(strategy='median', add_indicator=True),
            HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=leaves,
                min_samples_leaf=25, l2_regularization=10, learning_rate=.05,
                early_stopping=False, random_state=2026))
    return models

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--protocol', choices=['both', 'fivefold', 'loso'], default='both')
    args = parser.parse_args()
    out = args.results / 'improvement_v1'
    out.mkdir(parents=True, exist_ok=True)
    table, x, y, ages = load(args.results)
    # Immutable baseline D uses first 19 columns; E adds the two SpO2 columns.
    demo, sleep, fused = np.arange(2), np.arange(2 + len(SLEEP)), np.arange(x.shape[1])
    choices = [(name + '_' + feature_name, model, cols)
               for name, model in candidates().items()
               for feature_name, cols in [('D', sleep), ('E', fused)]]
    outer = []
    if args.protocol in ['both', 'fivefold']:
        for fold in sorted(table.fold.unique()):
            test = table.fold.to_numpy() == fold
            outer.append(('fivefold', str(fold), np.flatnonzero(~test), np.flatnonzero(test)))
    if args.protocol in ['both', 'loso']:
        for site in sorted(table.site.unique()):
            test = table.site.to_numpy() == site
            outer.append(('loso', site, np.flatnonzero(~test), np.flatnonzero(test)))
    scores, tuning, predictions = [], [], []
    for protocol, split, train, test in outer:
        # Select using site-held-out inner folds whenever at least two sites exist.
        sites = table.site.to_numpy()[train]
        inner = [(np.flatnonzero(sites != s), np.flatnonzero(sites == s)) for s in sorted(set(sites))]
        if len(inner) < 2:
            inner = list(StratifiedKFold(3, shuffle=True, random_state=2026).split(x[train], y[train]))
        valid_inner = [(a, b) for a, b in inner if len(np.unique(y[train[a]])) == 2
                       and np.isfinite(age_auc(y[train[b]], np.zeros(len(b)), ages[train[b]]))]
        if len(valid_inner) < 2:
            raise ValueError('Insufficient valid inner splits')
        best_score, best_choice = -np.inf, None
        print(f'\n{protocol} {split}: train={len(train)}, test={len(test)}', flush=True)
        for name, estimator, cols in choices:
            values = []
            for a, b in valid_inner:
                model = clone(estimator).fit(x[np.ix_(train[a], cols)], y[train[a]])
                p = model.predict_proba(x[np.ix_(train[b], cols)])[:, 1]
                values.append(age_auc(y[train[b]], p, ages[train[b]]))
            score = float(np.mean(values))
            tuning.append(dict(protocol=protocol, split=split, candidate=name, inner_age_auc=score))
            if score > best_score:
                best_score, best_choice = score, (name, estimator, cols)
        chosen, estimator, cols = best_choice
        print(f'  inner-selected: {chosen}, inner score={best_score:.4f}', flush=True)
        methods = [('A_fixed', lr(), demo), ('D_fixed', lr(), sleep),
                   ('E_fixed', lr(), fused), ('nested_selected', estimator, cols)]
        pred = table.iloc[test][KEY + ['fold', 'age', 'target']].copy()
        pred['protocol'], pred['split'], pred['selected_candidate'] = protocol, split, chosen
        for name, estimator, cols in methods:
            model = clone(estimator).fit(x[np.ix_(train, cols)], y[train])
            p = model.predict_proba(x[np.ix_(test, cols)])[:, 1]
            pred[name] = p
            value = age_auc(y[test], p, ages[test])
            scores.append(dict(protocol=protocol, split=split, model=name, n=len(test),
                positives=int(y[test].sum()), age_auc=value,
                ap=average_precision_score(y[test], p), auroc=roc_auc_score(y[test], p),
                selected_candidate=chosen if name == 'nested_selected' else name))
            print(f'  {name}: {value:.4f}', flush=True)
        predictions.append(pred)
        # Save after every completed outer split so interrupted runs are reviewable.
        pd.DataFrame(scores).to_csv(out / 'scores.csv', index=False)
        pd.DataFrame(tuning).to_csv(out / 'inner_selection.csv', index=False)
        pd.concat(predictions, ignore_index=True).to_csv(out / 'predictions_private.csv', index=False)
    summary = pd.DataFrame(scores).groupby(['protocol', 'model']).age_auc.agg(['mean', 'std'])
    summary.to_csv(out / 'summary.csv')
    print('\n' + summary.to_string(), flush=True)
    for protocol in pd.DataFrame(scores).protocol.unique():
        pivot = pd.DataFrame(scores).query('protocol == @protocol').pivot(index='split', columns='model', values='age_auc')
        delta = pivot.nested_selected - pivot.D_fixed
        print(f'{protocol}: selected minus D = {delta.mean():+.4f}; improved {int((delta > 0).sum())}/{len(delta)}', flush=True)
    (out / 'run_metadata.json').write_text(json.dumps(dict(
        python=platform.python_version(), sklearn=sklearn.__version__, n=len(y), positives=int(y.sum()),
        selection='equal mean inner site-held-out age-conditioned AUROC, gap=2; fixed bounded candidate list',
        caveat='Previously inspected cohorts; developmental validation, not official leaderboard performance'), indent=2))
    print(f'Outputs: {out}; no improvement is guaranteed.', flush=True)

if __name__ == '__main__':
    main()
