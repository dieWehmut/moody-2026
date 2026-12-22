"""Retrospective policy evaluation from archived inner and outer fold scores.

LR_C1.0_D and LR_C1.0_E in improve_sleep_models.candidates use exactly
the same pipelines as D_fixed and E_fixed. No unobserved score is inferred.
"""
from pathlib import Path
import csv
from statistics import mean
from math import isfinite

ROOT = Path(__file__).resolve().parent
D, E = 'LR_C1.0_D', 'LR_C1.0_E'
METRICS = ('age_auc', 'ap', 'auroc')


def policies(inner):
    # Dict order preserves the original first-max tie rule. D precedes E.
    return {'A': 'A_fixed', 'D': 'D_fixed', 'E': 'E_fixed',
            'choose_DE': 'E_fixed' if inner[E] > inner[D] else 'D_fixed',
            'choose_18': max(inner, key=inner.get)}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def replay(scores, tuning):
    outer, inner = {}, {}
    for source, target, name in [(scores, outer, 'model'), (tuning, inner, 'candidate')]:
        for r in source:
            block = target.setdefault((r['protocol'], r['split']), {})
            if r[name] in block:
                raise ValueError('Duplicate row')
            block[r[name]] = r if target is outer else float(r['inner_age_auc'])
    if outer.keys() != inner.keys():
        raise ValueError('Split mismatch')
    rows = []
    for (protocol, split), values in sorted(inner.items()):
        obs = outer[protocol, split]
        if (len(values) != 18 or not {D, E} <= values.keys() or
                not all(isfinite(x) and 0 <= x <= 1 for x in values.values())):
            raise ValueError('Invalid inner data')
        if set(obs) != {'A_fixed', 'D_fixed', 'E_fixed', 'nested_selected'} or len(
                {(r['n'], r['positives']) for r in obs.values()}) != 1:
            raise ValueError('Incomplete or incompatible split')
        choices = policies(values)
        if choices['choose_18'] != obs['nested_selected']['selected_candidate']:
            raise ValueError('Cannot replay full policy')
        for rule, candidate in choices.items():
            result = obs['nested_selected' if rule == 'choose_18' else candidate]
            row = dict(protocol=protocol, split=split, policy=rule, chosen=candidate,
                       n=int(result['n']), positives=int(result['positives']),
                       inner_E_minus_D=values[E]-values[D],
                       inner_winner_minus_D=max(values.values())-values[D])
            for k in METRICS:
                row[k] = float(result[k])
                if not 0 <= row[k] <= 1:
                    raise ValueError('Invalid outer metric')
                row[k+'_minus_D'] = row[k]-float(obs['D_fixed'][k])
            rows.append(row)
    return rows


def summarize(rows):
    for protocol in ('fivefold', 'loso'):
        for policy in ('A', 'D', 'E', 'choose_DE', 'choose_18'):
            part = [r for r in rows if (r['protocol'], r['policy']) == (protocol, policy)]
            if len(part) != {'fivefold': 5, 'loso': 3}[protocol]:
                raise ValueError('Missing outer split')
            summary = dict(protocol=protocol, policy=policy)
            for k in METRICS:
                summary[k] = mean(r[k] for r in part)
                summary[k+'_minus_D'] = mean(r[k+'_minus_D'] for r in part)
            summary['age_auc_min'] = min(r['age_auc'] for r in part)
            summary['age_wins_vs_D'] = sum(r['age_auc_minus_D'] > 0 for r in part)
            summary['age_losses_vs_D'] = sum(r['age_auc_minus_D'] < 0 for r in part)
            summary['age_ap_opposite_vs_D'] = sum(
                r['age_auc_minus_D']*r['ap_minus_D'] < 0 for r in part)
            yield summary


if __name__ == '__main__':
    rows = replay(read(ROOT/'scores.csv'), read(ROOT/'inner_selection.csv'))
    summary = list(summarize(rows))
    write(ROOT/'policy_splits.csv', rows)
    write(ROOT/'policy_summary.csv', summary)
    for r in summary:
        print(r['protocol'], r['policy'], *(f'{r[k]:.4f}' for k in METRICS))
