from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from caisr_features import structure, event_features
from run_events import age_auc, pairs
from replay_selection import read, replay, summarize, policies, D, E

ROOT = Path(__file__).parent


class TestEvents(unittest.TestCase):
    def test_scoring(self):
        y = np.array([1, 0, 0, 0])
        age = np.array([62, 60, 64, 65])
        self.assertEqual(age_auc(y, np.array([.4, .4, .1, 1]), age), .75)
        with self.assertRaises(ValueError):
            pairs(y, np.array([70, 60, 64, 65]))

    def test_structure(self):
        f = structure(np.array([5, 3, 0, 9, 1, 5, 4, 5]))
        self.assertEqual(f['total_sleep_minutes'], 1.5)
        self.assertEqual(f['waso_minutes'], .5)
        self.assertEqual(f['rem_latency_minutes'], 2.5)
        self.assertEqual(f['n1_fraction'], 1/6)
        self.assertEqual(f['transitions_per_valid_hour'], 4*120/6)
        self.assertEqual(f['sleep_to_wake_per_sleep_hour'], 2*120/3)
        self.assertEqual(structure(np.array([9, 0, 5])), {})
        self.assertTrue(np.isnan(structure(np.array([1]))['rem_latency_minutes']))
        self.assertEqual(structure(np.array([5,5,5,1,5,1,5,5,5,5]))['wake_bout_median_minutes'], 1.5)

    def test_boundary(self):
        asleep = np.array([False, True])
        x = np.zeros(120)
        x[59:62] = 1
        x[119] = 1
        f = event_features('arousal', x, asleep)
        self.assertEqual(f['arousal_rate'], 120)
        self.assertEqual(f['arousal_fraction'], 3/60)
        r = np.zeros(60)
        r[30:34] = [1, 2, 4, 5]
        f = event_features('resp', r, asleep)
        self.assertEqual(f['apnea_rate'], 120)
        self.assertEqual(f['apnea_fraction'], 2/30)
        self.assertEqual(f['rera_rate'], 120)
        with self.assertRaises(ValueError):
            event_features('limb', r[:-1], asleep)

    def test_replay(self):
        self.assertEqual(policies({D:.4, E:.4})['choose_DE'], 'D_fixed')
        s = read(ROOT/'scores.csv')
        t = read(ROOT/'inner_selection.csv')
        rows = replay(s, t)
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(list(summarize(rows))), 10)
        with self.assertRaises(ValueError):
            replay(s, t[:-1])

    def test_pair_counts_and_explanations(self):
        scores = pd.read_csv(ROOT/'events/event_scores.csv')
        self.assertEqual(len(scores), 128)
        for (cohort, protocol, model), g in scores.groupby(['cohort','protocol','model']):
            self.assertEqual(g.n.sum(), 1074 if cohort == 'complete' else 1103)
            self.assertEqual(g.positives.sum(), 84)
            self.assertEqual(g.split.nunique(), 3 if protocol == 'loso' else 5)
        main = scores.query("cohort == 'complete' and protocol == 'loso'")
        errors = pd.read_csv(ROOT/'events/pair_errors.csv')
        for site, g in errors.groupby('site'):
            for key in ('D','F'):
                ref = main[(main.split == site) & (main.model == key)].iloc[0]
                self.assertEqual(g.n_pairs.sum(), ref.pairs)
                auc = np.average((g[key+'_order']+1)/2, weights=g.n_pairs)
                self.assertAlmostEqual(auc, ref.age_auc)
        m = pd.read_csv(ROOT/'events/margin_changes.csv')
        np.testing.assert_allclose(m.F_margin-m.D_margin, m.filter(regex='_change$').sum(axis=1))


if __name__ == '__main__':
    unittest.main()
