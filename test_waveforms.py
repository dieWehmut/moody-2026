from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from unittest.mock import patch
import numpy as np
import pandas as pd
from unpack_moody import unpack, inventory
from types import SimpleNamespace
from waveforms import oxygen, spectrum, central_leads
from verify_waveforms import differences
from waveforms import METHODS


class TestWaveforms(unittest.TestCase):
    def test_paired_scores(self):
        df = pd.DataFrame({k:[.8,.7,.4,.2] for k in METHODS})
        df['target'] = [1,1,0,0]
        df['age'] = [64,64,64,64]
        df['F_eeg'] = .5
        df['F_both'] = 1-df['F']
        diff,boot = differences(df,np.random.default_rng(4),repeats=37)
        self.assertEqual(len(boot),37)
        for values in (diff,boot):
            self.assertTrue((values[:,list(METHODS).index('F_eeg')]==-.5).all())
            self.assertTrue((values[:,list(METHODS).index('F_both')]==-1).all())
            self.assertTrue((values[:,list(METHODS).index('F')]==0).all())

    def test_derived_lead(self):
        def channel(x, unit='uV', hz=200):
            return SimpleNamespace(data=np.array(x),physical_dimension=unit,sampling_frequency=hz)
        labels = {'C4':channel([0.01,0.03],'mV'), 'M1':channel([3,10])}
        x, hz, method = next(central_leads(labels))
        np.testing.assert_allclose(x,[7,20])
        self.assertEqual((hz, method),(200,'derived'))
        labels['M1'] = channel([1,2],hz=100)
        self.assertEqual(list(central_leads(labels)),[])
        labels['M1'] = channel([1])
        self.assertEqual(list(central_leads(labels)),[])
        labels['M1'] = channel([1,2],unit='unknown')
        self.assertEqual(list(central_leads(labels)),[])
        labels['C4M1'] = channel([12,25])
        self.assertEqual(next(central_leads(labels))[2],'recorded')

    def test_oxygen(self):
        self.assertEqual(oxygen(np.array([0,0,92])), {})
        self.assertEqual(oxygen(np.array([95,94,92,89,0]))['below_90'], .25)
        self.assertAlmostEqual(oxygen(np.array([.97,.98,.99]))['oxygen_median'],98)

    def test_eeg(self):
        hz = 128
        x = 40*np.sin(2*np.pi*10*np.arange(30*hz*12)/hz)
        self.assertGreater(spectrum(x,hz,np.full(12,2))['alpha'],.99)
        self.assertEqual(spectrum(x,hz,np.full(12,3)),{})

    def test_extract_and_resume(self):
        with TemporaryDirectory() as temp, patch('unpack_moody.STATS', {'small':(1,0,0)}), \
                patch('unpack_moody.shutil.disk_usage') as space:
            space.return_value.free = 2_000_000_000_000
            root = Path(temp)
            meta = root/'caisr/small/demographics.csv'
            meta.parent.mkdir(parents=True)
            meta.write_bytes(b'demo')
            name = 'physiological_data/I0002/sub-test_ses-1.edf'
            archive = root/'sample.zip'
            with ZipFile(archive,'w') as z:
                z.writestr(name,b'sample')
                z.writestr('demographics.csv', b'demo')
            unpack(archive,root)
            (root/'unpacked/small'/name).unlink()
            unpack(archive,root)
            self.assertEqual((root/'unpacked/small'/name).read_bytes(),b'sample')
            with ZipFile(archive,'a') as z:
                z.writestr('../escape',b'bad')
            with ZipFile(archive) as z, self.assertRaises(ValueError):
                inventory(z)

    def test_scale(self):
        table = pd.read_csv(Path(__file__).parent/'events/scale_scores.csv')
        self.assertEqual(len(table),48)
        for _, group in table.groupby('site'):
            self.assertEqual(len(group[['test_n','test_pos','pairs']].drop_duplicates()),1)
            self.assertEqual(group.training.nunique(),2)
        for _, group in table.groupby(['training','model']):
            self.assertEqual(group.test_n.sum(),5401)
            self.assertEqual(group.test_pos.sum(),412)


if __name__ == '__main__':
    unittest.main()
