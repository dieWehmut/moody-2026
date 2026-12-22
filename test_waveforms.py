from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from unittest.mock import patch
import numpy as np
import pandas as pd
from unpack_moody import unpack, inventory
from waveforms import oxygen, spectrum


class TestWaveforms(unittest.TestCase):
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
