import unittest
import numpy as np
import pandas as pd
from waveform_scale import rotations, paired, METHODS


class ScaleTest(unittest.TestCase):
    def test_missing_and_overlap(self):
        base = pd.DataFrame(dict(site=list('ABCABCABC'),complete=[True]*9))
        from waveforms import OXY, EEG
        base[OXY+EEG] = 1.
        base.loc[4,'alpha'] = np.nan
        for flag,size in [(False,6),(True,5)]:
            seen=[]
            for site,test,trains in rotations(base.iloc[:3],base,flag):
                self.assertFalse(set(test.index)&{0,1,2})
                for part in trains.values():
                    self.assertNotIn(site,set(part.site))
                seen.extend(test.index)
            self.assertEqual(len(set(seen)),size)

    def test_pairing(self):
        y=np.array([1,1,0,0])
        pred={k+'_'+m:y.copy() for k in ['Small','Large'] for m in METHODS}
        pred['Small_F_both']=1-y
        _,d,w=paired('A',y,np.ones(4)*40,pred,np.random.default_rng(1),40)
        self.assertEqual(d[-1],1.)
        self.assertTrue((w[:,-1]==1).all())


if __name__=='__main__':
    unittest.main()
