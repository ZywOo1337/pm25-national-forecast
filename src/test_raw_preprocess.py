"""Check scientifically consequential cleaning decisions with adversarial examples."""
import unittest
import numpy as np
import pandas as pd
from preprocess_raw import clean_day

class RawCleaningTests(unittest.TestCase):
    def test_conflicts_negatives_extremes_and_wrong_day(self):
        frame = pd.DataFrame({'date':[20200101]*5+[20200102],
                              'hour':[0,0,1,2,3,4],
                              'type':['PM2.5']*6,
                              'A':[10,20,-1,999,0,33]})
        result,qc = clean_day(frame,pd.Timestamp('2020-01-01'),['A','B'])
        a = result.loc[result.station.eq('A')].reset_index(drop=True)
        self.assertEqual(len(result),48)
        self.assertTrue(np.isnan(a.loc[0,'PM2.5']))
        self.assertTrue(np.isnan(a.loc[1,'PM2.5']))
        self.assertEqual(a.loc[2,'PM2.5'],999)
        self.assertEqual(a.loc[3,'PM2.5'],0)
        self.assertTrue(np.isnan(a.loc[4,'PM2.5']))
        self.assertTrue(result.loc[result.station.eq('B'),'PM2.5'].isna().all())
        self.assertEqual(qc['bad_key_rows'],1)
        self.assertEqual(qc['conflicting_values'],1)
        self.assertEqual(qc['negative_values'],1)

    def test_identical_duplicate_not_double_counted_and_rolling_type_excluded(self):
        frame = pd.DataFrame({'date':[20200101]*3,'hour':[0,0,1],
                              'type':['PM2.5','PM2.5','PM2.5_24h'],'A':[10,10,55]})
        result,qc = clean_day(frame,pd.Timestamp('2020-01-01'),['A'])
        self.assertEqual(result['PM2.5'].count(),1)
        self.assertEqual(result['PM2.5'].iloc[0],10)
        self.assertEqual(qc['conflicting_values'],0)

    def test_header_only_preserves_missing(self):
        result,_ = clean_day(pd.DataFrame(),pd.Timestamp('2020-01-01'),['A'])
        self.assertEqual(len(result),24)
        self.assertTrue(result['PM2.5'].isna().all())

if __name__ == '__main__':
    unittest.main()
