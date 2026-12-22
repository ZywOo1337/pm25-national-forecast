import unittest
import numpy as np
import pandas as pd
from report_national_comparison import ensemble,paired_blocks

class ComparisonTests(unittest.TestCase):
    def test_ensemble_averages_predictions_and_rejects_misalignment(self):
        a=pd.DataFrame({'station':['A','B'],'target_date':pd.to_datetime(['2023-01-01','2023-01-01']),'y':[80.,90.],'prediction':[50.,70.]})
        b=a.copy(); b.prediction=[70.,90.]
        np.testing.assert_array_equal(ensemble([a,b]).prediction,[60.,80.])
        with self.assertRaises(AssertionError): ensemble([a,b.iloc[::-1].reset_index(drop=True)])

    def test_identical_predictions_have_zero_paired_differences(self):
        dates=pd.date_range('2023-01-01',periods=60)
        a=pd.DataFrame({'station':['A']*60,'target_date':dates,'y':np.arange(60)+60.,'prediction':np.arange(60)+58.})
        rows=paired_blocks(a,a.copy())
        self.assertEqual(len(rows),6)
        for row in rows:
            self.assertEqual(row['delta_RMSE'],0.)
            self.assertEqual(row['ci_low'],0.)
            self.assertEqual(row['ci_high'],0.)

if __name__=='__main__': unittest.main()
