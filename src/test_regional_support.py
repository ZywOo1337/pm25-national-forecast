"""Behavioral checks for OOF support rejection and unavailable-support fallback."""
import unittest
import numpy as np
import pandas as pd
from regional_generation_v2 import gate_labels,support_bounds


class SupportTests(unittest.TestCase):
    def bounds(self):
        return pd.DataFrame([dict(category=c,origin_last_high=h,low=-5.,high=10.) for c in range(4) for h in [False,True]])

    def test_missing_support_never_uses_candidate(self):
        labels,reason=gate_labels(np.array([999.],dtype='float32'),np.array([165.]),np.array([np.nan]),np.array([1]),np.array([False]),self.bounds())
        np.testing.assert_array_equal(labels,[165.]);np.testing.assert_array_equal(reason,[0])

    def test_closed_support_and_rejection_keep_true_peak(self):
        labels,reason=gate_labels(np.array([95.,110.,111.]),np.array([170.,180.,1400.]),np.array([100.,100.,100.]),np.array([1,1,1]),np.array([False]*3),self.bounds())
        np.testing.assert_array_equal(labels,[95.,110.,1400.]);np.testing.assert_array_equal(reason,[2,2,1])

    def test_group_assignment_applies_own_origin_state(self):
        bounds=self.bounds();bounds.loc[bounds.category.eq(2)&bounds.origin_last_high,'high']=100.
        labels,reason=gate_labels(np.array([150.,150.]),np.array([200.,200.]),np.array([100.,100.]),np.array([2,2]),np.array([False,True]),bounds)
        np.testing.assert_array_equal(labels,[200.,150.]);np.testing.assert_array_equal(reason,[1,2])

    def test_statistics_exclude_diagnostics_and_missing_teacher(self):
        index=pd.DataFrame(dict(split=['train']*12,target_date_index=[1]*12,station_index=range(12),label_pm25=[100.,110.,9999.]*4))
        pool=pd.DataFrame(dict(cohort_index=range(12),category=np.repeat(range(4),3),diagnostic=[False,False,True]*4,episode_key=range(12)))
        hour=np.ones((2,12,1))*50;teacher=np.array([90.,np.nan,0.]*4)
        bounds=support_bounds(pool,index,hour,teacher)
        np.testing.assert_array_equal(bounds.low,10.);np.testing.assert_array_equal(bounds.high,10.)
        self.assertTrue(bounds.alpha.eq(0).all());self.assertEqual(int(bounds.rows.sum()),4)

    def test_statistics_reject_development_labels(self):
        index=pd.DataFrame(dict(split=['development_test'],target_date_index=[1],station_index=[0],label_pm25=[100.]))
        pool=pd.DataFrame(dict(cohort_index=[0],category=[0],diagnostic=[False],episode_key=[1]))
        with self.assertRaises(AssertionError):support_bounds(pool,index,np.ones((2,1,1)),np.array([90.]))


if __name__=='__main__':unittest.main()
