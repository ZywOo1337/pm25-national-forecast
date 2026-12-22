import unittest
import numpy as np
from report_temporal import bootstrap_difference, rmse_difference


class BlockTests(unittest.TestCase):
    def test_identical_predictors_have_zero_interval_with_missing_days(self):
        observed=np.linspace(10,150,365)
        data=np.column_stack([observed,observed+3,observed+3])
        data[10:14]=np.nan
        np.testing.assert_array_equal(bootstrap_difference([data],repeats=30),np.zeros((2,2)))

    def test_difference_direction(self):
        data=np.array([[50.,53.,51.],[100.,103.,101.]])
        self.assertAlmostEqual(rmse_difference(data),-2.)
        self.assertAlmostEqual(rmse_difference(data,True),-2.)

    def test_reproducible_blocks(self):
        rng=np.random.default_rng(1)
        data=rng.normal(100,5,(365,3))
        np.testing.assert_array_equal(bootstrap_difference([data],repeats=30),bootstrap_difference([data],repeats=30))


if __name__=='__main__': unittest.main()
