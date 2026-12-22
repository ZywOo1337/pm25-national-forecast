import unittest
import numpy as np
from regional_gate_dose import shuffled_mask


class DoseTests(unittest.TestCase):
    def test_every_stratum_and_missing_support_preserved(self):
        keys=np.repeat([[0,0,3,2016],[1,1,9,2020]],30,axis=0)
        reason=np.tile(np.r_[np.zeros(4),np.ones(12),np.full(14,2)],2)
        mask=shuffled_mask(reason,keys,42)
        self.assertFalse(mask[reason==0].any())
        for group in [slice(0,30),slice(30,60)]:self.assertEqual(mask[group].sum(),14)
        self.assertGreater(int((mask!=(reason==2)).sum()),0)
        np.testing.assert_array_equal(mask,shuffled_mask(reason,keys,42))

    def test_missing_only_and_uniform_group(self):
        keys=np.zeros((6,4),dtype='int64');reason=np.array([0,0,2,2,2,2])
        np.testing.assert_array_equal(shuffled_mask(reason,keys,3),reason==2)


if __name__=='__main__':unittest.main()
