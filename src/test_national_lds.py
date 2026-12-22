import unittest
import numpy as np
from national_lds import fit_weights

class LDSWeightTests(unittest.TestCase):
    def test_rare_labels_get_bounded_weights_and_mean_one(self):
        labels=np.concatenate([np.full(1000,30.),np.full(100,100.),np.full(10,250.),[1940.]])
        weights,table,kernel=fit_weights(labels)
        self.assertAlmostEqual(float(weights.mean()),1.,places=6)
        self.assertGreater(weights[-1],weights[0])
        self.assertTrue((weights>=.25).all() and (weights<=5.).all())
        self.assertEqual(int(table['count'].sum()),len(labels));self.assertGreater(table.bin_lower.max(),1900)
        self.assertAlmostEqual(float(kernel.sum()),1.)
    def test_all_identical_targets_have_uniform_weights(self):
        weights,_,_=fit_weights(np.full(100,75.))
        np.testing.assert_allclose(weights,np.ones(100),rtol=1e-7)

if __name__=='__main__':unittest.main()
