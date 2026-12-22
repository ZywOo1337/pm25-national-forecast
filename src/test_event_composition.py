import unittest
import numpy as np
import pandas as pd
from national_event_composition import sample_conditional, CLASSES


class ConditionalSamplingTests(unittest.TestCase):
    def test_preserves_native_probability_when_conditioning(self):
        # Unit A has 9 rows, 2 onset-mid; B has 1 onset-mid. Conditioning must
        # give A mass 2/11, B 9/11, rather than uniform mass over the two units.
        inv = pd.DataFrame({'cohort_index':np.arange(13),
            'episode_key':[0]*9+[1,2,3,4],
            'stage':['onset']*2+['persistent_high']*7+['onset','onset','persistent_high','persistent_high'],
            'extreme':[False]*10+[True,False,True]})
        quota = dict(zip(CLASSES,[100000,1,1,1]))
        a = sample_conditional(inv,'EPISODE',quota,42)
        self.assertLess(abs(np.mean(a[:][a < 10] == 9)-9/11),.01)
        self.assertEqual(len(a),sum(quota.values()))
        np.testing.assert_array_equal(a,sample_conditional(inv,'EPISODE',quota,42))
        row = sample_conditional(inv,'ROW',quota,42)
        self.assertLess(abs(np.mean(row[row < 10] == 9)-1/3),.01)


if __name__ == '__main__': unittest.main()
