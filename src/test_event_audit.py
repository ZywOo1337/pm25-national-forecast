import unittest
import numpy as np
from audit_pollution_events import segments,stages

class EventTests(unittest.TestCase):
    def test_missing_days_and_threshold_end_episodes(self):
        self.assertEqual(segments(np.array([80.,90.,np.nan,90.,75.,80.])),[(0,2),(3,4),(5,6)])
    def test_stage_uses_both_origin_and_target(self):
        labels=stages(np.array([80.,90.,50.,50.]),np.array([75.,80.,90.,40.]))
        np.testing.assert_array_equal(labels,['onset','persistent_high','recovery','ordinary'])

if __name__=='__main__':unittest.main()
