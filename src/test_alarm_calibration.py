import unittest
import numpy as np
from night_alarm_calibration import operating,calibration_cut

class CalibrationTests(unittest.TestCase):
    def test_truth_threshold_does_not_follow_prediction_cut(self):
        result=operating([74,76,80],[80,70,90],85)
        self.assertEqual((result['TP'],result['FP'],result['FN'],result['TN']),(1,0,1,1))
        self.assertEqual(result['recall'],.5)
    def test_ties_do_not_exceed_declared_negative_rate(self):
        y=np.zeros(100);p=np.r_[np.ones(90),np.full(10,2.)]
        cut=calibration_cut(y,p,.05);self.assertEqual(cut,2.)
        self.assertLessEqual(operating(y,p,cut)['false_positive_rate'],.05)

if __name__=='__main__':unittest.main()
