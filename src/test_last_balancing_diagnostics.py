import unittest
import numpy as np
from verify_report_last_balancing import alarm_metrics


class AlarmDiagnosticTests(unittest.TestCase):
    def test_false_alarm_rate_and_false_alarm_fraction_are_different(self):
        y=np.array([80,100,20,30,40,50]);p=np.array([90,60,80,30,40,50])
        result=alarm_metrics(y,p,75)
        self.assertEqual((result['TP'],result['FP'],result['FN'],result['TN']),(1,1,1,3))
        self.assertEqual(result['precision'],.5);self.assertEqual(result['recall'],.5)
        self.assertEqual(result['false_positive_rate'],.25)
        self.assertEqual(result['false_alarm_fraction_among_predictions'],.5)

    def test_threshold_boundary_is_strict(self):
        result=alarm_metrics([75,76],[75,76],75)
        self.assertEqual((result['TP'],result['TN']),(1,1))


if __name__=='__main__':unittest.main()
