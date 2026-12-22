import sys
import unittest
from unittest.mock import patch
from report_national_gan_v2 import run_base_report

class ReportRoutingTests(unittest.TestCase):
    def test_default_outer_arguments_cannot_write_old_report(self):
        original=sys.argv
        with patch('report_national_gan_v2.base_report',side_effect=lambda:self.assertEqual(sys.argv[1:],['--run-name','national_gan_v2'])):
            run_base_report('national_gan_v2')
        self.assertIs(sys.argv,original)
    def test_restore_arguments_on_failure(self):
        original=sys.argv
        with patch('report_national_gan_v2.base_report',side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError):run_base_report('separate_run')
        self.assertIs(sys.argv,original)

if __name__=='__main__':unittest.main()
