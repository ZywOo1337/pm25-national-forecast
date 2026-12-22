"""Meaningful sampling checks: unequal site counts and missing calendar observations."""
import unittest
import numpy as np
from national_event_sampling import sample_units
from audit_pollution_events import segments


class CountingUnitTests(unittest.TestCase):
    def test_dense_unit_does_not_dominate(self):
        # A nine-station unit and a one-station unit must get similar total mass.
        ids = np.arange(10)
        keys = np.array([0]*9 + [1])
        samples, units = sample_units(ids, keys, 100000, 42)
        self.assertEqual(units, 2)
        self.assertLess(abs(np.mean(samples == 9)-.5), .01)
        # Equal selection within the dense unit, rather than always its first station.
        proportions = np.bincount(samples, minlength=10)[:9] / np.sum(samples != 9)
        np.testing.assert_allclose(proportions, 1/9, atol=.01, rtol=0)
        np.testing.assert_array_equal(samples, sample_units(ids, keys, 100000, 42)[0])

    def test_missing_calendar_day_splits_episode(self):
        self.assertEqual(segments([80, 90, np.nan, 100, 75, 90]), [(0, 2), (3, 4), (5, 6)])


if __name__ == '__main__': unittest.main()
