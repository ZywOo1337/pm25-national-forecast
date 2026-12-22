import unittest
import numpy as np
import pandas as pd
from run_experiments import make_samples, split_samples, metrics


class ProtocolTests(unittest.TestCase):
    def frame(self):
        dates = pd.date_range('2020-01-01', '2023-02-01')
        return pd.DataFrame({'PM2.5': np.arange(len(dates), dtype=float), 'NO2': 10.}, index=dates)

    def test_future_changes_do_not_change_past_features(self):
        raw = self.frame()
        before = make_samples(raw)
        origin = pd.Timestamp('2021-06-01')
        raw.loc[raw.index > origin, :] = 99999
        after = make_samples(raw)
        features = before.columns.difference(['y', 'target_date'])
        pd.testing.assert_series_equal(before.loc[origin, features], after.loc[origin, features])
        self.assertNotEqual(before.loc[origin, 'y'], after.loc[origin, 'y'])

    def test_calendar_gap_not_next_row(self):
        raw = self.frame().drop(pd.Timestamp('2021-06-02'))
        self.assertNotIn(pd.Timestamp('2021-06-01'), make_samples(raw).index)

    def test_missing_labels_never_imputed(self):
        raw = self.frame()
        raw.loc['2021-06-02', 'PM2.5'] = np.nan
        self.assertNotIn(pd.Timestamp('2021-06-01'), make_samples(raw).index)

    def test_target_date_split(self):
        train, val, test = split_samples(make_samples(self.frame()))
        self.assertEqual(train.target_date.max(), pd.Timestamp('2020-12-31'))
        self.assertEqual(val.target_date.min(), pd.Timestamp('2021-01-01'))
        self.assertEqual(test.target_date.min(), pd.Timestamp('2023-01-01'))

    def test_event_metrics(self):
        result = metrics([50, 100], [50, 80])
        self.assertEqual(result['RMSE_above75'], 20.)
        self.assertEqual(result['n_above75'], 1)
        self.assertEqual(result['recall_above75'], 1.)


if __name__ == '__main__':
    unittest.main()
