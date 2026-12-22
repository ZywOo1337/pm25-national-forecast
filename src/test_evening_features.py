import unittest
import numpy as np
import pandas as pd
from national_evening_features import from_hours, extract_frame


class EveningInformationTests(unittest.TestCase):
    def test_daily_average_hides_real_late_pulse(self):
        x=np.r_[np.full(18,10.),np.full(6,100.)].astype('float32')[:,None]
        f,d,n=from_hours(x)
        np.testing.assert_array_equal(f[0],[100,100,67.5,90,0,6])
        self.assertEqual(float(d[0]),32.5);self.assertEqual(int(n[0]),24)

    def test_partial_evening_is_missing_without_losing_last_observation(self):
        x=np.arange(24,dtype='float32')[:,None];x[20:23]=np.nan
        f,d,n=from_hours(x)
        self.assertTrue(np.isnan(f[0,1:4]).all())
        self.assertEqual(float(f[0,0]),23);self.assertEqual(float(f[0,4]),0);self.assertEqual(float(f[0,5]),3)
        self.assertTrue(np.isfinite(d[0]));self.assertEqual(int(n[0]),21)

    def test_future_and_invalid_hour_rows_cannot_affect_origin_features(self):
        dates=[20200101]*24+[20200102,20200101]
        frame=pd.DataFrame({'date':dates,'hour':list(range(24))+[0,24],'type':['PM2.5']*26,
            '0001A':list(range(24))+[9999,9999]})
        f,d,n,q=extract_frame(frame,['0001A'],pd.Timestamp('2020-01-01'))
        self.assertEqual(float(f[0,0]),23);self.assertEqual(float(d[0]),11.5);self.assertEqual(int(n[0]),24)
        self.assertEqual(q['invalid_pm25_keys'],2)


if __name__=='__main__':unittest.main()
