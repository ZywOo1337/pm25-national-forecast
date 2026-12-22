import unittest
import numpy as np
import pandas as pd
from national_preprocess import summarize_day,parse_source

class NationalDailyTests(unittest.TestCase):
    def test_duplicate_station_columns_not_duplicate_samples(self):
        source=b'date,hour,type,1001A,1001A,9999Z\n20200101,0,PM2.5,10,10,99\n20200101,1,PM2.5,10,20,99\n'
        f,stations,q=parse_source(source)
        self.assertEqual(stations,['1001A','9999Z'])
        self.assertEqual(f['1001A'].iloc[0],10.)
        self.assertTrue(np.isnan(f['1001A'].iloc[1]))
        self.assertEqual(q['duplicate_column_conflicts'],1)
    def test_twenty_distinct_hours_and_conflicts(self):
        f=pd.DataFrame({'date':[20200101]*24,'hour':range(24),'type':['PM2.5']*24,'1001A':[100.]*24,'9999Z':[200.]*20+[np.nan]*4})
        d,q=summarize_day(f,['1001A','9999Z'],pd.Timestamp('2020-01-01'))
        self.assertEqual(d['PM2.5'].tolist(),[100.,200.])
        f.loc[19,'9999Z']=np.nan
        f=pd.concat([f,pd.DataFrame({'date':[20200101],'hour':[0],'type':['PM2.5'],'1001A':[300.],'9999Z':[200.]})],ignore_index=True)
        d,q=summarize_day(f,['1001A','9999Z'],pd.Timestamp('2020-01-01'))
        self.assertEqual(d['PM2.5_hours'].tolist(),[23,19])
        self.assertTrue(np.isnan(d['PM2.5'].iloc[1]))
        self.assertEqual(q['conflicting_values'],1)
    def test_extreme_retained_negative_and_future_day_excluded(self):
        f=pd.DataFrame({'date':[20200101]*23+[20200102],'hour':range(24),'type':['PM2.5']*24,'1001A':[1000.]*22+[-2.,9999.]})
        d,q=summarize_day(f,['1001A'],pd.Timestamp('2020-01-01'))
        self.assertEqual(d['PM2.5'].iloc[0],1000.)
        self.assertEqual(d['PM2.5_hours'].iloc[0],22)
        self.assertEqual(q['invalid_keys'],1)
        self.assertEqual(q['invalid_values'],1)

if __name__=='__main__': unittest.main()
