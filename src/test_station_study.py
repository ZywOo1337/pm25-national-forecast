import unittest
import numpy as np
import pandas as pd
from station_study import build_windows, prepare
from report_stations import paired_interval

class StationTests(unittest.TestCase):
    def fixture(self):
        f=pd.DataFrame({'station':['A']*9,'date':pd.date_range('2020-01-01',periods=9),'PM2.5':np.arange(1,10,dtype=float),'NO2':np.arange(11,20,dtype=float)})
        i=pd.DataFrame({'station':['A','A'],'target_date':pd.to_datetime(['2020-01-08','2020-01-09']),'label_pm25':[8.,9.]})
        return f,i
    def test_calendar_and_future_exclusion(self):
        f,i=self.fixture()
        x,y=build_windows(f,i,['PM2.5','NO2'])
        np.testing.assert_equal(x[0,:,0],np.arange(1,8))
        changed=f.copy(); changed.loc[changed.date.ge('2020-01-08'),'NO2']=99999
        other,_=build_windows(changed,i,['PM2.5','NO2'])
        np.testing.assert_equal(x[0],other[0])
        np.testing.assert_equal(y,[8.,9.])
    def test_calendar_gap_rejected(self):
        f,i=self.fixture()
        with self.assertRaises(AssertionError): build_windows(f.drop(index=3),i,['PM2.5','NO2'])
    def test_preprocessor_training_only(self):
        f,i=self.fixture(); x,_=build_windows(f,i,['PM2.5','NO2'])
        train=np.array([True,False])
        a,imp,scaler=prepare(x,train,i,['A'])
        x[1]=100000
        b,imp2,scaler2=prepare(x,train,i,['A'])
        np.testing.assert_equal(a[0],b[0])
        np.testing.assert_equal(scaler.mean_,scaler2.mean_)
        np.testing.assert_equal(imp.statistics_,imp2.statistics_)
    def test_paired_blocks_identical_and_direction(self):
        a=pd.DataFrame({'station':['A','B']*28,'target_date':np.repeat(pd.date_range('2023-01-01',periods=28),2),'y':[100.]*56,'prediction':[110.]*56})
        same=paired_interval(a,a,replicates=30)
        self.assertEqual(same['delta_RMSE'],0.)
        self.assertEqual(same['RMSE_low'],0.)
        b=a.copy(); b['prediction']=100.
        improved=paired_interval(a,b,replicates=30)
        self.assertEqual(improved['delta_RMSE'],-10.)
        self.assertEqual(improved['RMSE_high'],-10.)

if __name__=='__main__': unittest.main()
