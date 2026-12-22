import unittest
import numpy as np
import pandas as pd
from precursor_features import fast_hours,reference_hours,summaries,neighbor_indices,regional_day

class PrecursorTests(unittest.TestCase):
    def test_foreign_date_and_conflicting_duplicate_stay_excluded(self):
        content=b'date,hour,type,1001A,1002A\n20200101,23,PM10,10,\n20200101,23,PM10,20,5\n20200101,23,PM10,10,5\n20200102,23,PM10,999,999\n20200101,21,PM2.5,2,-1\n'
        c,a,_=fast_hours(content,pd.Timestamp('2020-01-01'));d,b,_=reference_hours(content,pd.Timestamp('2020-01-01'))
        self.assertEqual(c,d);np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isnan(a[1,23,0]));self.assertEqual(a[1,23,1],5)
    def test_ratio_uses_same_hour_and_keeps_inconsistent_measurement(self):
        a=np.full((2,24,2),np.nan,dtype='float32')
        a[0,20]=[10,40];a[1,20]=[20,20];a[0,23]=[100,100];a[1,22]=[50,50]
        x=summaries(a);np.testing.assert_array_equal(x[:,4],[.5,2.]);np.testing.assert_array_equal(x[:,5],[3,3])
        np.testing.assert_array_equal(x[:,0],[50,50]);np.testing.assert_array_equal(x[:,1],[1,1])
    def test_zero_pm10_does_not_create_infinite_ratio(self):
        a=np.full((2,24,1),np.nan,dtype='float32');a[:,23,0]=[4,0]
        x=summaries(a);self.assertTrue(np.isnan(x[0,4]));self.assertTrue(np.isnan(x[0,5]));self.assertEqual(x[0,0],0)
    def test_neighbor_self_excluded_and_insufficient_support_is_missing(self):
        catalog=pd.DataFrame(dict(lat=[30,30,30,np.nan],lon=[110,110.1,110.2,np.nan]))
        idx,dist=neighbor_indices(catalog);self.assertTrue((idx[3]==-1).all());self.assertNotIn(0,idx[0])
        raw=np.array([[5,10],[20,30],[40,50],[10,20]],dtype='float32')
        p25=np.full((4,6),np.nan,dtype='float32');p10=p25.copy();p25[:,0]=[5,20,40,10];p25[:,4]=[0,0,9,0]
        p10[:,0]=[10,30,50,20];p10[:,1]=[0,0,0,0]
        out=regional_day(raw,p25,p10,idx)
        self.assertEqual(out[0,0],30);self.assertTrue(np.isnan(out[0,2]));self.assertEqual(out[0,5],1)
    def test_invalid_coordinate_flag_and_illegal_latitude_are_not_neighbors(self):
        c=pd.DataFrame(dict(lat=[30,30,95],lon=[110,110.01,110],coordinate_valid=[True,False,True]))
        indices,_=neighbor_indices(c);self.assertTrue((indices==-1).all())

if __name__=='__main__':unittest.main()
