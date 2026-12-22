import unittest
import numpy as np
import pandas as pd
import torch
from national_matched_train import batch_inputs, MatchedForecast
from national_train import fit_transform

class MatchedInputTests(unittest.TestCase):
    def test_station_and_grid_axes_are_distinct(self):
        air=torch.arange(10*3*12).reshape(10,3,12).float()
        met=torch.arange(10*2*26).reshape(10,2,26).float()
        d=torch.tensor([7,9]); s=torch.tensor([2,0]); g=torch.tensor([0,1])
        x=batch_inputs(air,met,d,s,g,True)
        torch.testing.assert_close(x[0,:,:12],air[:7,2])
        torch.testing.assert_close(x[0,:,12:],met[:7,0])
        torch.testing.assert_close(x[1,:,12:],met[2:9,1])
        with self.assertRaises(AssertionError): batch_inputs(air,met,d,s,torch.tensor([-1,1]),True)

    def test_weather_statistics_ignore_future_and_duplicate_station_mapping(self):
        raw=np.arange(11*2*13,dtype='float32').reshape(11,2,13)
        train=pd.DataFrame({'target_date_index':[7,7,8],'station_index':[0,0,0]})
        _,a=fit_transform(raw,train)
        modified=raw.copy(); modified[8:]=1e8; modified[:,1]=-1e8
        _,b=fit_transform(modified,train.drop_duplicates())
        for name in ['median','mean','std']: np.testing.assert_array_equal(a[name],b[name])

    def test_weather_forecast_dimensions_and_gradient(self):
        model=MatchedForecast(3,38)
        p=model(torch.randn(4,7,38),torch.tensor([0,1,2,0]),torch.randn(4,2),torch.ones(4))
        p.square().mean().backward()
        self.assertEqual(tuple(p.shape),(4,))
        self.assertTrue(torch.isfinite(model.lstm.weight_ih_l0.grad).all())

if __name__=='__main__': unittest.main()
