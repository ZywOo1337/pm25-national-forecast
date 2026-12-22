import unittest
import numpy as np
import pandas as pd
import torch
from national_train import fit_transform, gather, Forecast, score

class NationalTrainingTests(unittest.TestCase):
    def test_transform_excludes_future_and_unused_stations(self):
        raw=np.arange(12*3*6,dtype='float32').reshape(12,3,6)
        raw[2,0,1]=np.nan
        train=pd.DataFrame({'target_date_index':[7,8],'station_index':[0,0]})
        _, first=fit_transform(raw,train)
        changed=raw.copy(); changed[8:]=1e9; changed[:,1:]=-1e9
        _, second=fit_transform(changed,train)
        for key in ['median','mean','std']:
            np.testing.assert_array_equal(first[key],second[key])
        self.assertEqual(first['unique_training_input_days'],8)

    def test_gather_excludes_target_and_keeps_order(self):
        daily=torch.arange(12*2*12).reshape(12,2,12).float()
        result=gather(daily,torch.tensor([9,7]),torch.tensor([1,0]))
        torch.testing.assert_close(result[0],daily[2:9,1])
        torch.testing.assert_close(result[1],daily[:7,0])

    def test_forward_gradient_and_threshold(self):
        model=Forecast(3)
        p=model(torch.randn(4,7,12),torch.tensor([0,1,2,0]),torch.randn(4,2),torch.ones(4))
        p.square().mean().backward()
        self.assertEqual(tuple(p.shape),(4,))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertEqual(score(np.array([74.,75.,76.]),np.array([74.,75.,76.]))['n_high'],1)

if __name__=='__main__': unittest.main()
