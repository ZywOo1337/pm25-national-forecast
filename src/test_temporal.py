import unittest
import numpy as np
import pandas as pd
import torch
from temporal_study import build_sequences, sign_prior, season_index, prior_table


class TemporalTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'PM2.5': np.arange(400,dtype=float), 'BLH':500., 'U10':1., 'V10':1., 'MDA8':50.}, index=pd.date_range('2018-01-01',periods=400))

    def test_sequence_alignment(self):
        raw=self.frame()
        x,y,origin,target=build_sequences(raw)
        np.testing.assert_array_equal(x[0,:,0], np.arange(7))
        self.assertEqual(y[0],7)
        self.assertEqual(target[0],pd.Timestamp('2018-01-08'))

    def test_missing_target_is_not_filled(self):
        raw=self.frame();raw.iloc[7,0]=np.nan
        x,y,origin,target=build_sequences(raw)
        self.assertNotIn(pd.Timestamp('2018-01-08'),target)
        self.assertTrue(np.isnan(x[0,:,0]).any())

    def test_no_future_input(self):
        raw=self.frame();before=build_sequences(raw)[0][0].copy()
        raw.iloc[7:,:]=99999
        np.testing.assert_array_equal(before,build_sequences(raw)[0][0])

    def test_prior_penalizes_positive_correlation_and_has_gradient(self):
        x=torch.arange(16,dtype=torch.float32).square().requires_grad_(True)
        v=torch.arange(16,dtype=torch.float32)
        loss,active=sign_prior(x,v,torch.zeros(16,dtype=torch.int64),[0])
        self.assertGreater(loss.item(),.9);self.assertEqual(active,1.)
        loss.backward();self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(),0.)

    def test_prior_negative_and_disabled(self):
        x=-torch.arange(16,dtype=torch.float32);v=-x
        loss,_=sign_prior(x,v,torch.zeros(16,dtype=torch.int64),[0])
        self.assertEqual(loss.item(),0.)
        loss,_=sign_prior(-x,v,torch.zeros(16,dtype=torch.int64),[])
        self.assertEqual(loss.item(),0.)

    def test_seasons(self):
        self.assertEqual(season_index(['2020-01-01','2020-04-01','2020-07-01','2020-10-01']).tolist(),[0,1,2,3])


if __name__=='__main__': unittest.main()
