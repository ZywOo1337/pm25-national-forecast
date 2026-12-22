"""Semantic forecasting and cache-equivalence checks without study data."""
import unittest
import numpy as np
import torch
from strong_baseline import ACTIVE,CAT_COLUMN,MLPForecast,TCNForecast,decode_tree,original_weights


class StrongTests(unittest.TestCase):
    def test_tree_compression_retains_all_live_channels(self):
        rng=np.random.default_rng(42);x=np.zeros((8,7,74),dtype='float32');x[:,:,ACTIVE]=rng.normal(size=(8,7,28))
        packed=np.column_stack([x[:,:,ACTIVE].reshape(8,196),rng.normal(size=(8,3)),np.arange(8)]).astype('float32')
        np.testing.assert_array_equal(x,decode_tree(packed));self.assertEqual(CAT_COLUMN,199)
    def test_zero_mlp_head_is_persistence(self):
        model=MLPForecast(9).eval()
        with torch.no_grad():model.head[-1].weight.zero_();model.head[-1].bias.zero_()
        base=torch.randn(8);p=model(torch.randn(8,7,74),torch.arange(8),torch.randn(8,2),base)
        torch.testing.assert_close(p,base,rtol=0,atol=0)
    def test_zero_tcn_head_is_persistence(self):
        model=TCNForecast(9,input_features=74).eval()
        with torch.no_grad():model.head[-1].weight.zero_();model.head[-1].bias.zero_()
        base=torch.randn(8);p=model(torch.randn(8,7,74),torch.arange(8),torch.randn(8,2),base)
        torch.testing.assert_close(p,base,rtol=0,atol=0)
    def test_tcn_prefix_causality(self):
        model=TCNForecast(9,input_features=74).eval();x=torch.randn(4,84,7);changed=x.clone();changed[:,:,4:]+=100
        with torch.no_grad():a=model.blocks(x);b=model.blocks(changed)
        torch.testing.assert_close(a[:,:,:4],b[:,:,:4],rtol=0,atol=0)
    def test_weights_use_original_strict_threshold(self):
        values=np.array([74.9,75.,np.nextafter(np.float32(75),np.float32(100)),150.],dtype='float32')
        np.testing.assert_array_equal(original_weights(values),[1,1,2,2])
    def test_channel_lag_order(self):
        x=np.zeros((1,200),dtype='float32');x[0,:196]=np.arange(196)
        restored=decode_tree(x)
        for lag in range(7):np.testing.assert_array_equal(restored[0,lag,ACTIVE],np.arange(lag*28,(lag+1)*28))


if __name__=='__main__':unittest.main()
