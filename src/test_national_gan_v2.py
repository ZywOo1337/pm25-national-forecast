import unittest
import numpy as np
import torch
from national_gan_v2 import TailGenerator,TailDiscriminator,label_scales,target_loss

class TailTests(unittest.TestCase):
    def test_label_scale_preserves_large_high_values(self):
        labels=np.array([0.,20.,75.,76.,150.,1940.],dtype='float32');high=labels>75
        m,s=label_scales(labels,high)
        self.assertTrue(np.isfinite(m).all() and np.isfinite(s).all())
        np.testing.assert_array_equal(labels,np.array([0.,20.,75.,76.,150.,1940.]))
        self.assertGreater(s[0],1.)
    def test_label_support_and_separate_head_gradient(self):
        g=TailGenerator(3,2,np.ones(6),np.ones(6),[3.,-1.],[1.,1.])
        d=TailDiscriminator(3,2)
        context=(torch.tensor([0,1,2,0]),torch.tensor([0,1,0,1]),torch.zeros(4,2),torch.tensor([0.,1.,0.,1.]),torch.randn(4,7,13))
        z=g(torch.randn(4,8,16),*context);raw=g.inverse(z)
        self.assertTrue((raw[context[3].bool(),-1,0]>75).all())
        self.assertTrue((raw[~context[3].bool(),-1,0]<=75).all())
        d(z,*context).mean().backward()
        self.assertGreater(float(g.label_head.weight.grad.abs().sum()),0.)
    def test_target_penalty_zero_for_identical_and_detects_collapsed_labels(self):
        real=torch.randn(32,8,6);high=torch.cat([torch.zeros(16),torch.ones(16)])
        self.assertEqual(float(target_loss(real,real,high)),0.)
        fake=real.clone();fake[:,-1,0]=fake[:,-1,0].mean();fake.requires_grad_()
        penalty=target_loss(fake,real,high);self.assertGreater(float(penalty.detach()),0.)
        penalty.backward();self.assertTrue(torch.isfinite(fake.grad).all())

if __name__=='__main__':unittest.main()
