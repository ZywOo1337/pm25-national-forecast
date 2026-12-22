import unittest
import numpy as np
import torch
from national_gan import Context,SequenceGenerator,SequenceDiscriminator,statistical_penalty

class GANTests(unittest.TestCase):
    def test_only_past_weather_and_generated_label_support(self):
        context=Context(3,2); weather=torch.arange(4*7*13).reshape(4,7,13).float()
        station=torch.tensor([0,1,2,0]);cluster=torch.tensor([0,1,0,1]);season=torch.zeros(4,2);high=torch.tensor([0.,1.,0.,1.])
        c=context(station,cluster,season,high,weather)
        torch.testing.assert_close(c[:,:7,:13],weather)
        torch.testing.assert_close(c[:,-1,:13],weather[:,-1])
        g=SequenceGenerator(3,2,np.ones(6),np.ones(6),30.)
        raw=g.inverse(g(torch.randn(4,8,16),station,cluster,season,high,weather))
        self.assertEqual(tuple(raw.shape),(4,8,6))
        self.assertTrue(torch.isfinite(raw).all() and (raw>=0).all())
        self.assertTrue((raw[high.bool(),-1,0]>75).all())
        self.assertTrue((raw[~high.bool(),-1,0]<=75).all())

    def test_adversarial_gradient_reaches_generator(self):
        g=SequenceGenerator(3,2,np.ones(6),np.ones(6),30.);d=SequenceDiscriminator(3,2)
        args=(torch.tensor([0,1,2,0]),torch.tensor([0,1,0,1]),torch.randn(4,2),torch.ones(4),torch.randn(4,7,13))
        fake=g(torch.randn(4,8,16),*args)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(d(fake,*args),torch.ones(4))+.1*statistical_penalty(fake,torch.randn_like(fake))
        loss.backward()
        self.assertGreater(float(g.head.weight.grad.abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in g.parameters() if p.grad is not None))

if __name__=='__main__':unittest.main()
