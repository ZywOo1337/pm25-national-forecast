import unittest
import numpy as np
import torch
from scene_dependence import covariance_loss,nearest_positions,transfer_hour


class SceneTests(unittest.TestCase):
    def test_missing_context_values_and_gradients_excluded(self):
        real=torch.arange(12,dtype=torch.float64);fake=(real*.7).requires_grad_();x=real[:,None].clone();valid=torch.ones((12,1),dtype=torch.bool);valid[-4:]=False
        cat=torch.zeros(12,dtype=torch.long);a=covariance_loss(fake,real,x,valid,cat)
        x[-4:]=float('nan');b=covariance_loss(fake,real,x,valid,cat)
        torch.testing.assert_close(a,b);b.backward();torch.testing.assert_close(fake.grad[-4:],torch.zeros(4,dtype=torch.float64))

    def test_small_group_returns_differentiable_zero(self):
        fake=torch.ones(7,requires_grad=True);r=covariance_loss(fake,torch.arange(7.),torch.ones(7,1),torch.ones(7,1,dtype=torch.bool),torch.zeros(7,dtype=torch.long))
        self.assertEqual(r.item(),0);r.backward();torch.testing.assert_close(fake.grad,torch.zeros(7))

    def test_covariance_offset_invariance(self):
        real=torch.arange(10,dtype=torch.float64);value=covariance_loss(real+100,real,real[:,None],torch.ones(10,1,dtype=torch.bool),torch.zeros(10,dtype=torch.long))
        self.assertAlmostEqual(value.item(),0)

    def test_same_episode_excluded_and_distance_ties_stable(self):
        p,v=nearest_positions(torch.tensor([[0.]],dtype=torch.float64),torch.tensor([[0.],[0.],[1.]],dtype=torch.float64),torch.tensor([7]),torch.tensor([7,8,9]))
        np.testing.assert_array_equal(p.numpy(),[[1,2,0]]);np.testing.assert_array_equal(v.numpy(),[[True,True,False]])

    def test_no_different_episode_means_no_valid_neighbor(self):
        _,valid=nearest_positions(torch.tensor([[0.]]),torch.tensor([[0.],[1.]]),torch.tensor([2]),torch.tensor([2,2]))
        self.assertFalse(valid.any())

    def test_increment_transfer_and_synthetic_support_projection(self):
        y=np.array([100.,200.,1400.],dtype='float32');original=y.copy()
        result,raw=transfer_hour(y,np.array([100.,160.,140.]),np.array([0.,10.,50.]),np.array([0,1,1]))
        np.testing.assert_array_equal(raw,[0.,50.,1310.]);self.assertGreater(result[0],75);self.assertGreater(result[1],150);self.assertEqual(result[2],1310.)
        np.testing.assert_array_equal(y,original)


if __name__=='__main__':unittest.main()
