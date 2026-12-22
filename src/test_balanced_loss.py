"""Independent mathematical checks; no dataset or checkpoint access."""
import unittest
import torch
from balanced_loss import bmc_loss, BMCLoss


class BMCChecks(unittest.TestCase):
    def tensors(self):
        return torch.tensor([-.2,.4,2.,3.],dtype=torch.float64,requires_grad=True),torch.tensor([0.,0.,1.,4.],dtype=torch.float64),torch.tensor(.7,dtype=torch.float64,requires_grad=True)
    def test_formula_and_gradients(self):
        p,y,sigma=self.tensors();a=bmc_loss(p,y,sigma.square());ga=torch.autograd.grad(a,(p,sigma))
        p,y,sigma=self.tensors();v=sigma.square()
        terms=[]
        for i in range(len(p)):
            distances=torch.stack([-(p[i]-t).square()/(2*v) for t in y])
            terms.append((torch.logsumexp(distances,0)+(p[i]-y[i]).square()/(2*v))*(2*v).detach())
        b=torch.stack(terms).mean();gb=torch.autograd.grad(b,(p,sigma))
        torch.testing.assert_close(a,b);torch.testing.assert_close(ga[0],gb[0]);torch.testing.assert_close(ga[1],gb[1])
    def test_permutation(self):
        p,y,s=self.tensors();order=torch.tensor([3,0,2,1]);torch.testing.assert_close(bmc_loss(p,y,s.square()),bmc_loss(p[order],y[order],s.square()))
    def test_units(self):
        p,y,s=self.tensors();scale=35.768
        torch.testing.assert_close(bmc_loss(p*scale,y*scale,(s*scale).square()),bmc_loss(p,y,s.square())*scale**2)
    def test_duplicate_labels_count_as_prior_mass(self):
        p=torch.zeros(2,dtype=torch.float64,requires_grad=True);y=torch.zeros_like(p)
        loss=bmc_loss(p,y,torch.tensor(1.,dtype=torch.float64))
        torch.testing.assert_close(loss,2*torch.log(torch.tensor(2.,dtype=torch.float64)))
        torch.testing.assert_close(torch.autograd.grad(loss,p)[0],torch.zeros_like(p))
    def test_singleton_has_no_prediction_gradient(self):
        p=torch.tensor([9.],requires_grad=True);loss=bmc_loss(p,torch.tensor([2.]),torch.tensor(1.))
        self.assertEqual(float(loss.detach()),0.);self.assertEqual(float(torch.autograd.grad(loss,p)[0]),0.)
    def test_collapsed_sigma_fails(self):
        criterion=BMCLoss()
        with torch.no_grad():criterion.noise_sigma.zero_()
        with self.assertRaises(AssertionError):criterion(torch.tensor([1.,2.]),torch.tensor([1.,2.]))


if __name__=='__main__':unittest.main()
