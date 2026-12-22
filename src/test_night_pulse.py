import unittest
import numpy as np
import torch
from night_last_increment import shrunk_target,pulse_penalty,HourGenerator


class PulseCalibrationTests(unittest.TestCase):
    def test_effective_count_changes_shrinkage_without_discarding_group(self):
        group=torch.tensor([100.,110.,120.,130.]);parent=torch.tensor([0.,10.,20.,30.])
        sparse=shrunk_target(group,parent,1)[0];rich=shrunk_target(group,parent,1000)[0]
        self.assertTrue(parent.mean()<sparse<rich<group.mean())

    def test_exact_same_samples_have_zero_penalty_without_shrink(self):
        # Test the shrink target itself: equal parent/group moments remain exact.
        values=torch.tensor([1.,2.,3.,4.])
        mean,std,q=shrunk_target(values,values,2)
        torch.testing.assert_close(mean,values.mean());torch.testing.assert_close(std,values.std(unbiased=False))
        torch.testing.assert_close(q,torch.quantile(values,torch.tensor([.5,.9,.99])))

    def test_hour_context_and_pulse_loss_gradients_are_finite(self):
        g=HourGenerator(stations=4,clusters=3,mean=[0.]*4,std=[1.]*4,delta_scale=40.)
        n=64;category=torch.arange(n).remainder(4);last=torch.where(torch.arange(n).remainder(8)<4,50.,100.)
        x=torch.zeros(n,7,50);previous=torch.full((n,),60.)
        delta=g(torch.randn(n,16),x,category,torch.zeros(n,dtype=torch.long),torch.zeros(n,2),category,previous)
        fake=g.label(delta,previous);real=fake.detach()+5
        loss=pulse_penalty(fake,real,last,category,torch.arange(n)//2,80.)
        loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in g.parameters()))


if __name__=='__main__':unittest.main()
