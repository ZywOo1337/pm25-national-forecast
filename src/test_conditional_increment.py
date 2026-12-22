import unittest
import numpy as np
import torch
from national_conditional_increment import support_label, IncrementGenerator


class IncrementSupportTests(unittest.TestCase):
    def test_category_support_at_numerical_boundaries(self):
        z=torch.tensor([-100.,-20.,0.,20.,-100.,-20.,0.,20.])
        c=torch.tensor([0,0,0,0,1,1,1,1])
        y=support_label(z,c)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(((y[:4]>75)&(y[:4]<=150)).all())
        self.assertTrue((y[4:]>150).all())

    def test_real_history_phase_is_retained(self):
        torch.manual_seed(42)
        g=IncrementGenerator(4,3,[0.]*4,[1.]*4,40.)
        x=torch.zeros(4,7,38);previous=torch.tensor([50.,50.,200.,200.])
        c=torch.arange(4)
        delta=g(torch.zeros(4,16),x,torch.arange(4),torch.zeros(4,dtype=torch.long),torch.zeros(4,2),c,previous)
        y=g.label(delta,previous).detach().numpy()
        self.assertTrue((y>75).all());self.assertTrue((y[[1,3]]>150).all())
        np.testing.assert_array_equal(previous.numpy()<=75,[True,True,False,False])
        self.assertTrue((delta.detach().numpy()[[0,1]]>0).all())


if __name__=='__main__':unittest.main()
