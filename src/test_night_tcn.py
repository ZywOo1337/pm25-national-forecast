import unittest
import torch
from night_tcn_transfer import CausalBlock,TCNForecast

class CausalTests(unittest.TestCase):
    def test_future_steps_cannot_change_prefix(self):
        torch.manual_seed(42)
        model=torch.nn.Sequential(CausalBlock(60,32,1),CausalBlock(32,32,2),CausalBlock(32,32,4)).eval()
        x=torch.randn(4,60,7);altered=x.clone();altered[:,:,4:]+=100
        with torch.no_grad():a=model(x);b=model(altered)
        torch.testing.assert_close(a[:,:,:4],b[:,:,:4],rtol=0,atol=0)
    def test_output_shape_and_gradient(self):
        model=TCNForecast(5);x=torch.randn(3,7,50,requires_grad=True)
        y=model(x,torch.tensor([0,1,2]),torch.randn(3,2),torch.zeros(3));self.assertEqual(y.shape,(3,))
        y.square().mean().backward();self.assertTrue(torch.isfinite(x.grad).all())

if __name__=='__main__':unittest.main()
