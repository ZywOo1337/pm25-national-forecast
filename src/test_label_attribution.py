"""CPU semantic tests for label attribution; no study data or fitting."""
import unittest

import numpy as np
import torch

from label_attribution import ACTIVE, collapse, decode_inputs, make_factor_targets
from strong_baseline import decode_tree


class LabelAttributionTests(unittest.TestCase):
    def test_duplicate_anchors_accumulate_weights_and_labels(self):
        raw = np.array([20., 100., 60., 120.], dtype='float32')
        local = np.array([1, 1, 3], dtype='int64')
        fake = np.array([80., 120., 180.], dtype='float32')
        weights, mean = collapse(raw, fake, local, 4.)
        np.testing.assert_array_equal(weights, [1., 6., 1., 4.])
        np.testing.assert_array_equal(mean, [5., 25., 15., 37.5])
        self.assertEqual(weights.dtype, np.dtype('float32'))
        self.assertEqual(mean.dtype, np.dtype('float32'))
        self.assertEqual(float(weights.sum()), 12.)

    def test_shared_prediction_objective_constant_and_gradient(self):
        # These labels and scale have exactly representable collapsed means.
        raw = np.array([20., 100., 60., 120.], dtype='float32')
        local = np.array([1, 1, 3], dtype='int64')
        fake = np.array([80., 120., 180.], dtype='float32')
        weights, mean = collapse(raw, fake, local, 4.)
        r = torch.from_numpy((raw / 4.).astype('float64'))
        f = torch.from_numpy((fake / 4.).astype('float64'))
        w = torch.from_numpy(np.where(raw > 75., 2., 1.))
        wf = torch.from_numpy(np.where(fake > 75., 2., 1.))
        total = torch.from_numpy(weights.astype('float64'))
        mu = torch.from_numpy(mean.astype('float64'))
        p = torch.tensor([1., 28., 11., 42.], dtype=torch.float64,
                         requires_grad=True)
        explicit = ((p - r).square() * w).sum() + ((p[local] - f).square() * wf).sum()
        collapsed = ((p - mu).square() * total).sum()
        constant = ((r - mu).square() * w).sum() + ((f - mu[local]).square() * wf).sum()
        torch.testing.assert_close(explicit, collapsed + constant, rtol=0., atol=1e-12)
        grad_explicit = torch.autograd.grad(explicit / total.sum(), p,
                                            retain_graph=True)[0]
        grad_collapsed = torch.autograd.grad(collapsed / total.sum(), p)[0]
        torch.testing.assert_close(grad_explicit, grad_collapsed, rtol=0., atol=1e-12)

    def test_exact_repetition_preserves_scaled_target(self):
        raw = np.array([20.125, 100.125, 75., 120.75], dtype='float32')
        local = np.array([1, 1, 3], dtype='int64')
        scale = 35.768383407
        weights, mean = collapse(raw, raw[local], local, scale)
        np.testing.assert_array_equal(mean, raw / scale)
        np.testing.assert_array_equal(weights, [1., 6., 1., 4.])

    def test_weights_use_source_raw_threshold_and_not_collapsed_mean(self):
        # A real low label becomes a high mean, while its original weight stays 1.
        # The second synthetic label is low: fake weights also come from raw labels.
        raw = np.array([70., 100., 75.], dtype='float32')
        fake = np.array([100., 60., 75.], dtype='float32')
        local = np.array([0, 1, 2], dtype='int64')
        weights, mean = collapse(raw, fake, local, 4.)
        np.testing.assert_array_equal(weights, [3., 3., 2.])
        np.testing.assert_allclose(mean * 4., [90., 260. / 3., 75.], rtol=1e-7)
        # The target-mean arm must keep the original real-label weights.
        factor_fake = np.array([100., 80., 150.], dtype='float32')
        factors = make_factor_targets(raw, local,
                                      {k: factor_fake for k in ['GAN', 'DONOR', 'NN']}, 4.)
        np.testing.assert_array_equal(factors['MEAN']['weights'], [1., 2., 1.])
        self.assertGreater(float(factors['MEAN']['target'][0] * 4.), 75.)
        self.assertGreater(float(factors['MEAN']['target'][2] * 4.), 75.)

    def test_scaled_float32_labels_are_aggregated_in_float64(self):
        raw = np.array([263.45159912109375, 171.5772247314453,
                        310.698974609375, 102.1232681274414], dtype='float32')
        fake = np.array([426.743408203125, 343.4577331542969,
                         397.1875305175781], dtype='float32')
        local = np.array([1, 1, 3], dtype='int64')
        scale = 35.768383407
        weights, mean = collapse(raw, fake, local, scale)
        base = np.where(raw > 75., 2., 1.)
        extra = np.where(fake > 75., 2., 1.)
        ref_weights = base + np.bincount(local, weights=extra, minlength=len(raw))
        ref_sum = base * (raw / scale).astype('float64')
        ref_sum += np.bincount(local, weights=extra * (fake / scale).astype('float64'),
                               minlength=len(raw))
        ref_mean = (ref_sum / ref_weights).astype('float32')
        np.testing.assert_array_equal(weights, ref_weights.astype('float32'))
        np.testing.assert_array_equal(mean, ref_mean)
        # This fixture distinguishes late scaling from the previous trainer's
        # float32 scale-then-aggregate semantics, including an affected anchor.
        late_sum = base * raw.astype('float64')
        late_sum += np.bincount(local, weights=extra * fake.astype('float64'),
                                minlength=len(raw))
        late_mean = (late_sum / ref_weights / scale).astype('float32')
        self.assertNotEqual(float(ref_mean[3]), float(late_mean[3]))

    def test_factorial_targets_and_same_weight_non_gan_controls(self):
        raw = np.array([20., 100., 60., 120.], dtype='float32')
        local = np.array([1, 1, 3], dtype='int64')
        fakes = dict(GAN=np.array([80., 120., 180.], dtype='float32'),
                     DONOR=np.array([100., 100., 120.], dtype='float32'),
                     NN=np.array([140., 140., 140.], dtype='float32'))
        targets = make_factor_targets(raw, local, fakes, 4.)
        self.assertEqual(set(targets), {'BASE', 'WEIGHT', 'MEAN', 'GAN_BOTH',
                                        'DONOR_BOTH', 'NN_BOTH'})
        base = np.where(raw > 75., 2., 1.).astype('float32')
        np.testing.assert_array_equal(targets['BASE']['weights'], base)
        np.testing.assert_array_equal(targets['BASE']['target'], raw / 4.)
        np.testing.assert_array_equal(targets['WEIGHT']['target'], raw / 4.)
        np.testing.assert_array_equal(targets['MEAN']['weights'], base)
        np.testing.assert_array_equal(targets['MEAN']['target'], targets['GAN_BOTH']['target'])
        for key, kind in [('GAN_BOTH', 'GAN'), ('DONOR_BOTH', 'DONOR'), ('NN_BOTH', 'NN')]:
            ref_weights, ref_mean = collapse(raw, fakes[kind], local, 4.)
            np.testing.assert_array_equal(targets[key]['weights'], ref_weights)
            np.testing.assert_array_equal(targets[key]['target'], ref_mean)
            np.testing.assert_array_equal(targets[key]['weights'], targets['WEIGHT']['weights'])
        self.assertFalse(np.array_equal(targets['GAN_BOTH']['target'], targets['NN_BOTH']['target']))

    def test_decoder_preserves_lag_channel_order_and_zeroed_inputs(self):
        active = np.array(list(range(12)) + [38, 42, 44, 48] + list(range(62, 74)))
        np.testing.assert_array_equal(np.asarray(ACTIVE), active)
        packed = np.zeros((3, 200), dtype='float32')
        packed[:, :196] = np.arange(3 * 196).reshape(3, 196)
        # The four trailing metadata columns must not leak into history channels.
        packed[:, 196:] = np.array([.125, -.25, 17., 3.], dtype='float32')
        decoded = decode_inputs(torch.from_numpy(packed))
        self.assertEqual(tuple(decoded.shape), (3, 7, 74))
        self.assertEqual(decoded.dtype, torch.float32)
        np.testing.assert_array_equal(decoded.numpy(), decode_tree(packed))
        for lag in range(7):
            np.testing.assert_array_equal(decoded.numpy()[:, lag, active],
                                           packed[:, lag * 28:(lag + 1) * 28])
        self.assertEqual(int(torch.count_nonzero(decoded[:, :, 12:38])), 0)
        self.assertEqual(int(torch.count_nonzero(decoded[:, :, 50:62])), 0)
        self.assertEqual(int(torch.count_nonzero(decoded[:, :, [39, 40, 41, 43, 45, 46, 47, 49]])), 0)


if __name__ == '__main__':
    unittest.main()
