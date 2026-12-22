"""CPU checks for original-label W2 loss and immutable hourly MSE controls."""
import copy
import hashlib
import json
from pathlib import Path
import time
import unittest

import numpy as np
import torch

import hourly_process as mse

# Capture both identity and contents before importing the new control module.
_OLD_NAMES = ["OUTPUT", "METHODS", "SPLITS", "PAIRS"]
_OLD_IDENTITIES = {name: getattr(mse, name) for name in _OLD_NAMES}
_OLD_CONTENTS = copy.deepcopy(_OLD_IDENTITIES)

import hourly_weighted_control as w2
from national_evening_train import initial_hash

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/hourly_weighted_v1/semantic_tests.json"


class HourlyWeightedTests(unittest.TestCase):
    def test_original_75_boundary_and_numpy_torch_agree(self):
        next_value = np.nextafter(np.float32(75), np.float32(np.inf))
        raw = np.array([0., 74.99, 75., next_value, 1000.], dtype="float32")
        raw_before = raw.copy()
        expected = np.array([1., 1., 1., 2., 2.], dtype="float32")
        numpy_weight = w2.raw_weights(raw)
        self.assertIsInstance(numpy_weight, np.ndarray)
        self.assertEqual(numpy_weight.dtype, np.float32)
        np.testing.assert_array_equal(numpy_weight, expected)
        np.testing.assert_array_equal(raw, raw_before)
        # Preserve the original raw values while verifying the output dtype.
        torch_raw = torch.tensor(raw, dtype=torch.float64)
        torch_before = torch_raw.clone()
        torch_weight = w2.raw_weights(torch_raw)
        self.assertEqual(torch_weight.dtype, torch.float32)
        torch.testing.assert_close(torch_weight, torch.from_numpy(expected), rtol=0, atol=0)
        torch.testing.assert_close(torch_raw, torch_before, rtol=0, atol=0)
        raw64 = np.array([75., np.nextafter(75., np.inf)], dtype="float64")
        np.testing.assert_array_equal(w2.raw_weights(raw64), np.array([1., 2.], dtype="float32"))
        torch.testing.assert_close(w2.raw_weights(torch.from_numpy(raw64)), torch.tensor([1., 2.]),
                                   rtol=0, atol=0)

    def test_normalized_target_is_not_the_raw_threshold_input(self):
        raw = torch.tensor([74., 75., 76., 1000.], dtype=torch.float32)
        scale = 100.
        normalized_target = raw / scale
        expected = torch.tensor([1., 1., 2., 2.])
        torch.testing.assert_close(w2.raw_weights(raw), expected, rtol=0, atol=0)
        torch.testing.assert_close(w2.raw_weights(normalized_target), torch.ones(4), rtol=0, atol=0)
        self.assertFalse(torch.equal(w2.raw_weights(raw), w2.raw_weights(normalized_target)))

    def test_batch_weight_sum_and_unclamped_analytic_gradient(self):
        prediction = torch.tensor([-.2, .1, 2.], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([.1, .3, 1.5], dtype=torch.float64)
        weights = torch.tensor([1., 2., 2.], dtype=torch.float32)
        weights_before = weights.clone(); target_before = target.clone()
        loss = w2.weighted_loss(prediction, target, weights)
        self.assertEqual(loss.ndim, 0)
        # Weighted SSE=.09+.08+.50=.67; batch weight sum=5.
        torch.testing.assert_close(loss, torch.tensor(.134, dtype=torch.float64), rtol=1e-12, atol=1e-14)
        loss.backward()
        torch.testing.assert_close(prediction.grad,
                                   torch.tensor([-.12, -.16, .4], dtype=torch.float64),
                                   rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(weights, weights_before, rtol=0, atol=0)
        torch.testing.assert_close(target, target_before, rtol=0, atol=0)

    def test_ones_match_mse_value_and_gradient(self):
        prediction = torch.tensor([-1., .5, 4., 2.], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([2., 1., 0., -1.], dtype=torch.float64)
        weighted = w2.weighted_loss(prediction, target, torch.ones(4))
        plain = torch.nn.functional.mse_loss(prediction, target)
        torch.testing.assert_close(weighted, plain, rtol=0, atol=0)
        weighted_gradient = torch.autograd.grad(weighted, prediction)[0]
        plain_gradient = torch.autograd.grad(plain, prediction)[0]
        torch.testing.assert_close(weighted_gradient, plain_gradient, rtol=0, atol=0)

    def test_common_weight_scale_and_joint_permutation_do_not_change_loss(self):
        prediction = torch.tensor([-.4, .2, 1.1, 2.], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([.5, -.1, .7, 1.], dtype=torch.float64)
        weights = torch.tensor([1., 2., 1., 2.])
        original = w2.weighted_loss(prediction, target, weights)
        rescaled = w2.weighted_loss(prediction, target, weights * 7)
        order = torch.tensor([2, 0, 3, 1])
        permuted = w2.weighted_loss(prediction[order], target[order], weights[order])
        torch.testing.assert_close(original, rescaled, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(original, permuted, rtol=1e-12, atol=1e-14)
        first_gradient = torch.autograd.grad(original, prediction)[0]
        rescaled_gradient = torch.autograd.grad(rescaled, prediction)[0]
        permuted_gradient = torch.autograd.grad(permuted, prediction)[0]
        torch.testing.assert_close(first_gradient, rescaled_gradient, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(first_gradient, permuted_gradient, rtol=1e-12, atol=1e-14)

    def test_suffix_maps_inputs_and_old_namespace_stays_unchanged(self):
        self.assertEqual(w2.METHODS, ["PAD_W2", "ORDERLESS_W2", "ORDERED_W2"])
        self.assertEqual(w2.OUTPUT, ROOT / "results/hourly_weighted_v1")
        self.assertNotEqual(w2.OUTPUT, mse.OUTPUT)
        for name in _OLD_NAMES:
            self.assertIs(getattr(mse, name), _OLD_IDENTITIES[name])
            self.assertEqual(getattr(mse, name), _OLD_CONTENTS[name])
        self.assertTrue(issubclass(w2.WeightedStudy, mse.HourStudy))
        self.assertIsNot(w2.WeightedStudy.fit, mse.HourStudy.fit)
        self.assertIsNot(w2.WeightedStudy.save_predictions, mse.HourStudy.save_predictions)
        self.assertIsNot(w2.WeightedStudy.inputs, mse.HourStudy.inputs)
        # Construct only a synthetic controller: no constructor or data file is used.
        study = object.__new__(w2.WeightedStudy)
        study.positions = {"train": torch.tensor([0])}
        study.days = torch.tensor([10]); study.stations = torch.tensor([0])
        study.residual = torch.arange(20 * 24, dtype=torch.float32).reshape(20, 1, 24)
        study.valid = torch.ones_like(study.residual, dtype=torch.uint8)
        study.packed = {"train": torch.zeros(1, 200)}
        residual, valid = mse.gather_hourly(study.residual, study.valid, study.days, study.stations)
        for method in w2.METHODS:
            mode = w2.base_mode(method)
            self.assertEqual(mode, method.removesuffix("_W2"))
            packed, hours = study.inputs(torch.tensor([0]), "train", method)
            torch.testing.assert_close(packed, study.packed["train"], rtol=0, atol=0)
            torch.testing.assert_close(hours, mse.transform_hours(residual, valid, mode), rtol=0, atol=0)

    def test_same_model_parameters_and_initialization_as_mse_for_all_seeds(self):
        self.assertIs(w2.make_model, mse.make_model)
        for seed in [42, 123, 2026]:
            torch.manual_seed(seed)
            old = mse.make_model(stations=2030)
            torch.manual_seed(seed)
            new = w2.make_model(stations=2030)
            self.assertEqual(sum(p.numel() for p in old.parameters()), 44473)
            self.assertEqual(sum(p.numel() for p in new.parameters()), 44473)
            self.assertEqual(initial_hash(old), initial_hash(new))
            self.assertEqual(list(old.state_dict()), list(new.state_dict()))
            for name, value in old.state_dict().items():
                torch.testing.assert_close(value, new.state_dict()[name], rtol=0, atol=0)


def main():
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HourlyWeightedTests)
    names = [test.id().split(".")[-1] for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sources = ["src/test_hourly_weighted_control.py", "src/hourly_weighted_control.py",
               "src/hourly_process.py", "src/national_matched_train.py",
               "src/national_train.py", "src/national_evening_train.py"]
    record = dict(status="passed" if result.wasSuccessful() else "failed",
                  timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), tests_run=result.testsRun,
                  tests=names, failures=len(result.failures), errors=len(result.errors),
                  CPU_only=True, synthetic_fixtures_only=True, no_raw_concentration_read=True,
                  no_2025_access=True,
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in sources})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2), encoding="utf8")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
