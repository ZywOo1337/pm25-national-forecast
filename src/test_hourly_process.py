"""Small CPU semantic checks for the fixed past-hour information comparison."""
import hashlib
import json
from pathlib import Path
import time
import unittest

import numpy as np
import pandas as pd
import torch

from hourly_process_features import extract_hours, build_residuals, fit_moments, used_history
from hourly_process import transform_hours, make_model, gather_hourly, decode_daily
from label_attribution import decode_inputs
from national_evening_features import extract_frame


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/hourly_process_v1/semantic_tests.json"


class HourlyProcessTests(unittest.TestCase):
    def test_extract_keeps_source_clock_and_existing_quality_rules(self):
        stations = ["1001A", "1002A", "1003A"]
        date = pd.Timestamp("2020-01-01")
        expected = np.arange(72, dtype="float32").reshape(24, 3)
        rows = [dict(date=20200101, hour=h, type="PM2.5",
                     **dict(zip(stations, expected[h]))) for h in range(24)]
        # Exactly 20 clean hours remain for station 2; station 3 falls below 20.
        for h, value in enumerate([-1, np.inf, "bad", np.nan]):
            rows[h]["1002A"] = value
            expected[h, 1] = np.nan
        for h in range(5):
            rows[h]["1003A"] = np.nan
            expected[h, 2] = np.nan
        rows.append(dict(rows[10]))  # identical duplicates do not add an hour
        negative_duplicate = dict(rows[5]); negative_duplicate["1001A"] = -1.
        rows.append(negative_duplicate)  # cleaned negative does not conflict with the valid duplicate
        conflict = dict(rows[11]); conflict["1001A"] = 999.
        rows.append(conflict); expected[11, 0] = np.nan
        rows += [dict(date=d, hour=h, type=k, **dict.fromkeys(stations, 99999.))
                 for d, h, k in [(20200102, 0, "PM2.5"),
                                  (20200101, 24, "PM2.5"),
                                  (20200101, .5, "PM2.5"),
                                  (20200101, 0, "PM2.5_24h"),
                                  (20200101, 0, "PM10")]]
        frame = pd.DataFrame(rows)
        values, daily, counts, qc = extract_hours(frame, stations, date)
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(counts, [23, 20, 19])
        self.assertTrue(np.isnan(daily[2]))
        self.assertEqual(qc["duplicate_hour_conflicts"], 1)
        self.assertEqual(qc["invalid_pm25_keys"], 3)
        # Independently call the older extractor's canonical daily reduction.
        _, reference_daily, reference_counts, reference_qc = extract_frame(frame, stations, date)
        np.testing.assert_array_equal(daily, reference_daily)
        np.testing.assert_array_equal(counts, reference_counts)
        self.assertEqual(qc, reference_qc)

    def test_residuals_use_historical_canonical_mean_and_preserve_missing(self):
        values = np.column_stack([np.arange(24), np.arange(24) * 2.]).astype("float32")
        values[:4, 1] = np.nan
        daily = np.nanmean(values.astype("float64"), axis=0).astype("float32")
        residual, valid = build_residuals(values, daily)
        self.assertEqual(residual.shape, (2, 24))
        self.assertEqual(residual.dtype, np.float32)
        self.assertEqual(valid.dtype, np.uint8)
        np.testing.assert_array_equal(valid, np.isfinite(values).T.astype("uint8"))
        expected = np.where(np.isfinite(values), values - daily[None], 0).T
        np.testing.assert_array_equal(residual, expected)
        np.testing.assert_allclose(residual.sum(axis=1, dtype="float64"), 0, atol=1e-6)
        self.assertEqual(int(valid[1].sum()), 20)
        unknown_center = daily.copy(); unknown_center[1] = np.nan
        without_center, without_valid = build_residuals(values, unknown_center)
        self.assertTrue((without_center[1] == 0).all())
        self.assertTrue((without_valid[1] == 0).all())

    def test_training_history_is_unique_and_excludes_validation(self):
        cohort = pd.DataFrame(dict(target_date_index=[8, 8, 9, 10],
                                   station_index=[0, 0, 0, 1],
                                   split=["train", "train", "train", "validation"]))
        used = used_history(cohort, (12, 2), split="train")
        expected = np.zeros((12, 2), dtype=bool); expected[1:9, 0] = True
        np.testing.assert_array_equal(used, expected)
        self.assertEqual(int(used.sum()), 8)
        np.testing.assert_array_equal(used_history(cohort.iloc[:3], (12, 2)), expected)
        for field, illegal in [("target_date_index", 6), ("target_date_index", 12),
                               ("station_index", 2)]:
            bad = cohort.iloc[:1].copy(); bad.loc[bad.index[0], field] = illegal
            with self.assertRaises(AssertionError):
                used_history(bad, (12, 2))

    def test_global_moments_only_use_valid_hours_of_unique_train_days(self):
        residual = np.zeros((12, 2, 24), dtype="float32")
        residual[:, :, :] = np.arange(24, dtype="float32") - 11.5
        valid = np.ones_like(residual, dtype="uint8")
        valid[3, 0, :4] = 0
        residual[3, 0, :4] = 0
        residual[:, 1] = 1000000  # never a training-history station
        residual[9:, 0] = -1000000  # never a training-history day
        used = np.zeros((12, 2), dtype=bool); used[1:9, 0] = True
        actual = fit_moments(residual, valid, used)
        selected = residual[(used[:, :, None] & valid.astype(bool))].astype("float64")
        self.assertEqual(actual["unique_training_station_days"], 8)
        self.assertEqual(actual["valid_hour_count"], len(selected))
        self.assertAlmostEqual(float(actual["mean"]), float(selected.mean()), places=6)
        self.assertAlmostEqual(float(actual["std"]), float(selected.std(ddof=0)), places=6)

    def test_transform_keeps_mask_valid_zeros_and_distribution(self):
        residual = torch.arange(168, dtype=torch.float32).reshape(1, 7, 24) - 80
        valid = torch.ones_like(residual, dtype=torch.uint8)
        valid[:, 0] = 0
        valid[:, 1, [1, 5, 10, 17]] = 0  # exactly 20 valid hours
        residual[:, 0] = 0
        residual[:, 1, [1, 5, 10, 17]] = 0
        residual[:, 2, 3] = 0  # a real valid zero, distinct from padding
        residual[:, 3] = torch.arange(23, -1, -1, dtype=torch.float32)
        original = residual.clone()
        outputs = {m: transform_hours(residual, valid, m)
                   for m in ["PAD", "ORDERLESS", "ORDERED"]}
        for output in outputs.values():
            self.assertEqual(tuple(output.shape), (1, 7, 48))
            torch.testing.assert_close(output[..., 24:], valid.float(), rtol=0, atol=0)
            self.assertTrue(bool(torch.isfinite(output).all()))
            self.assertTrue(bool((output[..., :24][~valid.bool()] == 0).all()))
        self.assertTrue(bool((outputs["PAD"][..., :24] == 0).all()))
        torch.testing.assert_close(outputs["ORDERED"][..., :24], original, rtol=0, atol=0)
        for day in range(7):
            mask = valid[0, day].bool()
            expected = torch.sort(original[0, day, mask]).values
            torch.testing.assert_close(outputs["ORDERLESS"][0, day, :24][mask], expected,
                                       rtol=0, atol=0)
        self.assertEqual(outputs["ORDERED"][0, 2, 24 + 3].item(), 1)
        torch.testing.assert_close(residual, original, rtol=0, atol=0)

    def test_global_affine_normalization_commutes_with_valid_sort(self):
        residual = torch.arange(168, dtype=torch.float32).reshape(1, 7, 24).flip(-1) - 100
        valid = torch.ones_like(residual, dtype=torch.uint8)
        valid[:, 2, [0, 2, 7, 23]] = 0
        residual = residual * valid
        mu, sigma = 3.125, 7.5
        normalized = torch.where(valid.bool(), (residual - mu) / sigma, 0.)
        before = transform_hours(normalized, valid, "ORDERLESS")[..., :24]
        sorted_raw = transform_hours(residual, valid, "ORDERLESS")[..., :24]
        after = torch.where(valid.bool(), (sorted_raw - mu) / sigma, 0.)
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_gather_is_exact_past_seven_days_and_future_invariant(self):
        hours = torch.arange(20 * 2 * 24, dtype=torch.float32).reshape(20, 2, 24)
        valid = torch.ones_like(hours, dtype=torch.uint8)
        days = torch.tensor([10, 15]); station = torch.tensor([0, 1])
        residual, mask = gather_hourly(hours, valid, days, station)
        expected = torch.stack([hours[3:10, 0], hours[8:15, 1]])
        torch.testing.assert_close(residual, expected, rtol=0, atol=0)
        torch.testing.assert_close(mask, torch.ones_like(expected, dtype=torch.uint8), rtol=0, atol=0)
        before = gather_hourly(hours, valid, days[:1], station[:1])
        altered = hours.clone(); altered[10:] = -99999
        changed_mask = valid.clone(); changed_mask[10:] = 0
        after = gather_hourly(altered, changed_mask, days[:1], station[:1])
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_shared_model_capacity_initialization_and_old_input_integrity(self):
        states = []
        for method in ["PAD", "ORDERLESS", "ORDERED"]:
            torch.manual_seed(2026)
            model = make_model(stations=2030)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 44473)
            self.assertEqual(model.hour_encoder[0].in_features, 48)
            self.assertEqual(model.hour_encoder[0].out_features, 16)
            self.assertEqual(model.hour_encoder[2].in_features, 16)
            self.assertEqual(model.hour_encoder[2].out_features, 8)
            self.assertIsInstance(model.hour_encoder[1], torch.nn.ReLU)
            self.assertIsInstance(model.hour_encoder[3], torch.nn.ReLU)
            self.assertEqual(model.forecast.lstm.input_size, 92)
            self.assertEqual(model.forecast.lstm.hidden_size, 48)
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        for state in states[1:]:
            self.assertEqual(list(state), list(states[0]))
            for name in state:
                torch.testing.assert_close(state[name], states[0][name], rtol=0, atol=0)
        model.eval()
        packed = torch.arange(400, dtype=torch.float32).reshape(2, 200) / 100
        packed[:, 199] = torch.tensor([0, 1])
        daily = decode_daily(packed); old = decode_inputs(packed)
        torch.testing.assert_close(daily, old, rtol=0, atol=0)
        hours = torch.zeros(2, 7, 48); hours[..., 24:] = 1
        captured = []
        hook = model.forecast.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        with torch.inference_mode():
            output = model(daily, hours, packed[:, 199].long(), packed[:, 196:198], packed[:, 198])
        hook.remove()
        self.assertEqual(tuple(output.shape), (2,))
        self.assertEqual(tuple(captured[0].shape), (2, 7, 82))
        torch.testing.assert_close(captured[0][..., :74], old, rtol=0, atol=0)
        torch.testing.assert_close(daily, old, rtol=0, atol=0)
        self.assertTrue(bool(torch.isfinite(output).all()))


def main():
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HourlyProcessTests)
    names = [test.id().split(".")[-1] for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sources = ["src/test_hourly_process.py", "src/hourly_process_features.py", "src/hourly_process.py",
               "src/label_attribution.py", "src/national_evening_features.py",
               "src/national_matched_train.py", "src/national_train.py", "src/national_preprocess.py"]
    record = dict(status="passed" if result.wasSuccessful() else "failed",
                  timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), tests_run=result.testsRun,
                  tests=names, failures=len(result.failures), errors=len(result.errors),
                  CPU_only=True, synthetic_fixtures_only=True, no_national_concentration_read=True,
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in sources})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(record, indent=2), encoding="utf8")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
