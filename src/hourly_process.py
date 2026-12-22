"""Matched residual-distribution and clock-order interventions; real targets only."""
import argparse
import ctypes
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT, SEEDS, fingerprint, write_json, stamp
from national_train import score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from report_national_comparison import ensemble
from night_alarm_calibration import calibration_cut

OUTPUT = ROOT / "results/hourly_process_v1"
FEATURES = ROOT / "data/hourly_process_v1"
CACHE = ROOT / "results/strong_baseline_v1/cache"
COHORT = ROOT / "data/precursor_information_v1/cohort.parquet"
REFERENCE = ROOT / "results/precursor_information_v1"
METHODS = ["PAD", "ORDERLESS", "ORDERED"]
SPLITS = ["train", "validation", "development_test", "development_2024"]
PAIRS = [("ORDERLESS", "PAD"), ("ORDERED", "PAD"), ("ORDERED", "ORDERLESS"), ("PAD", "LSTM_OLD")]
ACTIVE = list(range(12)) + [38, 42, 44, 48] + list(range(62, 74))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def log(message):
    line = stamp() + " " + message
    print(line, flush=True)
    with (OUTPUT / "progress.log").open("a", encoding="utf8") as handle:
        handle.write(line + "\n")


def decode_daily(packed):
    daily = torch.zeros(len(packed), 7, 74, dtype=packed.dtype, device=packed.device)
    daily[:, :, ACTIVE] = packed[:, :196].reshape(-1, 7, 28)
    return daily


def gather_hourly(residual, valid, days, stations):
    assert residual.shape == valid.shape and residual.ndim == 3 and residual.shape[2] == 24
    assert days.shape == stations.shape and days.ndim == 1
    assert bool(((days >= 7) & (days < residual.shape[0]) &
                 (stations >= 0) & (stations < residual.shape[1])).all())
    history = days[:, None] + torch.arange(-7, 0, device=days.device)[None]
    return residual[history, stations[:, None]], valid[history, stations[:, None]]


def transform_hours(residual, valid, method):
    assert residual.shape == valid.shape and residual.shape[-1] == 24 and method in METHODS
    known = valid.bool()
    if method == "PAD":
        values = torch.zeros_like(residual)
    elif method == "ORDERED":
        values = torch.where(known, residual, torch.zeros_like(residual))
    else:
        ordered = torch.sort(residual.masked_fill(~known, float("inf")), dim=-1).values
        positions = (known.long().cumsum(-1) - 1).clamp_min(0)
        values = torch.where(known, ordered.gather(-1, positions), torch.zeros_like(residual))
    return torch.cat([values, valid.to(dtype=residual.dtype)], dim=-1)


class HourForecast(nn.Module):
    def __init__(self, stations=2030):
        super().__init__()
        self.hour_encoder = nn.Sequential(nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        self.forecast = MatchedForecast(stations, 82)

    def forward(self, daily, hours, station, season, base):
        return self.forecast(torch.cat([daily, self.hour_encoder(hours)], dim=-1), station, season, base)


def make_model(stations=2030):
    return HourForecast(stations)


def check_lock():
    lock = read(OUTPUT / "protocol_lock.json")
    for name, expected in {**lock["sources"], **lock["inputs"]}.items():
        assert fingerprint(ROOT / name) == expected, "Changed source/input: " + name
    return lock


def prepare():
    OUTPUT.mkdir(exist_ok=True)
    assert read(FEATURES / "completion.json")["status"] == "complete"
    assert read(FEATURES / "verification.json")["status"] == "passed"
    feature = read(FEATURES / "completion.json")
    for name, expected in feature["sha256"].items():
        assert fingerprint(FEATURES / name) == expected, name
    cache = read(CACHE / "completion.json")
    for name, expected in cache["sha256"].items():
        assert fingerprint(CACHE / name) == expected, name
    sources = ["HOURLY_PROCESS_PROTOCOL.md", "src/hourly_process.py", "src/test_hourly_process.py",
               "src/hourly_process_features.py", "src/verify_hourly_process_data.py",
               "src/verify_report_hourly_process.py", "src/run_hourly_process_pipeline.py", "run_hourly_process.ps1",
               "src/benchmark_hourly_process.py",
               "src/national_gan.py", "src/national_train.py", "src/national_matched_train.py",
               "src/national_evening_train.py", "src/report_national_comparison.py", "src/night_alarm_calibration.py"]
    inputs = [COHORT, CACHE / "completion.json", CACHE.parent / "cache_verification.json",
              FEATURES / "completion.json", FEATURES / "verification.json", FEATURES / "protocol_lock.json"]
    inputs += [FEATURES / n for n in ["normalized.npy", "residuals.npy", "valid.npy", "observed_hours.npy",
                                      "processed_days.npy", "normalizer.json", "used_train.npy", "used_history.npy",
                                      "source_records.csv"]]
    inputs += [CACHE / name for name in cache["sha256"]]
    for seed in SEEDS:
        inputs += [REFERENCE / f"REGION_{seed}{suffix}" for suffix in
                   [".json", ".pt", "_history.csv"] + [f"_{s}.parquet" for s in SPLITS[1:]]]
    lock = dict(methods=METHODS, seeds=SEEDS, pairs=PAIRS, no_2025_access=True, no_augmentation=True,
                hour_encoder=[48, 16, 8], input_features=82, information="REGION_PLUS_PAST_PM25_HOURLY",
                parameter_count=44473, train_rows=1992472, batch_size=2048, updates_per_epoch=973,
                maximum_epochs=30, minimum_epochs=10, patience=8, minimum_improvement=.001,
                loss="MSE", optimizer=dict(name="AdamW", lr=.001, weight_decay=.0001, clip=1.),
                sources={name: fingerprint(ROOT / name) for name in sources},
                inputs={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in inputs})
    lock = json.loads(json.dumps(lock))
    path = OUTPUT / "protocol_lock.json"
    if path.exists():
        assert read(path) == lock, "Changed protocol/source/input; new output required"
    else:
        write_json(path, lock)
        for name in sources:
            shutil.copy2(ROOT / name, OUTPUT / name.replace("/", "_"))
    return lock


class HourStudy:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        self.index = pd.read_parquet(COHORT, columns=["split", "station", "target_date",
                                    "label_pm25", "target_date_index", "station_index"])
        self.index["station"] = self.index.station.astype("category")
        self.index["split"] = self.index.split.astype("category")
        self.meta = read(CACHE / "completion.json")
        self.scale = self.meta["scale"]
        self.stations_count = self.meta["stations"]
        self.days = torch.tensor(self.index.target_date_index.to_numpy(), device="cuda")
        self.stations = torch.tensor(self.index.station_index.to_numpy(), device="cuda")
        processed = np.load(FEATURES / "processed_days.npy", mmap_mode="r")
        for lag in range(1, 8):
            assert processed[self.index.target_date_index.to_numpy() - lag].all()
        # Data copied to CUDA; the CPU read-only aliases are never written.
        self.residual = torch.from_numpy(np.load(FEATURES / "normalized.npy", mmap_mode="r")).cuda()
        self.valid = torch.from_numpy(np.load(FEATURES / "valid.npy", mmap_mode="r")).cuda()
        self.positions = {s: torch.tensor(np.flatnonzero(self.index.split.eq(s)), device="cuda") for s in SPLITS}
        self.packed = {}
        self.load_split("train")
        self.load_split("validation")
        self.target = torch.tensor(np.load(CACHE / "train_y.npy") / self.scale, device="cuda")
        assert len(self.target) == 1992472

    def load_split(self, split):
        if split not in self.packed:
            self.packed[split] = torch.from_numpy(np.load(CACHE / f"{split}_x.npy", mmap_mode="r")).cuda()

    def inputs(self, local_positions, split, method):
        global_rows = self.positions[split][local_positions]
        residual, mask = gather_hourly(self.residual, self.valid, self.days[global_rows], self.stations[global_rows])
        return self.packed[split][local_positions], transform_hours(residual, mask, method)

    def predict(self, model, split, method):
        self.load_split(split)
        model.eval()
        parts = []
        with torch.inference_mode():
            for start in range(0, len(self.packed[split]), 2048):
                positions = torch.arange(start, min(start + 2048, len(self.packed[split])), device="cuda")
                v, hours = self.inputs(positions, split, method)
                p = model(decode_daily(v), hours, v[:, 199].long(), v[:, 196:198], v[:, 198])
                parts.append((p * self.scale).clamp_min(0).cpu().numpy())
        return np.concatenate(parts)

    def save_predictions(self, method, seed, split, prediction):
        path = OUTPUT / f"{method}_{seed}_{split}.parquet"
        frame = self.index.loc[self.index.split.eq(split), ["station", "target_date", "label_pm25"]].copy()
        frame = frame.rename(columns={"label_pm25": "y"})
        frame["prediction"] = prediction
        temp = path.with_suffix(".tmp.parquet")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
        return score(frame.y, prediction)

    def fit(self, method, seed, restart_incomplete=False):
        marker = OUTPUT / f"{method}_{seed}.json"
        if marker.exists():
            validate_fit(method, seed)
            log(f"READ-ONLY completed fit verified {method} seed={seed}")
            return
        cp = OUTPUT / f"{method}_{seed}.pt"
        history_path = OUTPUT / f"{method}_{seed}_history.csv"
        val_path = OUTPUT / f"{method}_{seed}_validation.parquet"
        prior = [p for p in [cp, history_path, val_path, cp.with_suffix(".tmp.pt"), val_path.with_suffix(".tmp.parquet")] if p.exists()]
        if prior:
            assert restart_incomplete, "Incomplete fit: explicit restart with preserved snapshots required"
            backup = OUTPUT / "interruptions" / (f"{method}_{seed}_" + str(time.time_ns()))
            backup.mkdir(parents=True, exist_ok=False)
            for p in prior:
                shutil.copy2(p, backup / p.name)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = make_model(self.stations_count).cuda()
        init = initial_hash(model)
        assert sum(p.numel() for p in model.parameters()) == 44473
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        history, best, best_epoch = [], float("inf"), 0
        torch.cuda.reset_peak_memory_stats()
        fit_tick = time.perf_counter()
        for epoch in range(1, 31):
            tick = time.perf_counter()
            model.train()
            rng = torch.Generator(device="cuda").manual_seed(seed * 100000 + epoch)
            order = torch.randperm(len(self.target), device="cuda", generator=rng)
            total = torch.zeros((), device="cuda")
            for positions in order.split(2048):
                v, hours = self.inputs(positions, "train", method)
                optimizer.zero_grad(set_to_none=True)
                p = model(decode_daily(v), hours, v[:, 199].long(), v[:, 196:198], v[:, 198])
                numerator = (p - self.target[positions]).square().sum()
                loss = numerator / len(positions)
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                total += numerator.detach()
            m = score(self.index.loc[self.index.split.eq("validation"), "label_pm25"], self.predict(model, "validation", method))
            if m["selection_score"] < best - .001:
                best, best_epoch = m["selection_score"], epoch
                temp = cp.with_suffix(".tmp.pt")
                torch.save(dict(state_dict=model.state_dict(), stations=self.stations_count, input_features=82,
                           method=method, seed=seed, epoch=epoch, initial_sha256=init,
                           no_meteorology=True, no_augmentation=True,
                           information="REGION_PLUS_PAST_PM25_HOURLY", parameter_count=44473), temp)
                temp.replace(cp)
            history.append(dict(epoch=epoch, train_normalized_loss=float(total / len(self.target)),
                           seconds=time.perf_counter()-tick, **m))
            pd.DataFrame(history).to_csv(history_path, index=False)
            log(f"{method} seed={seed} epoch={epoch} val={m['RMSE']:.3f}/{m['RMSE_high']:.3f} best={best_epoch} sec={history[-1]['seconds']:.1f}")
            if epoch >= 10 and epoch - best_epoch >= 8:
                break
        state = torch.load(cp, map_location="cuda", weights_only=True)
        model.load_state_dict(state["state_dict"])
        validation = self.save_predictions(method, seed, "validation", self.predict(model, "validation", method))
        np.testing.assert_allclose(validation["selection_score"], best, rtol=1e-6)
        write_json(marker, dict(status="complete", method=method, seed=seed, best_epoch=best_epoch,
                   epochs_run=len(history), all_real_rows=1992472, n_extra=0,
                   initial_sha256=init, checkpoint_sha256=fingerprint(cp), validation=validation,
                   parameter_count=44473, history_sha256=fingerprint(history_path),
                   validation_prediction_sha256=fingerprint(val_path),
                   feature_completion_sha256=fingerprint(FEATURES / "completion.json"),
                   feature_verification_sha256=fingerprint(FEATURES / "verification.json"),
                   protocol_sha256=fingerprint(OUTPUT / "protocol_lock.json"),
                   training_seconds=time.perf_counter()-fit_tick, optimizer_steps=973*len(history),
                   peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model, optimizer
        torch.cuda.empty_cache()


def validate_fit(method, seed):
    value = read(OUTPUT / f"{method}_{seed}.json")
    assert value["status"] == "complete" and value["method"] == method and value["seed"] == seed
    assert value["protocol_sha256"] == fingerprint(OUTPUT / "protocol_lock.json")
    for path, field in [(OUTPUT / f"{method}_{seed}.pt", "checkpoint_sha256"),
                        (OUTPUT / f"{method}_{seed}_history.csv", "history_sha256"),
                        (OUTPUT / f"{method}_{seed}_validation.parquet", "validation_prediction_sha256"),
                        (FEATURES / "completion.json", "feature_completion_sha256"),
                        (FEATURES / "verification.json", "feature_verification_sha256")]:
        assert fingerprint(path) == value[field], str(path)
    assert value["all_real_rows"] == 1992472 and value["n_extra"] == 0
    return value


def freeze():
    choices, frames = [], {m: [] for m in METHODS}
    for seed in SEEDS:
        infos = [validate_fit(m, seed) for m in METHODS]
        assert len({v["initial_sha256"] for v in infos}) == 1
        for value in infos:
            choices.append(dict(method=value["method"], seed=seed, best_epoch=value["best_epoch"],
                           checkpoint_sha256=value["checkpoint_sha256"], validation=value["validation"]))
            frames[value["method"]].append(pd.read_parquet(OUTPUT / f"{value['method']}_{seed}_validation.parquet"))
    cuts, rows = [], []
    for method in METHODS:
        combined = ensemble(frames[method])
        rows.append(dict(method=method, **score(combined.y, combined.prediction)))
        for seed, frame in zip([str(s) for s in SEEDS]+["ensemble"], frames[method]+[combined]):
            for q in [.01, .02, .05]:
                cuts.append(dict(method=method, seed=seed, nominal_validation_FPR=q,
                                 prediction_cut=calibration_cut(frame.y, frame.prediction, q)))
    value = dict(status="frozen_before_new_development_predictions", choices=choices, validation_ensemble=rows,
                 validation_alarm_cuts=cuts, validation_priority=min(rows, key=lambda v: v["selection_score"])["method"],
                 protocol_sha256=fingerprint(OUTPUT / "protocol_lock.json"), development_only=True)
    path = OUTPUT / "selection.json"
    if path.exists():
        assert read(path) == value, "Frozen model/threshold selection changed"
    else:
        write_json(path, value)
    return value


def predict_all(study, selection):
    marker = OUTPUT / "prediction_completion.json"
    if marker.exists():
        value = read(marker)
        assert value["selection_sha256"] == fingerprint(OUTPUT / "selection.json")
        for name, expected in value["sha256"].items():
            assert fingerprint(OUTPUT / name) == expected, name
        log("READ-ONLY completed development predictions verified")
        return
    files = []
    for choice in selection["choices"]:
        method, seed = choice["method"], choice["seed"]
        validate_fit(method, seed)
        model = make_model(study.stations_count).cuda()
        state = torch.load(OUTPUT / f"{method}_{seed}.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state["state_dict"])
        for split in SPLITS[2:]:
            path = OUTPUT / f"{method}_{seed}_{split}.parquet"
            prediction = study.predict(model, split, method)
            if path.exists():
                old = pd.read_parquet(path)
                expected = study.index.loc[study.index.split.eq(split)]
                np.testing.assert_array_equal(old.station.to_numpy(), expected.station.to_numpy())
                np.testing.assert_array_equal(pd.to_datetime(old.target_date).to_numpy(), pd.to_datetime(expected.target_date).to_numpy())
                np.testing.assert_array_equal(old.y.to_numpy(), expected.label_pm25.to_numpy())
                np.testing.assert_array_equal(old.prediction.to_numpy(), prediction)
            else:
                study.save_predictions(method, seed, split, prediction)
            files.append(path.name)
        del model
        torch.cuda.empty_cache()
    write_json(marker, dict(status="complete", new_development_prediction_files=18,
               selection_sha256=fingerprint(OUTPUT / "selection.json"),
               sha256={n: fingerprint(OUTPUT / n) for n in files}, finished_at=stamp()))
    write_json(OUTPUT / "completion.json", dict(status="ready_for_independent_verification",
               new_forecasters=9, new_generators=0, new_development_prediction_files=18,
               no_2025_access=True, finished_at=stamp(), validation_priority=selection["validation_priority"]))
    log("ALL NINE FITS AND NEW DEVELOPMENT PREDICTIONS COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "train", "predict", "all"], default="all")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    awake = ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001)
    try:
        prepare()
        if args.stage == "prepare":
            return
        study = HourStudy()
        if args.stage in ["train", "all"]:
            for seed in SEEDS:
                for method in METHODS:
                    study.fit(method, seed, args.restart_incomplete)
        selection = freeze()
        if args.stage in ["predict", "all"]:
            predict_all(study, selection)
    finally:
        awake(0x80000000)


if __name__ == "__main__":
    main()
