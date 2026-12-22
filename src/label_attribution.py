"""Fixed-label weighted-MSE factors; matched unique-history training schedules."""
import argparse
import ctypes
import gc
import json
import math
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

OUTPUT = ROOT / "results/label_attribution_v1"
FACTORS = OUTPUT / "factors"
CACHE = ROOT / "results/strong_baseline_v1/cache"
COHORT = ROOT / "data/precursor_information_v1/cohort.parquet"
CORE = ROOT / "results/regional_generation_v2"
SCENE = ROOT / "results/scene_dependence_v1"
METHODS = ["BASE", "WEIGHT", "MEAN", "GAN_BOTH", "DONOR_BOTH", "NN_BOTH"]
REFERENCES = {"BASE_OLD": (CORE, "REGION_W2"), "EP_OLD": (CORE, "EP_W2"),
              "GAN_OLD": (CORE, "GAN_W2"), "DONOR_OLD": (CORE, "DONOR_W2"),
              "NN_OLD": (SCENE, "NN_LABEL_W2")}
SPLITS = ["train", "validation", "development_test", "development_2024"]
ACTIVE = list(range(12)) + [38, 42, 44, 48] + list(range(62, 74))
PAIRS = [("WEIGHT", "BASE"), ("MEAN", "BASE"), ("GAN_BOTH", "WEIGHT"),
         ("GAN_BOTH", "MEAN"), ("GAN_BOTH", "BASE"),
         ("GAN_BOTH", "DONOR_BOTH"), ("GAN_BOTH", "NN_BOTH"),
         ("WEIGHT", "EP_OLD"), ("GAN_BOTH", "GAN_OLD"), ("BASE", "BASE_OLD")]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def log(message):
    line = stamp() + " " + message
    print(line, flush=True)
    with (OUTPUT / "progress.log").open("a", encoding="utf8") as stream:
        stream.write(line + "\n")


def collapse(raw_real, raw_fake, local, scale):
    raw_real = np.asarray(raw_real, dtype="float32")
    raw_fake = np.asarray(raw_fake, dtype="float32")
    local = np.asarray(local, dtype="int64")
    assert raw_real.ndim == raw_fake.ndim == local.ndim == 1
    assert len(raw_fake) == len(local) and np.isfinite(raw_real).all() and np.isfinite(raw_fake).all()
    assert len(local) and local.min() >= 0 and local.max() < len(raw_real) and scale > 0
    weight = np.where(raw_real > 75, 2., 1.).astype("float64")
    fake_weight = np.where(raw_fake > 75, 2., 1.).astype("float64")
    real = (raw_real / scale).astype("float32").astype("float64")
    fake = (raw_fake / scale).astype("float32").astype("float64")
    total = weight + np.bincount(local, weights=fake_weight, minlength=len(real))
    weighted = weight * real + np.bincount(local, weights=fake_weight * fake, minlength=len(real))
    return total.astype("float32"), (weighted / total).astype("float32")


def make_factor_targets(raw_real, local, fakes, scale):
    original = (np.asarray(raw_real, dtype="float32") / scale).astype("float32")
    base_weight = np.where(np.asarray(raw_real) > 75, 2., 1.).astype("float32")
    effective, mean = collapse(raw_real, fakes["GAN"], local, scale)
    results = {"BASE": dict(weights=base_weight, target=original),
               "WEIGHT": dict(weights=effective, target=original),
               "MEAN": dict(weights=base_weight, target=mean),
               "GAN_BOTH": dict(weights=effective, target=mean)}
    for name in ["DONOR", "NN"]:
        other_weight, other_mean = collapse(raw_real, fakes[name], local, scale)
        np.testing.assert_array_equal(other_weight, effective)
        results[name + "_BOTH"] = dict(weights=effective, target=other_mean)
    return results


def decode_inputs(packed):
    assert packed.ndim == 2 and packed.shape[1] == 200
    result = torch.zeros(len(packed), 7, 74, dtype=packed.dtype, device=packed.device)
    result[:, :, ACTIVE] = packed[:, :196].reshape(-1, 7, 28)
    return result


def check_lock():
    lock = read(OUTPUT / "protocol_lock.json")
    for name, expected in {**lock["sources"], **lock["inputs"]}.items():
        assert fingerprint(ROOT / name) == expected, "Changed source/input: " + name
    return lock


def prepare():
    OUTPUT.mkdir(exist_ok=True)
    FACTORS.mkdir(exist_ok=True)
    for directory in [CORE, SCENE]:
        assert read(directory / "verification.json")["status"] == "passed"
        old = read(directory / "protocol_lock.json")
        for name, expected in old["sources"].items():
            assert fingerprint(ROOT / name) == expected, name
    old = read(ROOT / "results/strong_baseline_v1/protocol_lock.json")
    for name, expected in {**old["sources"], **old["inputs"]}.items():
        assert fingerprint(ROOT / name) == expected, name
    cache_meta = read(CACHE / "completion.json")
    assert read(CACHE.parent / "cache_verification.json")["cache_completion_sha256"] == fingerprint(CACHE / "completion.json")
    sources = ["LABEL_ATTRIBUTION_PROTOCOL.md", "src/label_attribution.py", "src/test_label_attribution.py",
               "src/run_label_attribution_pipeline.py", "run_label_attribution.ps1",
               "src/national_gan.py", "src/national_train.py", "src/national_matched_train.py",
               "src/national_evening_train.py", "src/report_national_comparison.py"]
    inputs = [COHORT, CACHE / "completion.json", CACHE.parent / "cache_verification.json",
              CORE / "protocol_lock.json", CORE / "verification.json",
              SCENE / "protocol_lock.json", SCENE / "verification.json"]
    for name, expected in cache_meta["sha256"].items():
        path = CACHE / name
        assert fingerprint(path) == expected, name
        inputs.append(path)
    for seed in SEEDS:
        inputs += [CORE / f"anchors_{seed}.npy", CORE / f"GAN_synthetic_y_{seed}.npy",
                   CORE / f"DONOR_synthetic_y_{seed}.npy", SCENE / f"NN_LABEL_synthetic_y_{seed}.npy"]
        for directory, original in REFERENCES.values():
            inputs += [directory / f"{original}_{seed}{suffix}" for suffix in
                       [".json", ".pt", "_history.csv"] + [f"_{s}.parquet" for s in SPLITS[1:]]]
    lock = dict(methods=METHODS, seeds=SEEDS, pairs=PAIRS, information="REGION",
                input_features=74, real_train_rows=1992472, no_new_generators=True,
                unique_history_per_epoch=True, batch_size=2048, updates_per_epoch=973,
                maximum_epochs=30, minimum_epochs=10, patience=8, minimum_improvement=.001,
                optimizer=dict(name="AdamW", lr=.001, weight_decay=.0001, clip_norm=1.),
                sources={p: fingerprint(ROOT / p) for p in sources},
                inputs={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in inputs})
    lock = json.loads(json.dumps(lock))
    path = OUTPUT / "protocol_lock.json"
    if path.exists():
        assert read(path) == lock, "Changed study; new output directory required"
    else:
        write_json(path, lock)
        for name in sources:
            shutil.copy2(ROOT / name, OUTPUT / name.replace("/", "_"))
    if (FACTORS / "completion.json").exists():
        verify_factors()
        return
    index = pd.read_parquet(COHORT, columns=["split"])
    train_ids = np.flatnonzero(index.split.eq("train"))
    real = np.load(CACHE / "train_y.npy")
    assert len(real) == len(train_ids) == 1992472
    records, files = [], []
    for seed in SEEDS:
        anchor = np.load(CORE / f"anchors_{seed}.npy")
        local = np.searchsorted(train_ids, anchor)
        np.testing.assert_array_equal(train_ids[local], anchor)
        assert len(local) == 199248 and (real[local] > 75).all()
        fakes = {name: np.load(directory / f"{original}_synthetic_y_{seed}.npy")
                 for name, directory, original in [("GAN", CORE, "GAN"), ("DONOR", CORE, "DONOR"),
                                                   ("NN", SCENE, "NN_LABEL")]}
        for fake in fakes.values():
            assert fake.shape == local.shape and (fake > 75).all() and np.isfinite(fake).all()
        arms = make_factor_targets(real, local, fakes, cache_meta["scale"])
        count = np.bincount(local, minlength=len(real))
        arrays = dict(base_weight=arms["BASE"]["weights"], effective_weight=arms["WEIGHT"]["weights"],
                      target_real=arms["BASE"]["target"], mu_GAN=arms["MEAN"]["target"],
                      mu_DONOR=arms["DONOR_BOTH"]["target"], mu_NN=arms["NN_BOTH"]["target"], count=count)
        target_path = FACTORS / f"factor_{seed}.npz"
        np.savez(target_path, **arrays)
        local_path = FACTORS / f"local_anchors_{seed}.npy"
        np.save(local_path, local)
        files += [target_path.name, local_path.name]
        affected = count > 0
        for name in fakes:
            moved = (arrays["mu_" + name][affected].astype("float64") -
                     arrays["target_real"][affected].astype("float64")) * cache_meta["scale"]
            records.append(dict(seed=seed, source=name, anchor_entries=len(local),
                                distinct_anchors=int(affected.sum()), max_repeats=int(count.max()),
                                target_shift_mean=float(moved.mean()), target_shift_MAE=float(abs(moved).mean()),
                                target_shift_q95=float(np.quantile(abs(moved), .95)),
                                sum_base_weights=float(arrays["base_weight"].sum(dtype="float64")),
                                sum_effective_weights=float(arrays["effective_weight"].sum(dtype="float64"))))
    pd.DataFrame(records).to_csv(FACTORS / "factor_summary.csv", index=False)
    files.append("factor_summary.csv")
    write_json(FACTORS / "completion.json", dict(status="complete", train_rows=1992472,
               sha256={n: fingerprint(FACTORS / n) for n in files}, scale=cache_meta["scale"],
               targets="float32 scaled old labels, float64 cumulative aggregation, float32 mean",
               source_sha256=fingerprint(ROOT / "src/label_attribution.py")))
    log("FACTORS COMPLETE: three fixed pools, repeated anchors accumulated, no new input")


def verify_factors():
    info = read(FACTORS / "completion.json")
    assert info["status"] == "complete" and info["train_rows"] == 1992472
    for name, expected in info["sha256"].items():
        assert fingerprint(FACTORS / name) == expected, name
    return info


class CacheStudy:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        self.index = pd.read_parquet(COHORT)
        self.meta = read(CACHE / "completion.json")
        self.scale = self.meta["scale"]
        self.stations_count = self.meta["stations"]
        self.packed = {}
        self.load_split("train")
        self.load_split("validation")

    def load_split(self, split):
        if split not in self.packed:
            array = np.load(CACHE / f"{split}_x.npy", mmap_mode="r")
            # CUDA copies the read-only array; no writable alias is used on CPU.
            self.packed[split] = torch.from_numpy(array).cuda()

    def predict(self, model, split):
        self.load_split(split)
        model.eval()
        parts = []
        with torch.inference_mode():
            for v in self.packed[split].split(2048):
                prediction = model(decode_inputs(v), v[:, 199].long(), v[:, 196:198], v[:, 198])
                parts.append((prediction * self.scale).clamp_min(0).cpu().numpy())
        return np.concatenate(parts)

    def save_predictions(self, method, seed, split, prediction):
        path = OUTPUT / f"{method}_{seed}_{split}.parquet"
        frame = self.index.loc[self.index.split.eq(split), ["station", "target_date", "label_pm25"]].copy()
        frame = frame.rename(columns={"label_pm25": "y"})
        frame["prediction"] = prediction
        temporary = path.with_suffix(".tmp.parquet")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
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
        prior = [p for p in [cp, history_path, val_path, cp.with_suffix(".tmp.pt"),
                             val_path.with_suffix(".tmp.parquet")] if p.exists()]
        if prior:
            assert restart_incomplete, "Incomplete fit exists: explicit restart required, preserving snapshot"
            backup = OUTPUT / "interruptions" / (f"{method}_{seed}_" + str(time.time_ns()))
            backup.mkdir(parents=True, exist_ok=False)
            for p in prior:
                shutil.copy2(p, backup / p.name)
        data = np.load(FACTORS / f"factor_{seed}.npz")
        weight_key = "base_weight" if method in ["BASE", "MEAN"] else "effective_weight"
        target_key = {"BASE": "target_real", "WEIGHT": "target_real", "MEAN": "mu_GAN",
                      "GAN_BOTH": "mu_GAN", "DONOR_BOTH": "mu_DONOR", "NN_BOTH": "mu_NN"}[method]
        target = torch.tensor(data[target_key], device="cuda")
        weight = torch.tensor(data[weight_key], device="cuda")
        assert target.shape == weight.shape == (1992472,)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = MatchedForecast(self.stations_count, 74).cuda()
        init = initial_hash(model)
        assert init == read(CORE / f"REGION_W2_{seed}.json")["initial_sha256"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        torch.cuda.reset_peak_memory_stats()
        history, best, best_epoch = [], float("inf"), 0
        tick_fit = time.perf_counter()
        for epoch in range(1, 31):
            tick = time.perf_counter()
            model.train()
            rng = torch.Generator(device="cuda").manual_seed(seed * 100000 + epoch)
            order = torch.randperm(len(target), device="cuda", generator=rng)
            numerator_total = torch.zeros((), device="cuda")
            denominator_total = torch.zeros_like(numerator_total)
            for positions in order.split(2048):
                v = self.packed["train"][positions]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(decode_inputs(v), v[:, 199].long(), v[:, 196:198], v[:, 198])
                weights = weight[positions]
                numerator = ((prediction - target[positions]).square() * weights).sum()
                denominator = weights.sum()
                loss = numerator / denominator
                assert torch.isfinite(loss)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                numerator_total += numerator.detach()
                denominator_total += denominator
            m = score(self.index.loc[self.index.split.eq("validation"), "label_pm25"],
                      self.predict(model, "validation"))
            if m["selection_score"] < best - .001:
                best, best_epoch = m["selection_score"], epoch
                temporary = cp.with_suffix(".tmp.pt")
                torch.save(dict(state_dict=model.state_dict(), stations=self.stations_count, input_features=74,
                           method=method, seed=seed, epoch=epoch, initial_sha256=init,
                           no_meteorology=True, information="REGION", unique_history=True, n_extra=0,
                           weight_key=weight_key, target_key=target_key), temporary)
                temporary.replace(cp)
            history.append(dict(epoch=epoch, train_normalized_loss=float(numerator_total / denominator_total),
                           seconds=time.perf_counter()-tick, **m))
            pd.DataFrame(history).to_csv(history_path, index=False)
            log(f"{method} seed={seed} epoch={epoch} val={m['RMSE']:.3f}/{m['RMSE_high']:.3f} best={best_epoch} sec={history[-1]['seconds']:.1f}")
            if epoch >= 10 and epoch - best_epoch >= 8:
                break
        state = torch.load(cp, map_location="cuda", weights_only=True)
        model.load_state_dict(state["state_dict"])
        validation = self.save_predictions(method, seed, "validation", self.predict(model, "validation"))
        np.testing.assert_allclose(validation["selection_score"], best, rtol=1e-6)
        write_json(marker, dict(status="complete", method=method, seed=seed, best_epoch=best_epoch,
                   epochs_run=len(history), all_real_rows=1992472, n_extra=0, unique_history=True,
                   initial_sha256=init, checkpoint_sha256=fingerprint(cp), validation=validation,
                   parameter_count=sum(p.numel() for p in model.parameters()),
                   history_sha256=fingerprint(history_path), validation_prediction_sha256=fingerprint(val_path),
                   factor_sha256=fingerprint(FACTORS / f"factor_{seed}.npz"), weight_key=weight_key,
                   target_key=target_key, training_seconds=time.perf_counter()-tick_fit,
                   optimizer_steps=973 * len(history), peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                   protocol_sha256=fingerprint(OUTPUT / "protocol_lock.json")))
        del model, optimizer, target, weight
        data.close()
        torch.cuda.empty_cache()


def validate_fit(method, seed):
    info = read(OUTPUT / f"{method}_{seed}.json")
    assert info["status"] == "complete" and info["method"] == method and info["seed"] == seed
    assert info["protocol_sha256"] == fingerprint(OUTPUT / "protocol_lock.json")
    checks = {f"{method}_{seed}.pt": info["checkpoint_sha256"],
              f"{method}_{seed}_history.csv": info["history_sha256"],
              f"{method}_{seed}_validation.parquet": info["validation_prediction_sha256"]}
    for name, expected in checks.items():
        assert fingerprint(OUTPUT / name) == expected, name
    assert fingerprint(FACTORS / f"factor_{seed}.npz") == info["factor_sha256"]
    assert info["all_real_rows"] == 1992472 and info["n_extra"] == 0
    return info


def freeze(study):
    choices = []
    frames = {m: [] for m in METHODS}
    for seed in SEEDS:
        infos = [validate_fit(method, seed) for method in METHODS]
        assert len({i["initial_sha256"] for i in infos}) == 1
        for info in infos:
            choices.append(dict(method=info["method"], seed=seed, best_epoch=info["best_epoch"],
                           checkpoint_sha256=info["checkpoint_sha256"], validation=info["validation"]))
            frames[info["method"]].append(pd.read_parquet(OUTPUT / f"{info['method']}_{seed}_validation.parquet"))
    rows = [dict(method=m, **score(f.y, f.prediction)) for m in METHODS for f in [ensemble(frames[m])]]
    value = dict(status="frozen_before_new_development_predictions", choices=choices,
                 validation_ensemble=rows, validation_priority=min(rows, key=lambda r: r["selection_score"])["method"],
                 protocol_sha256=fingerprint(OUTPUT / "protocol_lock.json"), development_only=True)
    path = OUTPUT / "selection.json"
    if path.exists():
        assert read(path) == value, "Frozen model selection changed"
    else:
        write_json(path, value)
    return value


def predict_all(study, selection):
    marker = OUTPUT / "prediction_completion.json"
    if marker.exists():
        info = read(marker)
        assert info["selection_sha256"] == fingerprint(OUTPUT / "selection.json")
        for name, expected in info["sha256"].items():
            assert fingerprint(OUTPUT / name) == expected, name
        log("READ-ONLY completed development predictions verified")
        return
    files = []
    for choice in selection["choices"]:
        method, seed = choice["method"], choice["seed"]
        validate_fit(method, seed)
        model = MatchedForecast(study.stations_count, 74).cuda()
        state = torch.load(OUTPUT / f"{method}_{seed}.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state["state_dict"])
        for split in SPLITS[2:]:
            name = f"{method}_{seed}_{split}.parquet"
            path = OUTPUT / name
            prediction = study.predict(model, split)
            if path.exists():
                old = pd.read_parquet(path)
                expected = study.index.loc[study.index.split.eq(split)]
                np.testing.assert_array_equal(old.station.to_numpy(), expected.station.to_numpy())
                np.testing.assert_array_equal(pd.to_datetime(old.target_date).to_numpy(),
                                              pd.to_datetime(expected.target_date).to_numpy())
                np.testing.assert_array_equal(old.prediction.to_numpy(), prediction)
                np.testing.assert_array_equal(old.y.to_numpy(), expected.label_pm25.to_numpy())
            else:
                study.save_predictions(method, seed, split, prediction)
            files.append(name)
        del model
        torch.cuda.empty_cache()
    assert len(files) == 36
    write_json(marker, dict(status="complete", new_development_predictions=36,
               selection_sha256=fingerprint(OUTPUT / "selection.json"),
               sha256={name: fingerprint(OUTPUT / name) for name in files}, finished_at=stamp()))
    write_json(OUTPUT / "completion.json", dict(status="ready_for_independent_verification",
               new_forecasters=18, new_generators=0, information="REGION", no_2025_access=True,
               finished_at=stamp(), validation_priority=selection["validation_priority"]))
    log("ALL 18 FITS AND NEW DEVELOPMENT PREDICTIONS COMPLETE")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "train", "predict", "all"], default="all")
    parser.add_argument("--restart-incomplete", action="store_true")
    args = parser.parse_args()
    awake = ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001)
    try:
        prepare()
        verify_factors()
        if args.stage == "prepare":
            return
        study = CacheStudy()
        if args.stage in ["train", "all"]:
            for seed in SEEDS:
                for method in METHODS:
                    study.fit(method, seed, args.restart_incomplete)
        selection = freeze(study)
        if args.stage in ["predict", "all"]:
            predict_all(study, selection)
    finally:
        awake(0x80000000)


if __name__ == "__main__":
    main()
