"""Read-only replay of the 2015--2024 nationwide data contract.

Writes only results/experiment_audit_v1/data_contract.  Does not import a
training module, change a completed experiment, or open 2025 station data.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/national_v1"
FEATURES = ROOT / "data/precursor_information_v1"
HOURS = ROOT / "data/monitor_confirmation_v1"
STRONG = ROOT / "results/strong_baseline_v1"
OUTPUT = ROOT / "results/experiment_audit_v1/data_contract"
PERIODS = {
    "train": ("2015-01-01", "2021-12-31"),
    "validation": ("2022-01-01", "2022-12-31"),
    "development_test": ("2023-01-01", "2023-12-31"),
    "development_2024": ("2024-01-01", "2024-10-26"),
}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def keys(day, station, nstations):
    """Collision-free integer keys, independent of DataFrame order."""
    return np.asarray(day, dtype="int64") * nstations + np.asarray(station, dtype="int64")


def replay_stats(raw, used):
    """Independent fitted statistics without allocating the normalized tensor."""
    values = raw[used]
    median = np.nanmedian(values, axis=0)
    assert np.isfinite(median).all()
    clean = np.where(np.isfinite(values), values, median)
    result = {
        "median": median,
        "mean": clean.mean(axis=0, dtype="float64").astype("float32"),
        "std": np.maximum(clean.std(axis=0, dtype="float64").astype("float32"), 1e-6),
        "unique_training_input_days": int(used.sum()),
    }
    del values, clean
    gc.collect()
    return result


def exposure_ledger():
    """Select only existing pilot metadata; never inspect a prediction CSV."""
    path = ROOT / "results/pilot_v1/config.json"
    pilot = json.loads(path.read_text(encoding="utf8"))
    assert pilot["status"] == "complete"
    cities = []
    for city in pilot["args"]["cities"]:
        metadata = pilot["source_audit"]["cities"][city]
        cities.append({
            "city": city,
            "source_start": metadata["start"],
            "source_end": metadata["end"],
        })
    assert all(item["source_end"] == "2025-02-28" for item in cities)
    return {
        "status": "metadata_exposure_recorded",
        "completed_city_experiment": relative(path),
        "completed_city_experiment_sha256": digest(path),
        "pilot_status": pilot["status"],
        "pilot_validation": pilot["validation"],
        "pilot_test": pilot["test"],
        "metadata_fields_read": [
            "status", "args.cities", "validation", "test",
            "source_audit.cities.<city>.start",
            "source_audit.cities.<city>.end",
        ],
        "cities": cities,
        "earlier_explicit_disclosure": {
            "path": "NATIONAL_PROTOCOL.md", "line": 19,
            "sha256": digest(ROOT / "NATIONAL_PROTOCOL.md"),
            "description": "The existing protocol already records city-result development exposure through 2025.",
        },
        "national_2025_station_concentrations_opened_by_this_audit": False,
        "national_2025_prediction_errors_opened_by_this_audit": False,
        "interpretation": (
            "New national 2025 station CSVs being unanalysed does not establish "
            "that the whole 2025 period was unexposed: city experiments include "
            "January--February. The exact relation of city aggregation to national "
            "station records is not independently established here."
        ),
        "recommended_main_confirmation_target_start": "2025-03-01",
        "recommended_main_confirmation_target_end": "2025-12-31",
        "recommendation_status": (
            "Boundary recommendation only, not a frozen final evaluation protocol; "
            "all methods, eligibility and metrics must be fixed before confirmation."
        ),
        "history_boundary_note": (
            "A March 1 target may use earlier observed historical inputs; this "
            "does not make January--February targets part of the main confirmation."
        ),
    }


def verify_saved():
    completion = json.loads((OUTPUT / "completion.json").read_text(encoding="utf8"))
    assert completion["status"] == "passed"
    for section in ["sources_sha256", "inputs_sha256"]:
        for name, expected in completion[section].items():
            assert digest(ROOT / name) == expected, name
    for name, expected in completion["outputs_sha256"].items():
        assert digest(OUTPUT / name) == expected, name
    print("PASS saved data-contract provenance and outputs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_saved()
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(__file__), ROOT / "src/national_preprocess.py",
        ROOT / "src/national_samples.py", ROOT / "src/national_weather_join.py",
        ROOT / "src/national_train.py", ROOT / "src/national_matched_train.py",
        ROOT / "src/precursor_train.py", ROOT / "src/precursor_features.py",
        ROOT / "src/monitor_confirmation.py", ROOT / "src/strong_baseline.py",
    ]
    inputs = [
        DATA / "pollutant_daily.npy", DATA / "tensor_dates.parquet",
        DATA / "tensor_stations.csv", DATA / "source_manifest.csv",
        FEATURES / "cohort.parquet", HOURS / "hour_features.npy",
        FEATURES / "pm10_features.npy", FEATURES / "regional_features.npy",
        ROOT / "results/pilot_v1/config.json", ROOT / "NATIONAL_PROTOCOL.md",
    ]
    inputs += [DATA / f"sample_index_{year}.parquet" for year in range(2015, 2024)]
    inputs += [STRONG / f"preprocessor_{name}.npz" for name in ["air", "hour", "pm10", "regional"]]
    source_hashes = {relative(path): digest(path) for path in sources}
    input_hashes = {relative(path): digest(path) for path in inputs}
    lock = {
        "sources_sha256": source_hashes, "inputs_sha256": input_hashes,
        "periods": PERIODS, "prediction_history_days": 7,
        "output_only": relative(OUTPUT),
        "no_2025_national_numeric_access": True,
    }
    # Canonical JSON removes tuple/list ambiguity without changing the protocol.
    lock = json.loads(json.dumps(lock))
    lock_path = OUTPUT / "protocol_lock.json"
    if lock_path.exists():
        assert json.loads(lock_path.read_text(encoding="utf8")) == lock, "Changed source/input: use a new audit version."
    else:
        write_json(lock_path, lock)

    cohort = pd.read_parquet(FEATURES / "cohort.parquet")
    raw = np.load(DATA / "pollutant_daily.npy", mmap_mode="r")
    dates = pd.DatetimeIndex(pd.read_parquet(DATA / "tensor_dates.parquet").date)
    catalog = pd.read_csv(DATA / "tensor_stations.csv")
    assert raw.shape[:2] == (len(dates), len(catalog))
    assert dates.max() <= pd.Timestamp("2024-10-26"), "Never audit a 2025 numeric tensor."
    assert dates.is_unique and (np.diff(dates.to_numpy()) == np.timedelta64(1, "D")).all()
    np.testing.assert_array_equal(catalog.station_index, np.arange(len(catalog)))
    assert catalog.station.is_unique
    assert set(cohort.split) == set(PERIODS)
    assert not cohort.duplicated(["station", "target_date"]).any()
    day = cohort.target_date_index.to_numpy(dtype="int64")
    station = cohort.station_index.to_numpy(dtype="int64")
    assert (day >= 7).all() and (day < len(dates)).all()
    assert (station >= 0).all() and (station < len(catalog)).all()
    np.testing.assert_array_equal(dates[day], pd.DatetimeIndex(cohort.target_date))
    np.testing.assert_array_equal(catalog.station.to_numpy()[station], cohort.station)
    np.testing.assert_array_equal(raw[day, station, 0], cohort.label_pm25.to_numpy(dtype="float32"))
    assert np.isfinite(cohort.label_pm25).all() and cohort.label_pm25.ge(0).all()

    train = cohort.loc[cohort.split.eq("train")]
    seen = np.sort(train.station_index.unique())
    assert len(seen) == 1172
    assert catalog.iloc[seen].train_eligible_70.all()
    allowed = np.zeros(len(catalog), dtype=bool)
    allowed[seen] = True
    observed = np.isfinite(raw[:, :, 0])
    cumulative = np.concatenate([
        np.zeros((1, len(catalog)), dtype="int32"),
        np.cumsum(observed, axis=0, dtype="int32"),
    ])
    history = np.zeros_like(observed)
    history[7:] = (cumulative[7:len(dates)] - cumulative[:len(dates)-7]) == 7
    split_checks = []
    for split, (first, last) in PERIODS.items():
        period = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        pure_day, pure_station = np.nonzero(observed & history & allowed[None] & period[:, None])
        selected = cohort.loc[cohort.split.eq(split)]
        current_keys = keys(selected.target_date_index, selected.station_index, len(catalog))
        pure_keys = keys(pure_day, pure_station, len(catalog))
        np.testing.assert_array_equal(np.sort(current_keys), np.sort(pure_keys))
        missing_history = sum(int((~np.isfinite(raw[
            selected.target_date_index.to_numpy()-lag,
            selected.station_index.to_numpy(), 0,
        ])).sum()) for lag in range(1, 8))
        assert missing_history == 0
        unseen = len(set(selected.station_index) - set(seen))
        assert unseen == 0
        record = {
            "split": split, "rows": len(selected), "stations": int(selected.station.nunique()),
            "pure_monitor_rows_same_seen_stations": len(pure_keys),
            "added_keys": int(np.setdiff1d(pure_keys, current_keys).size),
            "removed_keys": int(np.setdiff1d(current_keys, pure_keys).size),
            "missing_past_pm25_values": missing_history,
            "station_identities_unseen_in_train": unseen,
            "first_target": str(selected.target_date.min().date()),
            "last_target": str(selected.target_date.max().date()),
        }
        split_checks.append(record)
        print(f"PASS labels/date/history/seen-station pure keys: {split} {len(selected)}", flush=True)
    assert train.target_date.max() < cohort.loc[cohort.split.eq("validation"), "target_date"].min()
    assert cohort.loc[cohort.split.eq("validation"), "target_date"].max() < cohort.loc[cohort.split.eq("development_test"), "target_date"].min()
    assert cohort.loc[cohort.split.eq("development_test"), "target_date"].max() < cohort.loc[cohort.split.eq("development_2024"), "target_date"].min()
    contract = {
        "status": "passed", "full_cohort_rows": len(cohort),
        "full_source_label_equality": True, "calendar_date_index_equality": True,
        "source_station_identity_equality": True, "no_duplicate_station_target_dates": True,
        "split_checks": split_checks,
        "eligibility_conclusion": (
            "At the existing fixed 1172 TRAIN stations, pure target-valid plus "
            "seven-complete-PM2.5-days eligibility reproduces every current split "
            "exactly. Current numerical data provide no omitted-window repair."
        ),
    }
    write_json(OUTPUT / "contract_checks.json", contract)

    used = np.zeros(raw.shape[:2], dtype=bool)
    for lag in range(1, 8):
        used[train.target_date_index.to_numpy()-lag, train.station_index.to_numpy()] = True
    used_days = np.flatnonzero(used.any(axis=1))
    assert dates[used_days].max() < pd.Timestamp("2022-01-01")
    normalizations = []
    feature_paths = {
        "air": DATA / "pollutant_daily.npy", "hour": HOURS / "hour_features.npy",
        "pm10": FEATURES / "pm10_features.npy", "regional": FEATURES / "regional_features.npy",
    }
    for name, path in feature_paths.items():
        tensor = np.load(path, mmap_mode="r")
        assert tensor.shape[:2] == raw.shape[:2]
        actual = replay_stats(tensor, used)
        saved = np.load(STRONG / f"preprocessor_{name}.npz")
        for key, value in actual.items():
            np.testing.assert_array_equal(value, saved[key], err_msg=name + "/" + key)
        item = {
            "feature": name, "training_unique_station_days": int(used.sum()),
            "first_training_input_date": str(dates[used_days[0]].date()),
            "last_training_input_date": str(dates[used_days[-1]].date()),
            "median_mean_std_exact_replay": True,
        }
        if name == "air":
            target_scale = float(train.label_pm25.std(ddof=0))
            np.testing.assert_allclose(target_scale, float(saved["target_scale"]), rtol=1e-8, atol=0)
            item.update(target_scale=target_scale, target_scale_train_only_replayed=True)
        normalizations.append(item)
        print("PASS independently recomputed TRAIN-only statistics: " + name, flush=True)
        del tensor, saved
        gc.collect()
    write_json(OUTPUT / "normalization_checks.json", {
        "status": "passed", "no_training_module_imported": True,
        "no_validation_or_development_values_used_for_fitting": True,
        "checks": normalizations,
    })

    scope = []
    full_train_stations = set()
    for year in range(2015, 2024):
        index = pd.read_parquet(DATA / f"sample_index_{year}.parquet")
        main = index.loc[index.train_eligible_70]
        split = "train" if year <= 2021 else ("validation" if year == 2022 else "development_test")
        current = cohort.loc[cohort.split.eq(split) & cohort.target_date.dt.year.eq(year)]
        assert set(current.station).issubset(set(main.station))
        if year <= 2021:
            full_train_stations.update(main.station)
        excluded = main.loc[~main.station_index.isin(seen)]
        assert len(main) == len(current) + len(excluded)
        scope.append({
            "year": year, "split": split, "air70_rows": len(main),
            "air70_stations": int(main.station.nunique()), "current_rows": len(current),
            "current_stations": int(current.station.nunique()),
            "excluded_rows": len(excluded), "excluded_stations": int(excluded.station.nunique()),
            "excluded_row_fraction": len(excluded) / len(main),
            "scope_difference_is_other_stations_only": True,
        })
    scope_table = pd.DataFrame(scope)
    scope_table.to_csv(OUTPUT / "scope_counts.csv", index=False)
    train_scope = scope_table.loc[scope_table.split.eq("train")]
    scope_summary = {
        "raw_station_codes": len(catalog), "coordinate_valid_codes": int(catalog.coordinate_valid.sum()),
        "air70_training_stations": len(full_train_stations), "current_training_stations": len(seen),
        "air70_training_rows": int(train_scope.air70_rows.sum()),
        "current_training_rows": int(train_scope.current_rows.sum()),
        "excluded_training_rows": int(train_scope.excluded_rows.sum()),
        "excluded_training_row_fraction": float(train_scope.excluded_rows.sum() / train_scope.air70_rows.sum()),
        "limitation_already_disclosed": True,
        "existing_checkpoint_extension_to_other_stations_is_not_a_valid_seen_station_control": True,
    }
    write_json(OUTPUT / "scope_summary.json", scope_summary)
    ledger = exposure_ledger()
    write_json(OUTPUT / "exposure_ledger.json", ledger)
    report = (
        "# 数据与暴露合同独立核验\n\n"
        f"全部 {len(cohort):,} 行标签、日期索引、站点身份与规范张量一致，站点日期无重复，过去七日 PM2.5 完整。"
        "固定当前1172个训练站点后，纯空气资格重建四个时期的窗口键均与现队列完全相同；无需修补额外窗口。\n\n"
        + pd.DataFrame(split_checks).to_markdown(index=False) + "\n\n"
        "空气、小时、PM10、邻站四类归一化均独立从TRAIN唯一输入站点日重算并逐项一致，"
        f"唯一输入站点日 {int(used.sum()):,}，最晚输入日期 {dates[used_days[-1]].date()}。"
        "未调用训练模块，也未改写任何历史结果或预处理文件。\n\n"
        f"资料包含{len(catalog)}个站点代码；空气70%训练覆盖队列{len(full_train_stations)}站、"
        f"{int(train_scope.air70_rows.sum()):,}行；当前训练1172站、{len(train):,}行，"
        f"减少{int(train_scope.excluded_rows.sum()):,}行。范围差异是其他站点，而非当前1172站内漏掉窗口。"
        "旧检查点不能把未训练的站点嵌入直接追加为公平已见站评价。此范围限制先前已经披露。\n\n"
        "旧pilot元数据证明三城市已完成测试资料截至2025-02-28；原全国协议已记录相关开发暴露。"
        "新全国2025站点CSV尚未进行数值分析，不能据此把2025全年称作完全未暴露。"
        "建议最终确认主目标期从2025-03-01开始；这只是边界建议，正式方案仍须另行冻结。"
        "本核验未打开任何全国2025浓度或预测文件，亦未读取旧pilot预测数值。\n\n"
        "来源和输入SHA256、逐项核验、范围表及暴露账本见同目录JSON/CSV；"
        "运行命令：D:\\anaconda\\envs\\timegan\\python.exe src/audit_data_contract.py。"
        "再次仅核对指纹可加 --verify-only。\n"
    )
    (OUTPUT / "audit_report.md").write_text(report, encoding="utf8")
    output_names = [
        "protocol_lock.json", "contract_checks.json", "normalization_checks.json",
        "scope_counts.csv", "scope_summary.json", "exposure_ledger.json", "audit_report.md",
    ]
    write_json(OUTPUT / "completion.json", {
        "status": "passed",
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "sources_sha256": source_hashes, "inputs_sha256": input_hashes,
        "outputs_sha256": {name: digest(OUTPUT / name) for name in output_names},
        "cohort_rows_fully_audited": len(cohort),
        "four_split_key_reconstructions": True,
        "four_train_only_normalizers_exact_recomputed": True,
        "old_pilot_metadata_exposure_recorded": True,
        "new_2025_national_numeric_access": False,
        "writes_restricted_to_audit_output": relative(OUTPUT),
    })
    verify_saved()
    print(json.dumps(scope_summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
