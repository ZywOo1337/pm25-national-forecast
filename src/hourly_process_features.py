"""Canonical PM2.5 hourly residuals; sparse required dates; TRAIN-only moments."""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
from national_preprocess import parse_source, SOURCE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/national_v1"
OUTPUT = ROOT / "data/hourly_process_v1"
COHORT = ROOT / "data/precursor_information_v1/cohort.parquet"


def fingerprint(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message):
    line = stamp() + " " + message
    print(line, flush=True)
    with (OUTPUT / "progress.log").open("a", encoding="utf8") as handle:
        handle.write(line + "\n")


def source_path(name):
    windows = PureWindowsPath(str(name))
    assert not windows.drive and not windows.root
    assert ".." not in windows.parts
    path = (SOURCE / name).resolve()
    assert path.is_relative_to(SOURCE.resolve()) and path.is_file()
    return path


def used_history(cohort, shape, split=None):
    frame = cohort if split is None else cohort.loc[cohort.split.eq(split)]
    days = frame.target_date_index.to_numpy(dtype="int64")
    stations = frame.station_index.to_numpy(dtype="int64")
    assert (days >= 7).all() and (days < shape[0]).all()
    assert (stations >= 0).all() and (stations < shape[1]).all()
    used = np.zeros(shape[:2], dtype=bool)
    for lag in range(1, 8):
        used[days - lag, stations] = True
    return used


def pm_only(content):
    lines = content.splitlines()
    return b"\n".join([lines[0]] + [line for line in lines[1:]
                     if len(parts := line.split(b",", 3)) >= 3 and parts[2] == b"PM2.5"])


def extract_hours(frame, stations, date):
    dates = pd.to_numeric(frame.date, errors="coerce")
    hours = pd.to_numeric(frame.hour, errors="coerce")
    good = dates.eq(int(date.strftime("%Y%m%d"))) & hours.between(0, 23) & hours.mod(1).eq(0)
    good &= frame["type"].eq("PM2.5")
    part = frame.loc[good, ["hour"] + list(stations)]
    values = part[list(stations)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
    values[(~np.isfinite(values)) | (values < 0)] = np.nan
    table = pd.DataFrame(values, index=part.hour.to_numpy(), columns=stations)
    conflicts = 0
    if table.index.duplicated().any():
        grouped = table.groupby(level=0)
        bad = grouped.nunique().gt(1)
        conflicts = int(bad.sum().sum())
        table = grouped.first().mask(bad)
    values = table.reindex(range(24)).to_numpy(dtype="float32")
    count = np.isfinite(values).sum(axis=0)
    daily = np.full(len(stations), np.nan, dtype="float32")
    np.divide(np.nansum(values, axis=0, dtype="float64"), count, out=daily, where=count >= 20)
    return values, daily, count, dict(invalid_pm25_keys=int((frame["type"].eq("PM2.5") & ~good).sum()),
                                     duplicate_hour_conflicts=conflicts)


def build_residuals(values, daily):
    values = np.asarray(values, dtype="float32")
    daily = np.asarray(daily, dtype="float32")
    valid = np.isfinite(values) & np.isfinite(daily)[None, :]
    residual = np.zeros_like(values)
    np.subtract(values, daily[None, :], out=residual, where=valid)
    return residual.T.copy(), valid.T.astype("uint8")


def fit_moments(residual, valid, used):
    assert residual.shape == valid.shape == used.shape + (24,)
    total, squared, count = 0., 0., 0
    for day in np.flatnonzero(used.any(axis=1)):
        rows = used[day]
        r = np.asarray(residual[day, rows])
        mask = np.asarray(valid[day, rows], dtype=bool)
        assert (mask.sum(axis=1) >= 20).all()
        values = r[mask].astype("float64")
        assert np.isfinite(values).all()
        total += float(values.sum())
        squared += float(np.square(values).sum())
        count += len(values)
    assert count > 0
    mean = total / count
    variance = squared / count - mean * mean
    assert variance > 0 and math.isfinite(variance)
    return dict(mean=mean, std=math.sqrt(variance), valid_hour_count=count,
                unique_training_station_days=int(used.sum()), ddof=0)


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = ["HOURLY_PROCESS_DATA_PROTOCOL.md", "src/hourly_process_features.py", "src/national_preprocess.py"]
    inputs = [COHORT] + [DATA / name for name in [
        "source_manifest.csv", "pollutant_daily.npy", "pollutant_daily_hours.npy",
        "tensor_dates.parquet", "tensor_stations.csv"]]
    lock = dict(target="past PM2.5 hourly residuals", no_2025_access=True,
                sources={p: fingerprint(ROOT / p) for p in sources},
                inputs={p.relative_to(ROOT).as_posix(): fingerprint(p) for p in inputs})
    path = OUTPUT / "protocol_lock.json"
    if path.exists():
        assert read(path) == lock, "Changed source/data; use a new feature version"
    else:
        write_json(path, lock)
        for p in sources:
            shutil.copy2(ROOT / p, OUTPUT / p.replace("/", "_"))
    return lock


def verify_completed():
    completion = read(OUTPUT / "completion.json")
    assert completion["status"] == "complete"
    for name, expected in completion["sha256"].items():
        assert fingerprint(OUTPUT / name) == expected, name
    records = pd.read_csv(OUTPUT / "source_records.csv")
    for row in records.itertuples():
        assert fingerprint(source_path(row.source)) == row.sha256, row.source
    log("READ-ONLY completed hourly features verified")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    prepare()
    if (OUTPUT / "completion.json").exists():
        verify_completed()
        return
    assert not args.verify_only, "Hourly features are not complete"
    started = time.perf_counter()
    dates = pd.DatetimeIndex(pd.read_parquet(DATA / "tensor_dates.parquet").date)
    catalog = pd.read_csv(DATA / "tensor_stations.csv")
    codes = pd.Index(catalog.station)
    np.testing.assert_array_equal(catalog.station_index, np.arange(len(codes)))
    daily = np.load(DATA / "pollutant_daily.npy", mmap_mode="r")
    hours = np.load(DATA / "pollutant_daily_hours.npy", mmap_mode="r")
    cohort = pd.read_parquet(COHORT, columns=["split", "target_date_index", "station_index"])
    used = used_history(cohort, daily.shape)
    train = used_history(cohort, daily.shape, "train")
    assert int(used.sum()) == 3510909 and int(train.sum()) == 2490982
    needed = np.flatnonzero(used.any(axis=1))
    assert len(needed) == 3401 and dates[needed].max() <= pd.Timestamp("2024-10-25")
    manifest = pd.read_csv(DATA / "source_manifest.csv")
    manifest.date = pd.to_datetime(manifest.date)
    assert not manifest.date.duplicated().any()
    manifest = manifest.set_index("date")
    assert manifest.loc[dates[needed]].status.eq("ok").all()
    all_records, year_files = [], []
    for year in np.unique(dates[needed].year):
        positions = np.flatnonzero(dates.year == year)
        required = needed[dates[needed].year == year]
        filenames = {key: f"{key}_{year}.npy" for key in ["residual", "valid", "counts", "processed"]}
        marker = OUTPUT / f"year_{year}.json"
        records_name = f"sources_{year}.csv"
        if marker.exists():
            info = read(marker)
            assert info["status"] == "complete"
            for name, expected in info["sha256"].items():
                assert fingerprint(OUTPUT / name) == expected, name
            records = pd.read_csv(OUTPUT / records_name)
            for row in records.itertuples():
                assert fingerprint(source_path(row.source)) == row.sha256
            all_records.extend(records.to_dict("records"))
            year_files += list(info["sha256"]) + [marker.name]
            log(f"Kept verified year {year}")
            continue
        arrays = {}
        for key, name in filenames.items():
            shape = (len(positions), len(codes), 24) if key in ["residual", "valid"] else (
                    (len(positions), len(codes)) if key == "counts" else (len(positions),))
            dtype = "float32" if key == "residual" else "uint8"
            arrays[key] = np.lib.format.open_memmap(OUTPUT / (name + ".partial"), mode="w+", dtype=dtype, shape=shape)
            arrays[key][:] = 0
        records = []
        for number, day in enumerate(required, 1):
            date = dates[day]
            entry = manifest.loc[date]
            path = source_path(entry.source)
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            assert digest == entry.sha256 and len(content) == entry.bytes, str(path)
            frame, stations, column_qc = parse_source(pm_only(content))
            values, reconstructed, count, qc = extract_hours(frame, stations, date)
            columns = codes.get_indexer(stations)
            assert (columns >= 0).all()
            np.testing.assert_array_equal(reconstructed, daily[day, columns, 0])
            np.testing.assert_array_equal(count, hours[day, columns, 0])
            residual, mask = build_residuals(values, reconstructed)
            pick = day - positions[0]
            arrays["residual"][pick, columns] = residual
            arrays["valid"][pick, columns] = mask
            arrays["counts"][pick, columns] = count.astype("uint8")
            arrays["processed"][pick] = 1
            # Fixed windows may not be discarded because hourly recovery failed.
            required_codes = np.flatnonzero(used[day])
            assert (arrays["valid"][pick, required_codes].sum(axis=1) >= 20).all()
            records.append(dict(date=str(date.date()), date_index=int(day), source=entry.source,
                           sha256=digest, station_columns=len(stations),
                           valid_daily_station_days=int(np.isfinite(reconstructed).sum()),
                           **column_qc, **qc))
            if number % 50 == 0:
                log(f"Hourly raw {year}: {number}/{len(required)} source days; exact daily/count recovery")
        for key, array in arrays.items():
            array.flush()
        arrays.clear()
        del array
        for name in filenames.values():
            (OUTPUT / (name + ".partial")).replace(OUTPUT / name)
        pd.DataFrame(records).to_csv(OUTPUT / records_name, index=False)
        names = list(filenames.values()) + [records_name]
        write_json(marker, dict(status="complete", days=len(required),
                   sha256={n: fingerprint(OUTPUT / n) for n in names}))
        all_records.extend(records)
        year_files += names + [marker.name]
        log(f"Hourly raw year {year} COMPLETE")
    names = {"residual": "residuals.npy", "valid": "valid.npy",
             "counts": "observed_hours.npy", "processed": "processed_days.npy"}
    for key, name in names.items():
        shape = daily.shape[:2] + (24,) if key in ["residual", "valid"] else (
                daily.shape[:2] if key == "counts" else (len(dates),))
        dtype = "float32" if key == "residual" else "uint8"
        output = np.lib.format.open_memmap(OUTPUT / (name + ".partial"), mode="w+", dtype=dtype, shape=shape)
        output[:] = 0
        for year in np.unique(dates[needed].year):
            positions = np.flatnonzero(dates.year == year)
            source = np.load(OUTPUT / f"{key}_{year}.npy", mmap_mode="r")
            output[positions[0]:positions[-1] + 1] = source
        output.flush()
        del output, source
        (OUTPUT / (name + ".partial")).replace(OUTPUT / name)
    np.save(OUTPUT / "used_train.npy", train)
    np.save(OUTPUT / "used_history.npy", used)
    residual = np.load(OUTPUT / "residuals.npy", mmap_mode="r")
    valid = np.load(OUTPUT / "valid.npy", mmap_mode="r")
    processed = np.load(OUTPUT / "processed_days.npy", mmap_mode="r")
    np.testing.assert_array_equal(np.flatnonzero(processed), needed)
    stats = fit_moments(residual, valid, train)
    train_days = np.flatnonzero(train.any(axis=1))
    stats.update(first=str(dates[train_days[0]].date()), last=str(dates[train_days[-1]].date()),
                 center="canonical historical daily PM2.5", missing_normalized_value=0.,
                 scope="unique TRAIN history station-days; each valid hour counted once",
                 normalization="float32(r-float32(mean))/float32(std); invalid=0")
    write_json(OUTPUT / "normalizer.json", stats)
    normalized = np.lib.format.open_memmap(OUTPUT / "normalized.npy.partial", mode="w+", dtype="float32", shape=residual.shape)
    for start in range(0, len(dates), 32):
        values = (np.asarray(residual[start:start+32]) - np.float32(stats["mean"])) / np.float32(stats["std"])
        normalized[start:start+32] = np.where(valid[start:start+32].astype(bool), values, np.float32(0))
    normalized.flush()
    del normalized
    (OUTPUT / "normalized.npy.partial").replace(OUTPUT / "normalized.npy")
    pd.DataFrame(all_records).to_csv(OUTPUT / "source_records.csv", index=False)
    files = list(names.values()) + ["used_train.npy", "used_history.npy", "normalizer.json",
            "normalized.npy", "source_records.csv", "protocol_lock.json"] + year_files
    write_json(OUTPUT / "completion.json", dict(status="complete", finished_at=stamp(),
               source_days=len(needed), unique_history_station_days=int(used.sum()),
               unique_train_station_days=int(train.sum()), all_source_daily_and_count_exact=True,
               no_2025_access=True, seconds=time.perf_counter()-started,
               sha256={n: fingerprint(OUTPUT / n) for n in files}))
    log(f"HOURLY DATA COMPLETE: {len(needed)} sources; TRAIN valid hours={stats['valid_hour_count']}; independent verification pending")


if __name__ == "__main__":
    main()
