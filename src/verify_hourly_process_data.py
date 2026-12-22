"""Independent CPU verification of the frozen 2015--2024 hourly process data.

The sampled raw reader deliberately does not import the production parser.
No predictor is fitted, and no 2025 concentration or prediction is read.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / 'data/hourly_process_v1'
DATA = ROOT / 'data/national_v1'
SOURCE = ROOT.parent / '数据资料'
COHORT = ROOT / 'data/precursor_information_v1/cohort.parquet'


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def progress(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + message, flush=True)


def read_raw_hours(content, date):
    """Return source station codes and a cleaned 24 x station matrix.

    Merge duplicate columns before dropping negative/nonfinite concentrations;
    merge duplicate hours after that cleaning. These two steps do not commute.
    """
    reader = csv.reader(io.StringIO(content.decode('utf-8-sig')))
    header = next(reader)
    assert header[:3] == ['date', 'hour', 'type']
    codes = list(dict.fromkeys(header[3:]))
    positions = {code: [] for code in codes}
    for column, code in enumerate(header[3:], 3):
        positions[code].append(column)
    first = np.full((24, len(codes)), np.nan, dtype=np.float32)
    conflict = np.zeros_like(first, dtype=bool)
    expected_date = int(pd.Timestamp(date).strftime('%Y%m%d'))
    invalid_keys = duplicate_hours = column_conflicts = 0
    seen_hours = set()
    for row in reader:
        if len(row) < 3 or row[2] != 'PM2.5':
            continue
        try:
            day, hour = float(row[0]), float(row[1])
        except ValueError:
            invalid_keys += 1
            continue
        if day != expected_date or not np.isfinite(hour) or not 0 <= hour <= 23 or hour != int(hour):
            invalid_keys += 1
            continue
        assert len(row) == len(header), 'Malformed PM2.5 source row'
        values = np.empty(len(codes), dtype=np.float32)
        for station, code in enumerate(codes):
            cells = []
            for column in positions[code]:
                try:
                    cells.append(np.float32(row[column]))
                except (ValueError, OverflowError):
                    cells.append(np.float32(np.nan))
            cells = np.asarray(cells, dtype=np.float32)
            known = cells[~np.isnan(cells)]  # infinities participate in the pre-cleaning conflict test
            if len(np.unique(known)) > 1:
                values[station] = np.nan
                column_conflicts += 1
            else:
                values[station] = known[0] if len(known) else np.nan
        values[(~np.isfinite(values)) | (values < 0)] = np.nan
        hour = int(hour)
        if hour in seen_hours:
            duplicate_hours += 1
        seen_hours.add(hour)
        known = np.isfinite(values)
        previous = np.isfinite(first[hour])
        conflict[hour] |= known & previous & (values != first[hour])
        fill = known & ~previous
        first[hour, fill] = values[fill]
    first[conflict] = np.nan
    return codes, first, dict(invalid_pm25_keys=invalid_keys, duplicate_pm25_hours=duplicate_hours,
                             duplicate_column_conflicts=column_conflicts,
                             duplicate_hour_conflicts=int(conflict.sum()))


def sample_dates(processed, dates, manifest, counts, daily, history, number=50):
    """Stratify on source/input properties, never predictor errors."""
    available = np.flatnonzero(processed)
    selected = []

    def add(values):
        for value in values:
            value = int(value)
            if value not in selected:
                selected.append(value)

    for year in np.unique(dates[available].year):
        part = available[dates[available].year == year]
        add([part[0], part[len(part) // 2], part[-1]])
    duplicate = manifest.loc[manifest.duplicate_station_columns.fillna(0).gt(0), 'date']
    duplicate_positions = dates.get_indexer(duplicate)
    duplicate_positions = duplicate_positions[(duplicate_positions >= 0)]
    duplicate_positions = duplicate_positions[processed[duplicate_positions].astype(bool)]
    if len(duplicate_positions):
        add([duplicate_positions[0], duplicate_positions[len(duplicate_positions) // 2], duplicate_positions[-1]])
    borderline = available[np.any(history[available] & (counts[available] == 20), axis=1)]
    if len(borderline):
        add([borderline[0], borderline[len(borderline) // 2], borderline[-1]])
    peak = np.max(np.where(history, daily[:, :, 0], -np.inf), axis=1)
    add(available[np.argsort(peak[available], kind='stable')[-3:]])
    rng = np.random.default_rng(20261011)
    add(rng.permutation(available))
    return sorted(selected[:min(number, len(available))])


def verify(sample_days=50, window_count=100):
    started = time.strftime('%Y-%m-%d %H:%M:%S')
    previous_path = FEATURES / 'verification.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else None
    marker = FEATURES / 'completion.json'
    assert marker.exists(), 'Preprocessing must complete before independent verification'
    completion_digest = fingerprint(marker)
    completion = json.loads(marker.read_text(encoding='utf-8'))
    assert completion['status'] == 'complete'
    assert isinstance(completion.get('sha256'), dict), 'Completion must enumerate output file hashes'
    output_hashes = {}
    for name, recorded in completion['sha256'].items():
        path = FEATURES / name
        assert path.resolve().is_relative_to(FEATURES.resolve())
        digest = fingerprint(path)
        expected = recorded['sha256'] if isinstance(recorded, dict) else recorded
        assert digest == expected, f'Completed preprocessing artifact changed: {name}'
        output_hashes[name] = digest
    lock = json.loads((FEATURES / 'protocol_lock.json').read_text(encoding='utf-8'))
    for name, expected in lock.get('sources', {}).items():
        assert fingerprint(ROOT / name) == expected, f'Locked source changed: {name}'
    for name, expected in lock.get('inputs', {}).items():
        assert fingerprint(ROOT / name) == expected, f'Locked canonical input changed: {name}'
    if previous is not None:
        assert previous['status'] == 'passed'
        assert previous['source_sha256'] == fingerprint(__file__)
        assert previous['completion_sha256'] == completion_digest
        assert previous['protocol_lock_sha256'] == fingerprint(FEATURES / 'protocol_lock.json')
        assert previous['independent_csv_days'] == sample_days
        assert previous['past_only_windows_checked'] == window_count
        for name, expected in previous['verification_outputs'].items():
            assert fingerprint(FEATURES / name) == expected, f'Verification output changed: {name}'
    dates = pd.DatetimeIndex(pd.read_parquet(DATA / 'tensor_dates.parquet').date)
    codes = pd.Index(pd.read_csv(DATA / 'tensor_stations.csv').station.astype(str))
    assert dates.is_unique and dates.max() <= pd.Timestamp('2024-10-26')
    assert (np.diff(dates.values) == np.timedelta64(1, 'D')).all()
    daily = np.load(DATA / 'pollutant_daily.npy', mmap_mode='r')
    canonical_hours = np.load(DATA / 'pollutant_daily_hours.npy', mmap_mode='r')
    cohort = pd.read_parquet(COHORT)
    assert pd.to_datetime(cohort.target_date).max() <= pd.Timestamp('2024-10-26')
    assert not cohort.duplicated(['station_index', 'target_date_index']).any()
    shape = (len(dates), len(codes))
    history = np.zeros(shape, dtype=bool)
    train_used = np.zeros(shape, dtype=bool)
    for lag in range(1, 8):
        day = cohort.target_date_index.to_numpy() - lag
        station = cohort.station_index.to_numpy()
        assert (day >= 0).all()
        history[day, station] = True
        train = cohort.split.eq('train').to_numpy()
        train_used[day[train], station[train]] = True
    np.testing.assert_array_equal(np.load(FEATURES / 'used_history.npy', mmap_mode='r'), history)
    np.testing.assert_array_equal(np.load(FEATURES / 'used_train.npy', mmap_mode='r'), train_used)
    residuals = np.load(FEATURES / 'residuals.npy', mmap_mode='r')
    valid = np.load(FEATURES / 'valid.npy', mmap_mode='r')
    counts = np.load(FEATURES / 'observed_hours.npy', mmap_mode='r')
    processed = np.load(FEATURES / 'processed_days.npy', mmap_mode='r')
    normalized = np.load(FEATURES / 'normalized.npy', mmap_mode='r')
    assert residuals.shape == normalized.shape == valid.shape == shape + (24,)
    assert residuals.dtype == normalized.dtype == np.float32 and valid.dtype == np.uint8
    assert counts.shape == shape and counts.dtype == np.uint8
    assert processed.shape == (len(dates),) and processed.dtype == np.uint8
    np.testing.assert_array_equal(processed, history.any(axis=1).astype(np.uint8))
    required = np.flatnonzero(processed)
    assert dates[required].min() >= pd.Timestamp('2015-01-01')
    assert dates[required].max() <= pd.Timestamp('2024-10-25')
    norm = json.loads((FEATURES / 'normalizer.json').read_text(encoding='utf-8'))
    mean32, std32 = np.float32(norm['mean']), np.float32(norm['std'])
    assert np.isfinite(mean32) and np.isfinite(std32) and std32 > 0
    old_hour = np.load(ROOT / 'data/monitor_confirmation_v1/hour_features.npy', mmap_mode='r')
    n_valid = 0
    sum_values = sum_square = 0.0
    normalized_values_checked = last_values_checked = 0
    for begin in range(0, len(dates), 8):
        end = min(begin + 8, len(dates))
        r = np.asarray(residuals[begin:end])
        v = np.asarray(valid[begin:end])
        assert np.isfinite(r).all() and ((v == 0) | (v == 1)).all()
        mask = v.astype(bool)
        assert (r[~mask] == 0).all()
        assert (np.asarray(counts[begin:end]) <= 24).all()
        p = np.asarray(processed[begin:end], dtype=bool)
        if p.any():
            np.testing.assert_array_equal(counts[begin:end][p], canonical_hours[begin:end][p, :, 0])
        if (~p).any():
            assert (counts[begin:end][~p] == 0).all() and (v[~p] == 0).all() and (r[~p] == 0).all()
        expected_count = np.where(np.isfinite(daily[begin:end, :, 0]), counts[begin:end], 0)
        np.testing.assert_array_equal(v.sum(axis=2), expected_count)
        expected = ((r - mean32) / std32).astype(np.float32)
        expected[~mask] = 0
        np.testing.assert_array_equal(normalized[begin:end], expected)
        normalized_values_checked += expected.size
        local_train = train_used[begin:end]
        values = r[local_train][mask[local_train]].astype(np.float64)
        n_valid += len(values)
        sum_values += float(values.sum(dtype=np.float64))
        sum_square += float(np.square(values).sum(dtype=np.float64))
        local_history = history[begin:end]
        if local_history.any():
            finite_hours = v[local_history].astype(bool)
            assert (finite_hours.sum(axis=1) >= 20).all()
            latest = np.max(np.where(finite_hours, np.arange(24), -1), axis=1)
            hours = old_hour[begin:end][local_history]
            assert np.isfinite(hours[:, [0, 4]]).all(), 'Required history not previously processed; cannot treat as missing'
            np.testing.assert_array_equal(23 - latest, hours[:, 4])
            last_residual = r[local_history][np.arange(len(latest)), latest]
            expected_last = (hours[:, 0] - daily[begin:end, :, 0][local_history]).astype(np.float32)
            np.testing.assert_array_equal(last_residual, expected_last)
            last_values_checked += len(latest)
    mean = sum_values / n_valid
    std = max(float(np.sqrt(max(sum_square / n_valid - mean * mean, 0))), 1e-6)
    assert n_valid == int(norm['valid_hour_count'])
    assert int(train_used.sum()) == int(norm['unique_training_station_days'])
    training_dates = dates[train_used.any(axis=1)]
    assert norm['first'] == str(training_dates.min().date())
    assert norm['last'] == str(training_dates.max().date())
    np.testing.assert_allclose([mean, std], [norm['mean'], norm['std']], rtol=1e-12, atol=1e-10)
    progress('Full-array normalization, masks/counts, TRAIN moments and historical last/age passed')
    manifest = pd.read_csv(DATA / 'source_manifest.csv')
    manifest['date'] = pd.to_datetime(manifest.date)
    assert manifest.date.is_unique
    selected_sources = manifest.set_index('date').loc[dates[required]].reset_index()
    assert selected_sources.status.eq('ok').all()
    processed_sources = pd.read_csv(FEATURES / 'source_records.csv')
    processed_sources['date'] = pd.to_datetime(processed_sources.date)
    assert processed_sources.date.is_unique
    np.testing.assert_array_equal(processed_sources.date.to_numpy(), dates[required].values)
    np.testing.assert_array_equal(processed_sources.date_index.to_numpy(), required)
    np.testing.assert_array_equal(processed_sources.source.to_numpy(), selected_sources.source.to_numpy())
    np.testing.assert_array_equal(processed_sources.sha256.to_numpy(), selected_sources.sha256.to_numpy())
    source_checks = []
    for number, row in enumerate(selected_sources.itertuples(index=False), 1):
        path = SOURCE / row.source
        assert path.name[-12:-4] == pd.Timestamp(row.date).strftime('%Y%m%d')
        digest = fingerprint(path)
        assert digest == row.sha256, f'Raw source changed: {row.source}'
        source_checks.append(dict(date=str(row.date.date()), source=row.source, bytes=path.stat().st_size,
                                  sha256=digest, source_status=row.status))
        if number % 500 == 0:
            progress(f'Independent raw source hashes {number}/{len(selected_sources)}')
    samples = sample_dates(processed, dates, manifest, counts, daily, history, sample_days)
    sample_checks = []
    for day in samples:
        entry = manifest.set_index('date').loc[dates[day]]
        source_codes, hours, qc = read_raw_hours((SOURCE / entry.source).read_bytes(), dates[day])
        station = codes.get_indexer(source_codes)
        assert (station >= 0).all()
        n = np.isfinite(hours).sum(axis=0).astype(np.uint8)
        recovered = np.full(len(source_codes), np.nan, dtype=np.float32)
        np.divide(np.nansum(hours, axis=0, dtype=np.float64), n, out=recovered, where=n >= 20)
        np.testing.assert_array_equal(recovered, daily[day, station, 0])
        np.testing.assert_array_equal(n, counts[day, station])
        mask = np.isfinite(hours.T) & np.isfinite(recovered[:, None])
        expected = (hours.T - recovered[:, None]).astype(np.float32)
        expected[~mask] = 0
        np.testing.assert_array_equal(valid[day, station], mask.astype(np.uint8))
        np.testing.assert_array_equal(residuals[day, station], expected)
        sample_checks.append(dict(date=str(dates[day].date()), source=entry.source,
                                  source_sha256=entry.sha256, source_stations=len(station),
                                  valid_daily_stations=int((n >= 20).sum()),
                                  observed_hours=int(n.sum()), daily_exact=True, residual_exact=True,
                                  mask_exact=True, **qc))
    rng = np.random.default_rng(20261011)
    sample_rows = []
    split_names = list(dict.fromkeys(cohort.split))
    per_split = max(1, window_count // len(split_names))
    for split in split_names:
        candidates = np.flatnonzero(cohort.split.eq(split).to_numpy())
        sample_rows.extend(rng.choice(candidates, size=min(per_split, len(candidates)), replace=False).tolist())
    if len(sample_rows) < window_count:
        remaining = np.setdiff1d(np.arange(len(cohort)), sample_rows)
        sample_rows.extend(rng.choice(remaining, size=window_count - len(sample_rows), replace=False).tolist())
    windows = []
    for row_number in sample_rows[:window_count]:
        row = cohort.iloc[row_number]
        day, station = int(row.target_date_index), int(row.station_index)
        days = day - np.arange(7, 0, -1)
        assert processed[days].all()
        np.testing.assert_array_equal(dates[days].values,
                                      pd.date_range(pd.Timestamp(row.target_date) - pd.Timedelta(days=7), periods=7).values)
        mask = valid[days, station].astype(bool)
        assert (mask.sum(axis=1) >= 20).all()
        expected = ((residuals[days, station] - mean32) / std32).astype(np.float32)
        expected[~mask] = 0
        np.testing.assert_array_equal(normalized[days, station], expected)
        windows.append(dict(row_index=row_number, split=row.split, station=str(row.station),
                            station_index=station, target_date=str(pd.Timestamp(row.target_date).date()),
                            first_history=str(dates[days[0]].date()), last_history=str(dates[days[-1]].date()),
                            minimum_valid_hours=int(mask.sum(axis=1).min()), target_or_future_hours_used=False,
                            normalized_window_exact=True))
    assert fingerprint(marker) == completion_digest, 'Completion marker changed during verification'
    if previous is not None:
        assert previous['raw_source_days_verified'] == len(source_checks)
        assert previous['normalized_values_checked'] == normalized_values_checked
        assert previous['unique_training_station_days'] == int(train_used.sum())
        assert previous['valid_training_hours'] == n_valid
        progress('READ-ONLY previously completed independent verification passed; no artifacts rewritten')
        return previous
    pd.DataFrame(source_checks).to_csv(FEATURES / 'verification_sources.csv', index=False)
    pd.DataFrame(sample_checks).to_csv(FEATURES / 'raw_sample_checks.csv', index=False)
    pd.DataFrame(windows).to_csv(FEATURES / 'window_checks.csv', index=False)
    result = dict(status='passed', started_at=started, completed_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                  source_sha256=fingerprint(__file__), completion_sha256=completion_digest,
                  protocol_lock_sha256=fingerprint(FEATURES / 'protocol_lock.json'),
                  canonical_daily_sha256=fingerprint(DATA / 'pollutant_daily.npy'),
                  canonical_hours_sha256=fingerprint(DATA / 'pollutant_daily_hours.npy'),
                  cohort_sha256=fingerprint(COHORT), output_hashes=output_hashes,
                  shape=list(residuals.shape), raw_source_days_verified=len(source_checks),
                  independent_csv_days=len(sample_checks), independent_source_station_days=sum(x['source_stations'] for x in sample_checks),
                  past_only_windows_checked=len(windows), normalized_values_checked=normalized_values_checked,
                  historical_last_and_age_station_days=last_values_checked,
                  unique_training_station_days=int(train_used.sum()), valid_training_hours=n_valid,
                  independently_recomputed_mean=mean, independently_recomputed_std=std,
                  all_array_normalization_exact=True, all_observed_counts_equal_canonical=True,
                  no_2025_concentrations_or_predictions=True,
                  reader='Independent csv.reader; sampled numeric source rows; does not import production parser',
                  sampling='Fixed RNG plus year/header duplication/20-hour eligibility/extreme historical concentration strata; no prediction errors',
                  limitations='Raw-hour independent reconstruction samples 50 days; full processed canonical hours/counts and normalization are checked for all dates',
                  verification_outputs={name: fingerprint(FEATURES / name) for name in
                                        ['verification_sources.csv', 'raw_sample_checks.csv', 'window_checks.csv']})
    (FEATURES / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    progress(f'INDEPENDENT HOURLY DATA VERIFICATION COMPLETE: {len(source_checks)} source days, {len(sample_checks)} raw days, {len(windows)} windows')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample-days', type=int, default=50)
    parser.add_argument('--windows', type=int, default=100)
    args = parser.parse_args()
    verify(args.sample_days, args.windows)


if __name__ == '__main__':
    main()
