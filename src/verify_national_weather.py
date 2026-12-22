"""Independent calendar-window and regional-overlap checks for nationwide tensors."""
import json
import numpy as np
import pandas as pd
from national_preprocess import ROOT, OUT

def main():
    weather = np.load(OUT/'weather_daily_provisional.npy', mmap_mode='r')
    mapping = np.load(OUT/'station_to_weather_grid.npy')
    dates = pd.DatetimeIndex(pd.read_parquet(OUT/'tensor_dates.parquet').date)
    stations = pd.Index(pd.read_csv(OUT/'tensor_stations.csv').station)
    meta = json.loads((OUT/'weather_tensor_metadata.json').read_text(encoding='utf-8'))
    checked = 0
    for year in range(2015, 2024):
        f = pd.read_parquet(OUT/f'sample_index_{year}_with_met.parquet')
        assert not f.loc[f.weather_grid_index.lt(0), 'weather_history_complete_provisional'].any()
        for row in f.sample(min(100, len(f)), random_state=year).itertuples():
            target = pd.Timestamp(row.target_date)
            previous = pd.date_range(target-pd.Timedelta(days=7), periods=7)
            di = dates.get_indexer(previous)
            assert (di >= 0).all() and previous.max() < target
            gi = mapping[row.station_index]
            expected = gi >= 0 and np.isfinite(weather[di, gi]).all()
            assert bool(expected) == row.weather_history_complete_provisional
            checked += 1
    regional = pd.read_parquet(ROOT/'data/stations_v1/station_daily_provisional.parquet')
    di = dates.get_indexer(regional.date)
    si = stations.get_indexer(regional.station)
    assert (di >= 0).all() and (si >= 0).all()
    gi = mapping[si]
    assert (gi >= 0).all()
    for k, variable in enumerate(meta['columns']):
        np.testing.assert_allclose(weather[di, gi, k], regional[variable], rtol=2e-6, atol=1e-5, equal_nan=True)
    metrics = pd.read_csv(ROOT/'results/national_baseline_v1/metrics.csv')
    for row in metrics.itertuples():
        predictions = pd.read_parquet(ROOT/f'results/national_baseline_v1/{row.method}_{row.year}.parquet')
        error = predictions.prediction.to_numpy()-predictions.y.to_numpy()
        assert len(error) == row.n
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), row.RMSE, rtol=1e-10)
    result = {'status':'passed', 'independent_calendar_window_checks':checked,
              'regional_overlap_station_days':len(regional), 'weather_variables_compared':len(meta['columns']),
              'baseline_metric_rechecks':len(metrics),
              'limitation':'Consistency checks do not resolve source timestamp association or physical units.'}
    (OUT/'weather_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
