"""Independent checks of saved outputs against original values and causal dates."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
from preprocess_raw import OUT, SOURCE, MET, SAFE_MET

def main():
    mapping = pd.read_csv(OUT/'station_grid_mapping.csv')
    features = pd.read_parquet(OUT/'station_daily_provisional.parquet')
    samples = pd.read_parquet(OUT/'next_day_sample_index.parquet')
    assert not features.duplicated(['station','date']).any()
    assert not samples.duplicated(['station','target_date']).any()
    assert (samples.history_end < samples.target_date).all()
    assert ((samples.target_date-samples.history_start).dt.days == 7).all()
    assert samples.loc[samples.eligible_with_met_provisional, 'label_pm25'].notna().all()
    assert 'SSR' not in SAFE_MET and 'TP' not in SAFE_MET
    lookup = features.set_index(['station','date'])
    checked = 0
    for row in samples.loc[samples.eligible_with_met_provisional].sample(200,random_state=2026).itertuples():
        history = lookup.loc[(row.station,slice(row.history_start,row.history_end)),:]
        assert len(history)==7 and history['PM2.5'].notna().all()
        assert history[SAFE_MET].notna().all().all()
        assert row.label_pm25 == lookup.loc[(row.station,row.target_date),'PM2.5']
        checked += 1
    # Check PM2.5 directly against nationwide CSV, independent from daily aggregation implementation.
    checked_labels = 0
    for row in features.loc[features['PM2.5'].notna()].sample(30,random_state=42).itertuples():
        path = SOURCE / f'空气质量站点数据/站点{row.date.year}/china_sites_{row.date:%Y%m%d}.csv'
        raw = pd.read_csv(path,usecols=['date','hour','type',row.station])
        raw = raw.loc[raw['type'].eq('PM2.5') & raw.date.eq(int(row.date.strftime('%Y%m%d')))]
        assert raw.hour.is_unique
        values = pd.to_numeric(raw[row.station],errors='coerce')
        values = values.where(values.ge(0) & np.isfinite(values))
        actual = lookup.loc[(row.station,row.date),'PM2.5']
        assert values.count()>=20 and np.isclose(actual,values.mean(),rtol=1e-6)
        checked_labels += 1
    checked_met = 0
    with h5py.File(SOURCE/'ERA5-origin_2015-2024_3.mat','r') as source:
        for variable in MET:
            extracted = pd.read_parquet(OUT/f'era_{variable}.parquet').set_index(['time_local','grid_id'])
            for i in [0,1000,source[variable].shape[0]-1]:
                grid = mapping.drop_duplicates('grid_id').iloc[i%6]
                timestamp = pd.Timestamp('2015-01-01 08:00')+pd.Timedelta(hours=3*i)
                original = source[variable][i,int(grid.lat_index),int(grid.lon_index)]
                assert np.isclose(extracted.loc[(timestamp,grid.grid_id),variable],original,equal_nan=True)
                checked_met += 1
    report = {'status':'passed', 'independent_raw_daily_labels_checked':checked_labels,'direct_hdf5_values_checked':checked_met,'causal_seven_day_windows_checked':checked,'unique_keys_and_missing_target_checks':'passed','limits':'Checks confirm extraction consistency, not external source units or MATLAB time-array associations.'}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    coverage = pd.read_csv(OUT/'air_coverage.csv')
    coverage['coverage_pct'] = coverage.valid_pm25_days/coverage.days*100
    matrix = coverage.pivot(index='station',columns='year',values='coverage_pct')
    fig, ax = plt.subplots(figsize=(11,9))
    im = ax.imshow(matrix.to_numpy(),vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(len(matrix.columns)),matrix.columns)
    city_names = {'长沙':'Changsha','株洲':'Zhuzhou','湘潭':'Xiangtan'}
    cities = mapping.set_index('station').city.to_dict()
    ax.set_yticks(range(len(matrix)),[f'{s} ({city_names[cities[s]]})' for s in matrix.index])
    ax.set_title('Observed daily PM2.5 coverage (>=20 valid hours/day)')
    ax.set_xlabel('Year; 2014/2024 coverage denominator is within supplied date range')
    fig.colorbar(im,ax=ax,label='Valid days / calendar days (%)')
    fig.tight_layout()
    fig.savefig(OUT/'station_coverage.png',dpi=160)
    plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)

if __name__ == '__main__': main()
