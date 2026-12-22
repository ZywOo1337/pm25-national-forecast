"""National disk-backed daily tensor and causal sample indices; no fitted transforms."""
import json
import numpy as np
import pandas as pd
from national_preprocess import OUT,AIR,log

def main():
    inventory=pd.read_csv(OUT/'national_station_inventory.csv')
    inventory=inventory.sort_values('station').reset_index(drop=True)
    manifest=pd.read_csv(OUT/'source_manifest.csv')
    dates=pd.date_range(pd.to_datetime(manifest.date).min(),pd.to_datetime(manifest.date).max())
    codes=pd.Index(inventory.station)
    shape=(len(dates),len(codes),len(AIR))
    log(f'Building daily tensor {shape}, {np.prod(shape)*4/1e6:.1f} MB float32')
    values=np.lib.format.open_memmap(OUT/'pollutant_daily.npy',mode='w+',dtype='float32',shape=shape); values[:]=np.nan
    counts=np.lib.format.open_memmap(OUT/'pollutant_daily_hours.npy',mode='w+',dtype='uint8',shape=shape); counts[:]=0
    for path in sorted(OUT.glob('air_daily_*.parquet')):
        f=pd.read_parquet(path); di=dates.get_indexer(f.date); si=codes.get_indexer(f.station)
        assert (di>=0).all() and (si>=0).all()
        values[di,si]=f[AIR].to_numpy(dtype='float32')
        counts[di,si]=f[[v+'_hours' for v in AIR]].to_numpy(dtype='uint8')
    values.flush(); counts.flush()
    pd.DataFrame({'date_index':np.arange(len(dates)),'date':dates}).to_parquet(OUT/'tensor_dates.parquet',index=False)
    inventory.insert(0,'station_index',np.arange(len(inventory)))
    inventory.to_csv(OUT/'tensor_stations.csv',index=False,encoding='utf-8-sig')
    observed=np.isfinite(values[:,:,0])
    cumulative=np.concatenate([np.zeros((1,len(codes)),dtype='int32'),np.cumsum(observed,axis=0,dtype='int32')])
    history=np.zeros(observed.shape,dtype='int8')
    history[7:]=(cumulative[7:len(dates)]-cumulative[:len(dates)-7]).astype('int8')
    eligible=observed& (history==7)
    rows=[]
    for year in range(2015,2024):
        positions=np.flatnonzero(dates.year==year)
        day,station=np.nonzero(eligible[positions]); day=positions[day]
        split='train' if year<=2021 else ('validation' if year==2022 else 'development_test')
        samples=pd.DataFrame({'target_date':dates[day],'target_date_index':day,'station_index':station,'station':codes.to_numpy()[station],
             'label_pm25':values[day,station,0],'history_start_date_index':day-7,'history_end_date_index':day-1,
             'train_eligible_70':inventory.train_eligible_70.to_numpy()[station],'coordinate_valid':inventory.coordinate_valid.to_numpy()[station],'split':split})
        samples.to_parquet(OUT/f'sample_index_{year}.parquet',index=False)
        selected=samples.train_eligible_70
        rows.append({'year':year,'split':split,'all_codes_eligible_samples':len(samples),'main_cohort_samples':int(selected.sum()),'main_cohort_stations':int(samples.loc[selected,'station'].nunique()),'main_cohort_geolocated_samples':int((selected&samples.coordinate_valid).sum()),'main_cohort_high_labels':int((selected&samples.label_pm25.gt(75)).sum())})
        if len(samples):
            # Check exact calendar ancestry for a deterministic sample of retained examples.
            for r in samples.sample(min(20,len(samples)),random_state=42).itertuples():
                assert np.isfinite(values[r.target_date_index-7:r.target_date_index,r.station_index,0]).all()
                assert dates[r.history_end_date_index] < r.target_date
        log(f'{year}: {len(samples):,} strict-history samples; main cohort {selected.sum():,}')
    pd.DataFrame(rows).to_csv(OUT/'national_sample_counts.csv',index=False)
    metadata={'status':'complete','shape':list(shape),'columns':AIR,'date_first':str(dates[0]),'date_last':str(dates[-1]),
        'target':'next-day observed daily PM2.5, >=20 valid hours; previous seven complete PM2.5 days',
        'main_cohort':'train_coverage >=0.70 during 2015-2021, determined from training period only',
        'all_codes_retained':'every source station code is represented; non-main-cohort examples retained with a flag',
        'splits':'train 2015-2021, validation2022, development_test2023; not entirely pristine holdout',
        'weather':'separate era_catalog arrays; coordinates missing for some stations; not silently joined',
        'preprocessing':'no imputation, standardization, generated labels or peak clipping'}
    (OUT/'tensor_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__': main()
