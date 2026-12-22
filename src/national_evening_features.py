"""Source-locked PM2.5 hourly summaries aligned to the existing daily station/date axes."""
import json
import hashlib
import io
from pathlib import Path
import numpy as np
import pandas as pd
from national_preprocess import ROOT, SOURCE, parse_source
from national_gan import DATA, BASE, fingerprint, write_json, stamp

OUTPUT=ROOT/'data/national_evening_v1'
FEATURES=['last_pm25','late6_mean','late6_minus_daily','late6_minus_mid6','last_age_hours','late6_valid_hours']


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def from_hours(values):
    """24 x stations, with source validity already cleaned; no next-day inputs."""
    values=np.asarray(values,dtype='float32').copy()
    assert values.ndim==2 and values.shape[0]==24
    values[(~np.isfinite(values))|(values<0)]=np.nan
    valid=np.isfinite(values);count=valid.sum(0)
    daily=np.full(values.shape[1],np.nan,dtype='float32')
    np.divide(np.nansum(values,axis=0,dtype='float64'),count,out=daily,where=count>=20)
    last=np.max(np.where(valid,np.arange(24)[:,None],-1),axis=0)
    last_pm=np.full_like(daily,np.nan);known=last>=0
    last_pm[known]=values[last[known],np.flatnonzero(known)]
    age=np.where(known,23-last,np.nan).astype('float32')
    def window(a,b):
        block=values[a:b];n=np.isfinite(block).sum(0);mean=np.full_like(daily,np.nan)
        np.divide(np.nansum(block,axis=0,dtype='float64'),n,out=mean,where=n>=4)
        return mean,n
    late,nlate=window(18,24);mid,_=window(12,18)
    features=np.stack([last_pm,late,late-daily,late-mid,age,nlate.astype('float32')],axis=1)
    return features,daily,count


def extract_frame(frame,stations,date):
    d=pd.to_numeric(frame.date,errors='coerce');h=pd.to_numeric(frame.hour,errors='coerce')
    good=d.eq(int(date.strftime('%Y%m%d')))&h.between(0,23)&h.mod(1).eq(0)&frame['type'].eq('PM2.5')
    part=frame.loc[good,['hour']+stations]
    array=part[stations].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='float32')
    array[(~np.isfinite(array))|(array<0)]=np.nan
    values=pd.DataFrame(array,index=part.hour.to_numpy(),columns=stations)
    conflicts=0
    if values.index.duplicated().any():
        grouped=values.groupby(level=0);bad=grouped.nunique().gt(1);conflicts=int(bad.sum().sum())
        values=grouped.first().mask(bad)
    values=values.reindex(range(24))
    features,daily,count=from_hours(values.to_numpy(dtype='float32'))
    return features,daily,count,dict(invalid_pm25_keys=int((frame['type'].eq('PM2.5')&~good).sum()),duplicate_hour_conflicts=conflicts)


def pm_only(content):
    lines=content.splitlines()
    return b'\n'.join([lines[0]]+[line for line in lines[1:] if len(parts:=line.split(b',',3))>=3 and parts[2]==b'PM2.5'])


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    sources=['src/national_evening_features.py','src/national_preprocess.py','EVENING_INFORMATION_PROTOCOL.md']
    locked=dict(features=FEATURES,sources={p:fingerprint(ROOT/p) for p in sources},
        manifest_sha256=fingerprint(DATA/'source_manifest.csv'),dates_sha256=fingerprint(DATA/'tensor_dates.parquet'),
        stations_sha256=fingerprint(DATA/'tensor_stations.csv'),daily_tensor_sha256=fingerprint(DATA/'pollutant_daily.npy'),
        cohort_sha256=fingerprint(BASE/'cohort.parquet'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==locked,'Source/protocol changed: new data version needed'
    else:
        write_json(path,locked)
        import shutil
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    catalog=pd.read_csv(DATA/'tensor_stations.csv');codes=pd.Index(catalog.station)
    np.testing.assert_array_equal(catalog.station_index,np.arange(len(catalog)))
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    index=pd.read_parquet(BASE/'cohort.parquet',columns=['target_date_index','station_index'])
    used=np.zeros(raw.shape[:2],dtype=bool)
    for lag in range(1,8):used[index.target_date_index.to_numpy()-lag,index.station_index.to_numpy()]=True
    needed=np.flatnonzero(used.any(axis=1));years=np.unique(dates[needed].year)
    manifest=pd.read_csv(DATA/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date)
    manifest=manifest.set_index('date');all_records=[]
    for year in years:
        year=int(year);positions=np.flatnonzero(dates.year==year)
        required=needed[dates[needed].year==year]
        dest=OUTPUT/f'features_{year}.npy';marker=OUTPUT/f'year_{year}.json';records_path=OUTPUT/f'sources_{year}.csv'
        if marker.exists():
            info=json.loads(marker.read_text(encoding='utf-8'));assert info['status']=='complete'
            assert fingerprint(dest)==info['tensor_sha256']
            records=pd.read_csv(records_path)
            for r in records.itertuples(index=False):assert fingerprint(SOURCE/r.source)==r.sha256
            all_records.extend(records.to_dict('records'));log(f'Kept verified hourly year={year}, days={len(records)}');continue
        temporary=OUTPUT/f'features_{year}.partial.npy'
        tensor=np.lib.format.open_memmap(temporary,mode='w+',dtype='float32',shape=(len(positions),len(codes),6));tensor[:]=np.nan
        records=[];checked_station_days=0
        for n,day in enumerate(required,1):
            date=dates[day];entry=manifest.loc[date];assert entry.status=='ok'
            content=(SOURCE/entry.source).read_bytes();digest=hashlib.sha256(content).hexdigest();assert digest==entry.sha256
            frame,stations,column_qc=parse_source(pm_only(content))
            features,daily,count,qc=extract_frame(frame,stations,date)
            columns=codes.get_indexer(stations);assert (columns>=0).all()
            expected=np.asarray(raw[day,columns,0])
            np.testing.assert_array_equal(daily,expected)
            tensor[day-positions[0],columns]=features
            assert np.isfinite(daily[used[day,columns]]).all()
            checked_station_days+=len(columns)
            records.append(dict(source=entry.source,date=str(date.date()),sha256=digest,
                station_columns=len(columns),pm25_valid_daily=int((count>=20).sum()),**column_qc,**qc))
            if n%100==0:log(f'Hourly year={year}: {n}/{len(required)} source days, source/daily recovery passed')
        tensor.flush();del tensor;temporary.replace(dest)
        pd.DataFrame(records).to_csv(records_path,index=False)
        write_json(marker,dict(status='complete',year=year,days=len(required),checked_station_days=checked_station_days,
            tensor_sha256=fingerprint(dest)))
        all_records.extend(records);log(f'Hourly year={year} COMPLETE, days={len(required)}')
    final=OUTPUT/'hour_features.npy'
    if not final.exists():
        temporary=OUTPUT/'hour_features.partial.npy'
        tensor=np.lib.format.open_memmap(temporary,mode='w+',dtype='float32',shape=raw.shape[:2]+(6,));tensor[:]=np.nan
        for year in years:
            positions=np.flatnonzero(dates.year==year);tensor[positions]=np.load(OUTPUT/f'features_{year}.npy',mmap_mode='r')
        tensor.flush();del tensor;temporary.replace(final)
    else:
        check=np.load(final,mmap_mode='r')
        for year in years:np.testing.assert_array_equal(check[dates.year==year],np.load(OUTPUT/f'features_{year}.npy',mmap_mode='r'))
    pd.DataFrame(all_records).to_csv(OUTPUT/'source_manifest.csv',index=False)
    features=np.load(final,mmap_mode='r')
    used_values=features[used]
    assert np.isfinite(used_values[:,0]).all() and np.isfinite(used_values[:,4:]).all()
    assert ((used_values[:,4]>=0)&(used_values[:,4]<=4)).all()
    write_json(OUTPUT/'metadata.json',dict(status='complete',shape=list(features.shape),columns=FEATURES,
        source_days=len(all_records),required_history_station_days=int(used.sum()),
        required_history_missing_fraction={name:float(np.mean(~np.isfinite(used_values[:,i]))) for i,name in enumerate(FEATURES)},
        all_processed_daily_values_recovered=True,feature_sha256=fingerprint(final),
        temporal_guard='Every summary is within its own date hours0-23; model gathers only target days minus7..1',
        cohort='Unchanged; no complete-evening row filtering',clock='CSV date/hour as provided; publication delay unverified'))
    log('ALL HOURLY FEATURES COMPLETE')


if __name__=='__main__':main()
