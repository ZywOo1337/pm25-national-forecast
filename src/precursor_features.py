"""Source-locked paired PM10 and fixed past-only neighbor observations."""
import argparse
import gc
import hashlib
import json
import re
import shutil
import time
import numpy as np
import pandas as pd
from national_gan import ROOT,DATA,BASE,fingerprint,write_json,stamp
from national_preprocess import SOURCE,parse_source

OUTPUT=ROOT/'data/precursor_information_v1'
OLD=ROOT/'data/monitor_confirmation_v1'
PM_FEATURES=['last_pm10','last_pm10_age','late6_pm10_mean','late6_pm10_minus_mid6','paired_last_pm25_pm10_ratio','paired_last_age']
REG_FEATURES=['neighbor_daily_pm25_median','neighbor_daily_pm10_median','neighbor_last_pm25_median','neighbor_last_pm10_median','neighbor_last_pm25_above75_fraction','timely_pm25_neighbor_count']


def log(message):
    OUTPUT.mkdir(parents=True,exist_ok=True);line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def reference_hours(content,date):
    frame,codes,qc=parse_source(content);arrays=[]
    for variable in ['PM2.5','PM10']:
        good=frame.date.eq(int(date.strftime('%Y%m%d')))&frame.hour.between(0,23)&frame.hour.mod(1).eq(0)&frame['type'].eq(variable)
        part=frame.loc[good,['hour']+codes];a=part[codes].to_numpy(dtype='float32')
        a[(~np.isfinite(a))|(a<0)]=np.nan
        f=pd.DataFrame(a,index=part.hour.to_numpy(),columns=codes)
        if f.index.duplicated().any():
            g=f.groupby(level=0);f=g.first().mask(g.nunique().gt(1))
        arrays.append(f.reindex(range(24)).to_numpy(dtype='float32'))
    return codes,np.stack(arrays,axis=0),dict(parser='reference',**qc)


def fast_hours(content,date):
    lines=content.splitlines();header=lines[0].decode('utf-8-sig').split(',')
    if header[:3]!=['date','hour','type'] or any(not re.fullmatch(r'\d+[A-Z]',x) for x in header[3:]):raise ValueError('Invalid source header')
    codes=header[3:]
    if len(codes)!=len(set(codes)):return reference_hours(content,date)
    a=np.full((2,24,len(codes)),np.nan,dtype='float32');seen=np.zeros_like(a,dtype=bool);bad=np.zeros_like(seen)
    expected=int(date.strftime('%Y%m%d'));invalid=0;duplicates=0
    try:
        for line in lines[1:]:
            parts=line.split(b',',3)
            if len(parts)<4 or parts[2] not in [b'PM2.5',b'PM10']:continue
            day=float(parts[0]);hour=float(parts[1])
            if day!=expected or not np.isfinite(hour) or hour<0 or hour>23 or hour%1:invalid+=1;continue
            row=parts[3].strip();row=re.sub(rb'(?<=,)(?=,|$)',b'nan',row)
            if row.startswith(b','):row=b'nan'+row
            if not row:row=b'nan'
            # Reject unsupported text before fromstring, which can otherwise silently stop.
            tokens=row.split(b',')
            if len(tokens)!=len(codes):raise ValueError('Wrong column count')
            values=np.asarray([float(t) for t in tokens],dtype='float32')
            values[(~np.isfinite(values))|(values<0)]=np.nan
            v=0 if parts[2]==b'PM2.5' else 1;h=int(hour);valid=np.isfinite(values)
            duplicate=seen[v,h].any();duplicates+=int(duplicate)
            conflict=seen[v,h]&valid&(a[v,h]!=values);bad[v,h]|=conflict
            fill=~seen[v,h]&valid&~bad[v,h];a[v,h,fill]=values[fill]
            seen[v,h]|=valid;a[v,h,bad[v,h]]=np.nan
    except (ValueError,OverflowError):return reference_hours(content,date)
    return codes,a,dict(parser='fast',invalid_keys=invalid,duplicate_rows=duplicates,conflicting_values=int(bad.sum()))


def daily(values):
    count=np.isfinite(values).sum(0);mean=np.full(values.shape[1],np.nan,dtype='float32')
    np.divide(np.nansum(values,axis=0,dtype='float64'),count,out=mean,where=count>=20)
    return mean,count


def summaries(a):
    pm25,pm10=a;valid=np.isfinite(pm10);n=pm10.shape[1]
    last=np.max(np.where(valid,np.arange(24)[:,None],-1),axis=0);known=last>=0
    value=np.full(n,np.nan,dtype='float32');value[known]=pm10[last[known],np.flatnonzero(known)]
    age=np.where(known,23-last,np.nan).astype('float32')
    def window(start,end):
        block=pm10[start:end];count=np.isfinite(block).sum(0);mean=np.full(n,np.nan,dtype='float32')
        np.divide(np.nansum(block,axis=0,dtype='float64'),count,out=mean,where=count>=4)
        return mean
    late=window(18,24);mid=window(12,18)
    paired=np.isfinite(pm25)&np.isfinite(pm10)&(pm10>0)
    pair_last=np.max(np.where(paired,np.arange(24)[:,None],-1),axis=0);use=pair_last>=0
    ratio=np.full(n,np.nan,dtype='float32');positions=np.flatnonzero(use)
    ratio[use]=pm25[pair_last[use],positions]/pm10[pair_last[use],positions]
    pair_age=np.where(use,23-pair_last,np.nan).astype('float32')
    return np.stack([value,age,late,late-mid,ratio,pair_age],axis=1)


def neighbor_indices(catalog):
    lat=np.deg2rad(catalog.lat.to_numpy(dtype='float64'));lon=np.deg2rad(catalog.lon.to_numpy(dtype='float64'));n=len(lat)
    validgeo=np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=np.pi/2)&(abs(lon)<=np.pi)
    if 'coordinate_valid' in catalog:validgeo&=catalog.coordinate_valid.to_numpy(dtype=bool)
    result=np.full((n,8),-1,dtype='int64');distances=np.full((n,8),np.nan,dtype='float32')
    for i in range(n):
        if not validgeo[i]:continue
        a=np.sin((lat-lat[i])/2)**2+np.cos(lat)*np.cos(lat[i])*np.sin((lon-lon[i])/2)**2
        distance=6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)));distance[i]=np.inf
        eligible=np.flatnonzero(validgeo&np.isfinite(distance)&(distance<=100));order=np.lexsort((eligible,distance[eligible]));ids=eligible[order][:8]
        result[i,:len(ids)]=ids;distances[i,:len(ids)]=distance[ids]
    assert not ((result==np.arange(n)[:,None])&(result>=0)).any()
    return result,distances


def regional_day(raw_day,pm25_hour,pm10_hour,neighbors):
    indices=np.maximum(neighbors,0);exists=neighbors>=0
    def collect(values,valid=None):
        gathered=values[indices].copy();allowed=exists&np.isfinite(gathered)
        if valid is not None:allowed&=valid[indices]
        gathered[~allowed]=np.nan;counts=allowed.sum(1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(gathered,axis=1)
        median[counts<2]=np.nan;return median,counts,gathered
    p25,n25,_=collect(raw_day[:,0]);p10,_,_=collect(raw_day[:,1])
    timely25=np.isfinite(pm25_hour[:,4])&(pm25_hour[:,4]<=4)
    timely10=np.isfinite(pm10_hour[:,1])&(pm10_hour[:,1]<=4)
    last25,n,last=collect(pm25_hour[:,0],timely25);last10,_,_=collect(pm10_hour[:,0],timely10)
    fraction=np.full(len(n),np.nan,dtype='float32');np.divide((last>75).sum(1),n,out=fraction,where=n>=2)
    return np.stack([p25,p10,last25,last10,fraction,n.astype('float32')],axis=1).astype('float32')


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    sources=['src/precursor_features.py','src/national_preprocess.py','PRECURSOR_INFORMATION_PROTOCOL.md']
    lock=dict(pm_features=PM_FEATURES,regional_features=REG_FEATURES,neighbor_radius_km=100,neighbor_maximum=8,
        minimum_neighbors=2,timely_age_hours=4,sources={p:fingerprint(ROOT/p) for p in sources},
        old_cohort_sha256=fingerprint(OLD/'cohort.parquet'),old_pm25_hour_sha256=fingerprint(OLD/'hour_features.npy'),
        air_sha256=fingerprint(DATA/'pollutant_daily.npy'),manifest_sha256=fingerprint(DATA/'source_manifest.csv'),
        catalog_sha256=fingerprint(DATA/'tensor_stations.csv'),dates_sha256=fingerprint(DATA/'tensor_dates.parquet'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    cohort=pd.read_parquet(OLD/'cohort.parquet');cohort.loc[cohort.split.eq('confirmation'),'split']='development_2024'
    path=OUTPUT/'cohort.parquet'
    if path.exists():pd.testing.assert_frame_equal(cohort,pd.read_parquet(path))
    else:cohort.to_parquet(path,index=False)
    days=np.zeros(np.load(DATA/'pollutant_daily.npy',mmap_mode='r').shape[0],bool)
    for lag in range(1,8):days[cohort.target_date_index.to_numpy()-lag]=True
    return cohort,np.flatnonzero(days)


def extract(cohort,needed):
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    catalog=pd.read_csv(DATA/'tensor_stations.csv');codes=pd.Index(catalog.station)
    manifest=pd.read_csv(DATA/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date);manifest=manifest.set_index('date')
    for year in np.unique(dates[needed].year):
        positions=np.flatnonzero(dates.year==year);required=needed[dates[needed].year==year]
        dest=OUTPUT/f'pm10_{year}.npy';marker=OUTPUT/f'year_{year}.json'
        if marker.exists():assert fingerprint(dest)==json.loads(marker.read_text(encoding='utf-8'))['sha256'];continue
        temp=OUTPUT/f'pm10_{year}.partial.npy';tensor=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(len(positions),len(codes),6));tensor[:]=np.nan
        records=[];reference_checks=[];sample=set(required[np.linspace(0,len(required)-1,min(5,len(required)),dtype=int)])
        for number,day in enumerate(required,1):
            date=dates[day];entry=manifest.loc[date];assert entry.status=='ok'
            content=(SOURCE/entry.source).read_bytes();assert hashlib.sha256(content).hexdigest()==entry.sha256
            stations,a,qc=fast_hours(content,date);s=codes.get_indexer(stations);assert (s>=0).all()
            for v in range(2):np.testing.assert_array_equal(daily(a[v])[0],raw[day,s,v])
            if day in sample:
                r_codes,reference,_=reference_hours(content,date);assert r_codes==stations
                np.testing.assert_array_equal(a,reference);reference_checks.append(dict(date=str(date.date()),source=entry.source))
            tensor[day-positions[0],s]=summaries(a)
            records.append(dict(date=str(date.date()),source=entry.source,sha256=entry.sha256,**qc))
            if number%100==0:log(f'PM10 year={year} {number}/{len(required)} sources, both daily pollutant replays passed')
        tensor.flush();del tensor;temp.replace(dest)
        pd.DataFrame(records).to_csv(OUTPUT/f'sources_{year}.csv',index=False)
        write_json(marker,dict(status='complete',year=int(year),source_days=len(required),sha256=fingerprint(dest),fast_vs_reference_checks=reference_checks))
        log(f'PM10 year={year} complete')
    final=OUTPUT/'pm10_features.npy'
    if not final.exists():
        temp=OUTPUT/'pm10_features.partial.npy';tensor=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=raw.shape[:2]+(6,));tensor[:]=np.nan
        for year in np.unique(dates[needed].year):tensor[dates.year==year]=np.load(OUTPUT/f'pm10_{year}.npy',mmap_mode='r')
        tensor.flush();del tensor;temp.replace(final)
    pm10=np.load(final,mmap_mode='r');pm25=np.load(OLD/'hour_features.npy',mmap_mode='r');neighbors,distance=neighbor_indices(catalog)
    np.save(OUTPUT/'neighbor_indices.npy',neighbors);np.save(OUTPUT/'neighbor_distances_km.npy',distance)
    region=OUTPUT/'regional_features.npy'
    if not region.exists():
        temp=OUTPUT/'regional_features.partial.npy';tensor=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=raw.shape[:2]+(6,));tensor[:]=np.nan
        for day in needed:tensor[day]=regional_day(raw[day],pm25[day],pm10[day],neighbors)
        tensor.flush();del tensor;temp.replace(region)
    all_records=pd.concat([pd.read_csv(OUTPUT/f'sources_{y}.csv') for y in np.unique(dates[needed].year)],ignore_index=True)
    all_records.to_csv(OUTPUT/'source_checks.csv',index=False)
    write_json(OUTPUT/'completion.json',dict(status='complete',needed_days=len(needed),shape=list(raw.shape[:2])+[6],
        pm10_sha256=fingerprint(final),regional_sha256=fingerprint(region),cohort_sha256=fingerprint(OUTPUT/'cohort.parquet'),
        neighbor_sha256=fingerprint(OUTPUT/'neighbor_indices.npy'),both_daily_pollutants_recovered=True,
        old_pm25_hour_preserved=True,meteorology_not_used=True))
    log('PRECURSOR FEATURES COMPLETE')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','all'],default='all');args=parser.parse_args()
    cohort,needed=prepare()
    if args.stage=='all':extract(cohort,needed)


if __name__=='__main__':main()
