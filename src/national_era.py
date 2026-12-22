"""Bounded-memory ERA5 extraction for every valid grid in supplied national catalog."""
from pathlib import Path
import json
import time
import h5py
import numpy as np
import pandas as pd
from national_preprocess import ROOT,SOURCE,OUT

VARIABLES=['BLH','RH','SLP','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850']
METOUT=OUT/'era_catalog'

def log(message):
    line=time.strftime('%Y-%m-%d %H:%M:%S')+' '+message
    print(line,flush=True)
    with (METOUT/'progress.log').open('a',encoding='utf-8') as f: f.write(line+'\n')

def main():
    METOUT.mkdir(parents=True,exist_ok=True)
    catalog=pd.read_excel(SOURCE/'空气质量站点数据/China_airlocation.xls')
    source=SOURCE/'ERA5-origin_2015-2024_3.mat'
    with h5py.File(source,'r') as h:
        lat=h['lat'][...].ravel(); lon=h['lon'][...].ravel()
        catalog=catalog.loc[catalog.lat.between(lat.min(),lat.max())&catalog.lon.between(lon.min(),lon.max())].copy()
        catalog['lat_index']=[int(np.argmin(abs(lat-v))) for v in catalog.lat]
        catalog['lon_index']=[int(np.argmin(abs(lon-v))) for v in catalog.lon]
        catalog['grid_id']=['g_%03d_%03d'%(i,j) for i,j in zip(catalog.lat_index,catalog.lon_index)]
        grids=catalog[['grid_id','lat_index','lon_index']].drop_duplicates().sort_values('grid_id').reset_index(drop=True)
        grids['grid_lat']=lat[grids.lat_index]; grids['grid_lon']=lon[grids.lon_index]
        grids.to_csv(METOUT/'grid_columns.csv',index=False)
        fingerprint={'source_bytes':source.stat().st_size,'source_mtime_ns':source.stat().st_mtime_ns,'grid_ids':grids.grid_id.tolist()}
        fpath=METOUT/'source_fingerprint.json'
        if fpath.exists() and json.loads(fpath.read_text())!=fingerprint: raise ValueError('Source/grid changed; use a new output version')
        fpath.write_text(json.dumps(fingerprint),encoding='utf-8')
        ri=grids.lat_index.to_numpy(); ci=grids.lon_index.to_numpy()
        axes={26296:h['#refs#/j'][...].ravel(),27024:h['#refs#/l'][...].ravel()}
        for n,axis in axes.items():
            assert np.all(np.diff(axis)==10800000)
            t=pd.to_datetime(axis,unit='ms',utc=True).tz_convert('Asia/Shanghai').tz_localize(None)
            pd.DataFrame({'time_local':t}).to_parquet(METOUT/f'time_{n}.parquet',index=False)
        metadata={'status':'running','catalog_grid_cells':len(grids),'variables':{},'time_status':'provisional Unix-millisecond decoding, converted UTC to Asia/Shanghai; variable-axis association inferred by length','units':'unconverted source values; SSR/TP excluded','coverage':'all valid grids in provided national catalog; not all station codes have catalog coordinates'}
        log(f'Extracting {len(grids)} unique national catalog grids')
        for variable in VARIABLES:
            d=h[variable]; n=d.shape[0]; dest=METOUT/f'{variable}.npy'
            if not dest.exists():
                temporary=METOUT/f'{variable}.partial.npy'
                matrix=np.lib.format.open_memmap(temporary,mode='w+',dtype='float32',shape=(n,len(grids)))
                for start in range(0,n,128):
                    stop=min(start+128,n)
                    block=d[start:stop,ri.min():ri.max()+1,ci.min():ci.max()+1]
                    matrix[start:stop]=block[:,ri-ri.min(),ci-ci.min()]
                    if start%8192==0: log(f'{variable}: {start}/{n}')
                matrix.flush(); del matrix
                temporary.replace(dest)
            matrix=np.load(dest,mmap_mode='r')
            assert matrix.shape==(n,len(grids))
            dates=pd.read_parquet(METOUT/f'time_{n}.parquet').time_local.dt.floor('D')
            unique,inverse=np.unique(dates.to_numpy(),return_inverse=True)
            means=np.full((len(unique),len(grids)),np.nan,dtype='float32')
            counts=np.zeros((len(unique),len(grids)),dtype='int8')
            for day in range(len(unique)):
                block=np.asarray(matrix[inverse==day]); finite=np.isfinite(block)
                count=finite.sum(axis=0); counts[day]=count
                np.divide(np.where(finite,block,0).sum(axis=0,dtype='float64'),count,out=means[day],where=count==8)
            np.save(METOUT/f'{variable}_daily.npy',means)
            np.save(METOUT/f'{variable}_daily_steps.npy',counts)
            pd.DataFrame({'date':unique}).to_parquet(METOUT/f'dates_{n}.parquet',index=False)
            metadata['variables'][variable]={'shape':list(matrix.shape),'first_date':str(unique[0]),'last_date':str(unique[-1]),'valid_daily_cells':int(np.isfinite(means).sum())}
            # Independent direct single-cell reads at first, middle, last times.
            for i,j in [(0,0),(n//2,len(grids)//2),(n-1,len(grids)-1)]:
                assert np.isclose(matrix[i,j],d[i,int(ri[j]),int(ci[j])],equal_nan=True)
            log(f'{variable}: saved and source checks passed')
            (METOUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        metadata['status']='complete'
        (METOUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        log('National catalog meteorology extraction COMPLETE')

if __name__=='__main__': main()
