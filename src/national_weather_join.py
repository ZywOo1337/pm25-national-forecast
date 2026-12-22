"""Create provisional weather tensors and explicit eligibility without dropping unmapped stations."""
import json
import numpy as np
import pandas as pd
from national_preprocess import OUT,log
from national_era import METOUT,VARIABLES

def main():
    meta=json.loads((METOUT/'metadata.json').read_text(encoding='utf-8'))
    assert meta['status']=='complete'
    grids=pd.read_csv(METOUT/'grid_columns.csv'); grid_codes=pd.Index(grids.grid_id)
    stations=pd.read_csv(OUT/'tensor_stations.csv')
    dates=pd.DatetimeIndex(pd.read_parquet(OUT/'tensor_dates.parquet').date)
    weather=np.lib.format.open_memmap(OUT/'weather_daily_provisional.npy',mode='w+',dtype='float32',shape=(len(dates),len(grids),len(VARIABLES))); weather[:]=np.nan
    for k,v in enumerate(VARIABLES):
        n=meta['variables'][v]['shape'][0]
        local_dates=pd.read_parquet(METOUT/f'dates_{n}.parquet').date
        di=dates.get_indexer(local_dates)
        assert (di>=0).all()
        weather[di,:,k]=np.load(METOUT/f'{v}_daily.npy')
    weather.flush()
    mapping=grid_codes.get_indexer(stations.grid_id)
    np.save(OUT/'station_to_weather_grid.npy',mapping)
    complete=np.isfinite(weather).all(axis=2)
    cumulative=np.concatenate([np.zeros((1,len(grids)),dtype='int32'),np.cumsum(complete,axis=0,dtype='int32')])
    history=np.zeros(complete.shape,dtype='int8'); history[7:]=(cumulative[7:len(dates)]-cumulative[:len(dates)-7]).astype('int8')
    rows=[]
    for year in range(2015,2024):
        f=pd.read_parquet(OUT/f'sample_index_{year}.parquet')
        grid=mapping[f.station_index.to_numpy()]; known=grid>=0
        eligible=np.zeros(len(f),dtype=bool)
        eligible[known]=history[f.loc[known,'target_date_index'].to_numpy(),grid[known]]==7
        f['weather_grid_index']=grid; f['weather_history_complete_provisional']=eligible
        f['main_cohort_with_met_provisional']=eligible&f.train_eligible_70
        f.to_parquet(OUT/f'sample_index_{year}_with_met.parquet',index=False)
        rows.append({'year':year,'split':f.split.iloc[0],'main_air_samples':int(f.train_eligible_70.sum()),'main_air_met_samples_provisional':int(f.main_cohort_with_met_provisional.sum())})
    table=pd.DataFrame(rows); table.to_csv(OUT/'national_weather_sample_counts.csv',index=False)
    metadata={'status':'complete_provisional','shape':list(weather.shape),'columns':VARIABLES,'date_axis':'tensor_dates.parquet','station_grid_map':'station_to_weather_grid.npy; -1 means coordinates unavailable',
        'matched_comparison':'Compare air vs air+met only on identical main_cohort_with_met_provisional rows; retain full air-only cohort for coverage reporting',
        'limitations':meta['time_status']+'; source physical units not independently confirmed'}
    (OUT/'weather_tensor_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    log('National weather join complete\n'+table.groupby('split')[['main_air_samples','main_air_met_samples_provisional']].sum().to_string())

if __name__=='__main__': main()
