from pathlib import Path
import json
import numpy as np
import pandas as pd
from national_preprocess import ROOT,OUT,SOURCE,AIR

def main():
    reference=pd.read_parquet(ROOT/'data/stations_v1/air_daily.parquet')
    stations=set(reference.station)
    comparisons=[]; raw_checks=[]
    for path in sorted(OUT.glob('air_daily_*.parquet')):
        year=int(path.stem[-4:]); f=pd.read_parquet(path)
        assert not f.duplicated(['station','date']).any()
        for v in AIR:
            assert f.loc[f[v].notna(),v+'_hours'].ge(20).all()
            assert f[v+'_hours'].between(0,24).all()
            assert f.loc[f[v].notna(),v].ge(0).all()
        regional=f.loc[f.station.isin(stations)].set_index(['station','date'])
        old=reference.loc[reference.date.dt.year.eq(year)].set_index(['station','date'])
        regional=regional.reindex(old.index)
        for v in AIR:
            np.testing.assert_array_equal(regional[v+'_hours'].fillna(0),old[v+'_hours'])
            np.testing.assert_allclose(regional[v],old[v],rtol=1e-6,atol=3e-5,equal_nan=True)
        comparisons.append({'year':year,'regional_station_days_compared':len(old)})
        for row in f.loc[f['PM2.5'].notna()].sample(min(3,int(f['PM2.5'].notna().sum())),random_state=42).itertuples(index=False):
            raw_path=SOURCE/f'空气质量站点数据/站点{year}/china_sites_{row.date:%Y%m%d}.csv'
            raw=pd.read_csv(raw_path,usecols=['date','hour','type',row.station])
            pm=raw.loc[raw['type'].eq('PM2.5')&raw.date.eq(int(row.date.strftime('%Y%m%d')))].copy()
            assert pm.hour.is_unique
            values=pd.to_numeric(pm[row.station],errors='coerce'); values=values.where(np.isfinite(values)&values.ge(0))
            output=f.loc[f.station.eq(row.station)&f.date.eq(row.date),'PM2.5'].iloc[0]
            assert values.count()>=20 and np.isclose(output,values.mean(),rtol=1e-6,atol=3e-5)
            raw_checks.append({'station':row.station,'date':str(row.date.date())})
    result={'status':'passed','independent_raw_daily_means':len(raw_checks),'regional_station_days_compared':sum(r['regional_station_days_compared'] for r in comparisons),'per_year_comparison':comparisons,'limitations':'Numerical extraction checks do not certify unknown station locations or source timezones.'}
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
