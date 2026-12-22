"""Check real source equivalence and extraction speed before source locking."""
import hashlib
import time
import numpy as np
import pandas as pd
from precursor_features import fast_hours,reference_hours,daily
from national_gan import DATA
from national_preprocess import SOURCE

def main():
    manifest=pd.read_csv(DATA/'source_manifest.csv');manifest=manifest.loc[manifest.status.eq('ok')]
    rows=manifest.iloc[np.linspace(0,len(manifest)-1,20,dtype=int)]
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    codes=pd.Index(pd.read_csv(DATA/'tensor_stations.csv').station);times=[]
    for row in rows.itertuples(index=False):
        date=pd.Timestamp(row.date);data=(SOURCE/row.source).read_bytes();assert hashlib.sha256(data).hexdigest()==row.sha256
        start=time.perf_counter();c,a,q=fast_hours(data,date);elapsed=time.perf_counter()-start
        d,b,_=reference_hours(data,date);assert c==d;np.testing.assert_array_equal(a,b)
        for variable in range(2):np.testing.assert_array_equal(daily(a[variable])[0],raw[dates.get_loc(date),codes.get_indexer(c),variable])
        times.append(elapsed);print(date.date(),q['parser'],round(elapsed,3),flush=True)
    print('PASS 20 complete raw source arrays + daily tensors; mean fast seconds',np.mean(times),flush=True)

if __name__=='__main__':main()
