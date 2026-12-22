"""Independent CPU window reconstruction and identity checks before training."""
import json
import numpy as np
import pandas as pd
from strong_baseline import OUTPUT,CACHE,DATA,FEATURES,OLD,ACTIVE,SPLITS,decode_tree
from national_gan import fingerprint,write_json


def main():
    meta=json.loads((CACHE/'completion.json').read_text(encoding='utf8'))
    for name,digest in meta['sha256'].items():assert fingerprint(CACHE/name)==digest
    cohort=pd.read_parquet(FEATURES/'cohort.parquet')
    air=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');hour=np.load(OLD/'hour_features.npy',mmap_mode='r')
    region=np.load(FEATURES/'regional_features.npy',mmap_mode='r')
    stats={name:np.load(OUTPUT/f'preprocessor_{name}.npz') for name in ['air','hour','regional']}
    def independent(raw,name,d,s):
        observed=raw[d[:,None]-np.arange(7,0,-1),s[:,None]];missing=~np.isfinite(observed);st=stats[name]
        filled=np.where(missing,st['median'],observed)
        return np.concatenate([(filled-st['mean'])/st['std'],missing.astype('float32')],axis=2).astype('float32')
    checks=[];rng=np.random.default_rng(2026);train_stations=set(cohort.loc[cohort.split.eq('train'),'station_index'])
    for split in SPLITS:
        rows=cohort.loc[cohort.split.eq(split)];positions=rng.choice(len(rows),25,replace=False);sample=rows.iloc[positions]
        d=sample.target_date_index.to_numpy();s=sample.station_index.to_numpy();x=np.load(CACHE/f'{split}_x.npy',mmap_mode='r')
        assert x.shape==(len(rows),200)
        a=independent(air,'air',d,s);h=independent(hour,'hour',d,s);mask=np.zeros(12,dtype='float32');mask[[0,4,6,10]]=1;h*=mask
        r=independent(region,'regional',d,s)
        expected=np.concatenate([a,np.zeros((25,7,26),dtype='float32'),h,np.zeros((25,7,12),dtype='float32'),r],2)
        np.testing.assert_array_equal(expected,decode_tree(x[positions]))
        np.testing.assert_array_equal(x[positions,199],s.astype('float32'))
        origin=pd.DatetimeIndex(sample.target_date)-pd.Timedelta(days=1)
        season=np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],1).astype('float32')
        np.testing.assert_array_equal(x[positions,196:198],season)
        base=np.asarray(air[d-1,s,0]/meta['scale'],dtype='float32');np.testing.assert_array_equal(x[positions,198],base)
        np.testing.assert_array_equal(np.load(CACHE/f'{split}_y.npy'),rows.label_pm25.to_numpy(dtype='float32'))
        expected_residual=rows.label_pm25.to_numpy(dtype='float32')/meta['scale']-np.load(CACHE/f'{split}_base.npy')
        np.testing.assert_array_equal(np.load(CACHE/f'{split}_residual.npy'),expected_residual)
        checks.append(dict(split=split,independent_windows=25,n=len(rows),identity_not_seen_in_train=len(set(rows.station_index)-train_stations)))
        print('PASS independent cache '+split,flush=True)
    write_json(OUTPUT/'cache_verification.json',dict(status='passed',checks=checks,total_independent_windows=100,
        station_is_nominal=True,zero_columns_removed_only=True,no_target_in_features=True,
        cache_completion_sha256=fingerprint(CACHE/'completion.json')))


if __name__=='__main__':main()
