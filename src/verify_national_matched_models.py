"""Rebuild tensors from frozen preprocessing and verify all matched model predictions."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from national_train import ROOT,DATA,score
from national_matched_train import MatchedForecast,batch_inputs

def rebuild(path,stats):
    raw=np.load(path,mmap_mode='r'); missing=~np.isfinite(raw)
    clean=(np.where(missing,stats['median'],raw)-stats['mean'])/stats['std']
    return torch.from_numpy(np.concatenate([clean,missing.astype('float32')],axis=-1)).cuda()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='national_matched_v1'); args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    config=json.loads((output/'config.json').read_text(encoding='utf-8')); assert config['status']=='complete'
    assert hashlib.sha256((ROOT/'src/national_matched_train.py').read_bytes()).hexdigest()==config['source_sha256']
    assert hashlib.sha256((ROOT/'src/national_train.py').read_bytes()).hexdigest()==config['helper_sha256']
    if config.get('resume_history'):
        initial_hash=hashlib.sha256((output/'national_matched_train_initial.py').read_bytes()).hexdigest()
        assert initial_hash==config['resume_history'][0]['previous_source_sha256']
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    stats=np.load(output/'preprocessor_air.npz'); scale=float(stats['target_scale'])
    air=rebuild(DATA/'pollutant_daily.npy',stats)
    met=rebuild(DATA/'weather_daily_provisional.npy',np.load(output/'preprocessor_weather.npz'))
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    index=pd.read_parquet(output/'cohort.parquet')
    assert not index.duplicated(['station','target_date']).any()
    train_stations=set(index.loc[index.split.eq('train'),'station'])
    assert set(index.loc[~index.split.eq('train'),'station']).issubset(train_stations)
    np.testing.assert_array_equal(raw[index.target_date_index.to_numpy(),index.station_index.to_numpy(),0],index.label_pm25)
    mapping=np.load(DATA/'station_to_weather_grid.npy')
    np.testing.assert_array_equal(mapping[index.station_index],index.weather_grid_index)
    results=[]
    for seed in config['arguments']['seeds']:
        for method in config['models']:
            saved=torch.load(output/f'{method}_{seed}.pt',map_location='cuda',weights_only=True)
            model=MatchedForecast(saved['stations'],saved['input_features'],saved['hidden']).cuda()
            model.load_state_dict(saved['state_dict']); model.eval()
            for split in ['validation','development_test']:
                f=index.loc[index.split.eq(split)].reset_index(drop=True)
                expected=pd.read_parquet(output/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)
                assert f[['station','target_date']].equals(expected[['station','target_date']])
                np.testing.assert_array_equal(f.label_pm25,expected.y)
                days=torch.tensor(f.target_date_index.to_numpy(),device='cuda')
                stations=torch.tensor(f.station_index.to_numpy(),device='cuda')
                grids=torch.tensor(f.weather_grid_index.to_numpy(),device='cuda')
                origin=pd.DatetimeIndex(f.target_date)-pd.Timedelta(days=1)
                season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],axis=1),dtype=torch.float32,device='cuda')
                base=torch.tensor(raw[f.target_date_index.to_numpy()-1,f.station_index.to_numpy(),0]/scale,device='cuda')
                predictions=[]
                with torch.inference_mode():
                    for start in range(0,len(f),config['arguments']['batch_size']):
                        section=slice(start,start+config['arguments']['batch_size'])
                        x=batch_inputs(air,met,days[section],stations[section],grids[section],saved['use_weather'])
                        p=model(x,stations[section],season[section],base[section])
                        predictions.append((p*scale).clamp(min=0).cpu().numpy())
                p=np.concatenate(predictions)
                np.testing.assert_allclose(p,expected.prediction,rtol=1e-6,atol=1e-5)
                results.append(dict(method=method,seed=seed,split=split,n=len(f),max_absolute_difference=float(np.max(abs(p-expected.prediction.to_numpy())))))
            print(f'Passed {method} seed={seed}',flush=True)
            del model; torch.cuda.empty_cache()
    table=pd.read_csv(output/'metrics.csv')
    assert not table.duplicated(['method','seed','split']).any()
    assert len(table)==4+4*2*len(config['arguments']['seeds'])
    for row in table.itertuples():
        f=pd.read_parquet(output/f'{row.method}_{row.seed}_{row.split}.parquet')
        for name,value in score(f.y,f.prediction).items(): np.testing.assert_allclose(value,getattr(row,name),rtol=1e-9,atol=1e-9)
    (output/'verification.json').write_text(json.dumps(dict(status='passed',metrics_recomputed=len(table),
            training_station_codes=len(train_stations),evaluation_has_unseen_stations=False,
            target_labels_checked_against_daily_tensor=len(index),model_reload_comparisons=results),indent=2),encoding='utf-8')
    print(f'PASS: {len(results)} complete-split model comparisons; {len(table)} metrics rows.')

if __name__=='__main__': main()
