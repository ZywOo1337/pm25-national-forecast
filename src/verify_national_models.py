"""Reload checkpoints and rebuild evaluation inputs from raw day tensor + saved preprocessing."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from national_train import ROOT, DATA, Forecast, gather

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='national_lstm_v2'); args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    config=json.loads((output/'config.json').read_text(encoding='utf-8'))
    assert config['status']=='complete'
    assert hashlib.sha256((ROOT/'src/national_train.py').read_bytes()).hexdigest()==config['source_sha256']
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    stats=np.load(output/'preprocessor.npz')
    missing=~np.isfinite(raw)
    normalized=(np.where(missing,stats['median'],raw)-stats['mean'])/stats['std']
    daily=torch.from_numpy(np.concatenate([normalized,missing.astype('float32')],axis=-1)).cuda()
    del normalized,missing
    cohort=pd.read_parquet(output/'cohort.parquet')
    scale=float(stats['target_scale'])
    results=[]
    for seed in config['arguments']['seeds']:
        for method in ['LSTM','LSTM_weighted']:
            saved=torch.load(output/f'{method}_{seed}.pt',map_location='cuda',weights_only=True)
            model=Forecast(saved['stations'],saved['hidden']).cuda(); model.load_state_dict(saved['state_dict']); model.eval()
            for split in ['validation','development_test']:
                f=cohort.loc[cohort.split.eq(split)].reset_index(drop=True)
                expected=pd.read_parquet(output/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)
                assert f[['station','target_date']].equals(expected[['station','target_date']])
                np.testing.assert_array_equal(f.label_pm25,expected.y)
                day=torch.tensor(f.target_date_index.to_numpy(),device='cuda')
                station=torch.tensor(f.station_index.to_numpy(),device='cuda')
                origin=pd.DatetimeIndex(f.target_date)-pd.Timedelta(days=1)
                season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],axis=1),dtype=torch.float32,device='cuda')
                base=torch.tensor(raw[f.target_date_index.to_numpy()-1,f.station_index.to_numpy(),0]/scale,device='cuda')
                chunks=[]
                with torch.inference_mode():
                    for start in range(0,len(f),config['arguments']['batch_size']):
                        section=slice(start,start+config['arguments']['batch_size'])
                        p=model(gather(daily,day[section],station[section]),station[section],season[section],base[section])
                        chunks.append((p*scale).clamp(min=0).cpu().numpy())
                prediction=np.concatenate(chunks)
                np.testing.assert_allclose(prediction,expected.prediction,rtol=1e-6,atol=1e-5)
                results.append(dict(method=method,seed=seed,split=split,n=len(f),max_absolute_difference=float(np.max(abs(prediction-expected.prediction.to_numpy())))))
    (output/'model_reload_verification.json').write_text(json.dumps(dict(status='passed',comparisons=results),indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
