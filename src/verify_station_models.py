"""Reload saved preprocessing and weights, reproduce held-out predictions."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import torch
from station_study import ROOT, DATA, build_windows
from temporal_study import ResidualLSTM

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='stations_v1'); args=parser.parse_args()
    out=ROOT/'results'/args.run_name
    assert json.loads((out/'config.json').read_text(encoding='utf-8'))['status']=='complete'
    cohort=pd.read_parquet(out/'cohort.parquet')
    sample=cohort.loc[cohort.split.eq('test')].sort_values(['station','target_date']).reset_index(drop=True)
    features=pd.read_parquet(DATA/'station_daily_provisional.parquet')
    rows=[]
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for mode in ['air','air_met']:
        artifact=joblib.load(out/f'preprocessor_{mode}.joblib')
        x,y=build_windows(features,sample,artifact['columns'])
        raw=x.copy()
        x=artifact['scaler'].transform(artifact['imputer'].transform(x.reshape(-1,x.shape[-1]))).reshape(x.shape)
        identity=np.eye(len(artifact['stations']))[[artifact['stations'].index(s) for s in sample.station]]
        identity=np.repeat(identity[:,None,:],7,axis=1)
        origins=pd.DatetimeIndex(sample.target_date)-pd.Timedelta(days=1)
        seasonal=np.stack([np.sin(2*np.pi*origins.dayofyear/365.25),np.cos(2*np.pi*origins.dayofyear/365.25)],axis=-1)
        x=np.concatenate([x,np.isnan(raw),identity,np.repeat(seasonal[:,None,:],7,axis=1)],axis=-1).astype('float32')
        for method,seed in [('Ridge',0),('HistGB',42),('LSTM',42),('LSTM_weighted',42)]:
            if method.startswith('LSTM'):
                ckpt=torch.load(out/f'{mode}_{method}_{seed}'/'model.pt',map_location='cpu',weights_only=False)
                model=ResidualLSTM(ckpt['features'],ckpt['hidden']).to(device)
                model.load_state_dict(ckpt['state_dict']); model.eval()
                pred=np.zeros(len(sample),dtype='float32')
                with torch.no_grad():
                    for pos in np.array_split(np.arange(len(sample)),max(1,int(np.ceil(len(sample)/2048)))):
                        pred[pos]=model(torch.as_tensor(x[pos],device=device),torch.as_tensor((raw[pos,-1,0]-ckpt['target_mean'])/ckpt['target_std'],device=device)).cpu().numpy()*ckpt['target_std']+ckpt['target_mean']
            else:
                model=joblib.load(out/f'{method}_{mode}.joblib'); pred=model.predict(x.reshape(len(x),-1))
            pred=np.maximum(pred,0)
            saved=pd.read_parquet(out/f'pred_{mode}_{method}_{seed}_test.parquet')
            aligned=sample[['station','target_date']].merge(saved,on=['station','target_date'],validate='one_to_one')
            error=float(np.max(np.abs(aligned.prediction.to_numpy()-pred)))
            assert np.allclose(aligned.prediction,pred,atol=.002,rtol=1e-5),(mode,method,error)
            rows.append({'input_set':mode,'method':method,'seed':seed,'samples':len(sample),'max_abs_difference':error})
    pd.DataFrame(rows).to_csv(out/'checkpoint_verification.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__': main()
