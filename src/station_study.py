"""Pooled station forecast benchmark, chronological split, matched input ablation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from temporal_study import fit_lstm
from run_experiments import metrics, ROOT

AIR = ['PM2.5','PM10','SO2','NO2','O3','CO']
MET = ['BLH','RH','SLP','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850']
DATA = ROOT/'data/stations_v1'

def build_windows(features, index, columns):
    """Index lookup requires exactly the seven preceding calendar dates."""
    rows, labels = [], []
    lookup = features.set_index(['station','date']).sort_index()
    assert lookup.index.is_unique
    for row in index.itertuples():
        dates = pd.date_range(row.target_date-pd.Timedelta(days=7),periods=7)
        keys = pd.MultiIndex.from_product([[row.station],dates],names=['station','date'])
        history = lookup.reindex(keys)[columns].to_numpy(dtype='float32')
        assert np.isfinite(history[:,0]).all()
        rows.append(history)
        labels.append(row.label_pm25)
    return np.stack(rows), np.array(labels,dtype='float32')

def prepare(x, train, index, stations):
    imputer = SimpleImputer(strategy='median',keep_empty_features=True)
    scaler = StandardScaler()
    imputer.fit(x[train].reshape(-1,x.shape[-1]))
    scaler.fit(imputer.transform(x[train].reshape(-1,x.shape[-1])))
    clean = scaler.transform(imputer.transform(x.reshape(-1,x.shape[-1]))).reshape(x.shape)
    identity = np.eye(len(stations),dtype='float32')[[stations.index(s) for s in index.station]]
    identity = np.repeat(identity[:,None,:],7,axis=1)
    origins = pd.DatetimeIndex(index.target_date)-pd.Timedelta(days=1)
    season = np.stack([np.sin(2*np.pi*origins.dayofyear/365.25),np.cos(2*np.pi*origins.dayofyear/365.25)],axis=-1)
    season = np.repeat(season[:,None,:],7,axis=1)
    values = np.concatenate([clean,np.isnan(x).astype('float32'),identity,season],axis=2).astype('float32')
    return values,imputer,scaler

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name',default='stations_v1')
    parser.add_argument('--max-epochs',type=int,default=60)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026])
    args = parser.parse_args()
    output = ROOT/'results'/args.run_name
    output.mkdir(parents=True,exist_ok=False)
    def log(message):
        line = time.strftime('%Y-%m-%d %H:%M:%S')+' '+message
        print(line,flush=True)
        with (output/'progress.log').open('a',encoding='utf-8') as handle: handle.write(line+'\n')
    config = {'status':'running','arguments':vars(args),'train':'2015-2021','validation':'2022','test':'2023',
        'purpose':'exploratory station benchmark; 2023 was viewed in prior city experiments, not a pristine holdout',
        'task':'seven complete previous local calendar days to next-day observed PM2.5 daily mean',
        'cohort':'eligible_with_met_provisional, identical rows for air-only and air+ERA5',
        'models':'Persistence, Mean7, Ridge alpha [1,10,100], fixed HistGB, residual LSTM and high-PM2.5 weighted residual LSTM',
        'selection':'validation 0.5*(RMSE+RMSE(y>75)); LSTM early stopping >=20 epochs, patience12, tolerance0.001',
        'lstm':'shared across 24 stations, hidden48, dropout0.1, AdamW lr0.001 weight_decay0.0001, batch128, gradient clip1; high-event weight2',
        'station_identity':'fixed one-hot, same stations seen during training; NOT unseen-station evaluation',
        'imputation_scaling':'median/scaler fit on training windows only; missing indicators retained',
        'weather':'provisional source-time association; retrospective ERA5, not verified real-time forecasting',
        'air_columns':AIR,'weather_columns':MET,'cuda':torch.cuda.is_available(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'data_sha256':{name:hashlib.sha256((DATA/name).read_bytes()).hexdigest() for name in ['station_daily_provisional.parquet','next_day_sample_index.parquet','protocol.json']}}
    def save_config(): (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    save_config()
    snapshot = output/'source_snapshot'; snapshot.mkdir()
    for name in ['station_study.py','temporal_study.py','run_experiments.py']:
        shutil.copy2(ROOT/'src'/name,snapshot/name)
    start = time.perf_counter()
    records, candidates = [], []
    try:
        features = pd.read_parquet(DATA/'station_daily_provisional.parquet')
        index = pd.read_parquet(DATA/'next_day_sample_index.parquet')
        index = index.loc[index.eligible_with_met_provisional & index.split.isin(['train','validation','test'])].sort_values(['station','target_date']).reset_index(drop=True)
        index.to_parquet(output/'cohort.parquet',index=False)
        masks = {name:index.split.eq(name).to_numpy() for name in ['train','validation','test']}
        train,val,test = [masks[n] for n in ['train','validation','test']]
        assert index.loc[train,'target_date'].max() < index.loc[val,'target_date'].min() < index.loc[test,'target_date'].min()
        log(f'GPU={config["gpu"]}; train={train.sum()}, validation={val.sum()}, test={test.sum()}')
        all_x,y = build_windows(features,index,AIR+MET)
        base = all_x[:,-1,0]
        stations = sorted(index.station.unique())
        def save_prediction(mode,method,seed,prediction):
            for split,mask in [('validation',val),('test',test)]:
                result = index.loc[mask,['station','city','target_date']].copy()
                result['y'] = y[mask]; result['prediction'] = prediction[mask]
                result['input_set']=mode; result['method']=method; result['seed']=seed; result['split']=split
                result.to_parquet(output/f'pred_{mode}_{method}_{seed}_{split}.parquet',index=False)
                for city in ['ALL']+sorted(index.city.unique()):
                    part = result if city=='ALL' else result.loc[result.city.eq(city)]
                    records.append({'input_set':mode,'method':method,'seed':seed,'split':split,'city':city,**metrics(part.y,part.prediction)})
            pd.DataFrame(records).to_csv(output/'metrics.csv',index=False,encoding='utf-8-sig')
        save_prediction('shared','Persistence',0,base)
        save_prediction('shared','Mean7',0,all_x[:,:,0].mean(axis=1))
        for mode,columns in [('air',AIR),('air_met',AIR+MET)]:
            x,imputer,scaler = prepare(all_x[:,:,:len(columns)],train,index,stations)
            joblib.dump({'imputer':imputer,'scaler':scaler,'columns':columns,'stations':stations},output/f'preprocessor_{mode}.joblib')
            flat = x.reshape(len(x),-1)
            best = (float('inf'),None,None)
            for alpha in [1.,10.,100.]:
                model = Ridge(alpha=alpha).fit(flat[train],y[train])
                score = metrics(y[val],np.maximum(0,model.predict(flat[val])))['selection_score']
                candidates.append({'input_set':mode,'method':'Ridge','alpha':alpha,'validation_score':score})
                if score<best[0]: best=(score,alpha,model)
            model=best[2]
            joblib.dump(model,output/f'Ridge_{mode}.joblib')
            save_prediction(mode,'Ridge',0,np.maximum(0,model.predict(flat)))
            pd.DataFrame(candidates).to_csv(output/'validation_candidates.csv',index=False)
            log(f'{mode} Ridge complete, alpha={best[1]}')
            model=HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=15,learning_rate=.05,l2_regularization=1.,early_stopping=False,random_state=42)
            model.fit(flat[train],y[train])
            joblib.dump(model,output/f'HistGB_{mode}.joblib')
            save_prediction(mode,'HistGB',42,np.maximum(0,model.predict(flat)))
            log(f'{mode} HistGB complete')
            for seed in args.seeds:
                for weighted in [False,True]:
                    method='LSTM_weighted' if weighted else 'LSTM'
                    log(f'Training {mode} {method} seed={seed}')
                    predict,details = fit_lstm(x[train],y[train],base[train],np.zeros(train.sum()),np.zeros(train.sum(),dtype='int64'),x[val],y[val],base[val],[],seed,weighted,False,output/f'{mode}_{method}_{seed}',args.max_epochs)
                    pred=np.zeros(len(y),dtype='float32')
                    for mask in [val,test]:
                        positions=np.flatnonzero(mask)
                        for positions_batch in np.array_split(positions,max(1,int(np.ceil(len(positions)/2048)))):
                            pred[positions_batch]=predict(x[positions_batch],base[positions_batch])
                    save_prediction(mode,method,seed,pred)
                    log(f'Finished {mode} {method} seed={seed}: best epoch={details["best_epoch"]}, epochs={details["epochs_run"]}, validation={details["validation_score"]:.3f}')
                    del predict
                    torch.cuda.empty_cache()
        config.update(status='complete',seconds=time.perf_counter()-start)
        save_config(); log(f'COMPLETE in {config["seconds"]:.1f} seconds')
    except Exception as exc:
        config.update(status='failed',error=repr(exc)); save_config(); raise

if __name__=='__main__': main()
