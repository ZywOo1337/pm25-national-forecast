"""Three-seed matched air/weather ablation with separate compact grid tensors."""
import argparse
import hashlib
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_train import ROOT, DATA, Forecast, fit_transform, gather, score

class MatchedForecast(Forecast):
    def __init__(self, stations, input_features, hidden=48):
        super().__init__(stations, hidden)
        self.lstm=nn.LSTM(input_features+10,hidden,batch_first=True)

def batch_inputs(air, weather, days, stations, grids, use_weather):
    x=gather(air,days,stations)
    if use_weather:
        assert bool((grids>=0).all())
        x=torch.cat([x,gather(weather,days,grids)],dim=2)
    return x

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='national_matched_v1')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=2048)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026])
    parser.add_argument('--resume',action='store_true',help='Keep completed models; retrain incomplete fits from their original seed.')
    args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    prior=None
    if args.resume:
        prior=json.loads((output/'config.json').read_text(encoding='utf-8'))
        assert prior['status']!='complete', 'Completed runs are immutable; use a new run name.'
        for name in ['epochs','batch_size','seeds']:
            assert prior['arguments'][name]==getattr(args,name), f'Resume changes {name}'
        assert prior['helper_sha256']==hashlib.sha256((ROOT/'src/national_train.py').read_bytes()).hexdigest()
        if not (output/'national_matched_train_initial.py').exists():
            shutil.copy2(output/'national_matched_train.py',output/'national_matched_train_initial.py')
    else:
        output.mkdir(parents=True,exist_ok=False)
    def log(message):
        line=time.strftime('%Y-%m-%d %H:%M:%S')+' '+message
        print(line,flush=True)
        with (output/'progress.log').open('a',encoding='utf-8') as handle: handle.write(line+'\n')
    config=dict(status='running',arguments=vars(args),
                task='7 previous calendar days to next-day PM2.5 daily mean; observed retrospective inputs',
                cohort='main_cohort_with_met_provisional; identical keys and labels for all four models',
                models=['air_LSTM','air_LSTM_weighted','air_met_LSTM','air_met_LSTM_weighted'],
                train='2015-2021',validation='2022',development_test='2023; partly previously viewed, not pristine blind test',
                architecture='hidden48 residual LSTM, station embedding8, dropout0.1; varying input dimension only',
                optimization='AdamW lr0.001 weight_decay0.0001, gradient clipping1, batch2048; raw target>75 weight2 normalized by batch sum of weights',
                selection='2022 0.5*(RMSE+high RMSE), min10 epochs, patience8, improvement>0.001, max30',
                preprocessing='air fit on unique training-history station-days; weather fit on unique training-history grid-days; same preprocessing in both weighting variants',
                weather=json.loads((DATA/'weather_tensor_metadata.json').read_text(encoding='utf-8')),
                shuffle='same per-epoch permutation for all four variants within a seed, independent of model initialization',
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
                helper_sha256=hashlib.sha256((ROOT/'src/national_train.py').read_bytes()).hexdigest())
    if prior:
        config['resume_history']=prior.get('resume_history',[])+[dict(previous_source_sha256=prior['source_sha256'],
            previous_status=prior['status'],resumed_at=time.strftime('%Y-%m-%d %H:%M:%S'),
            strategy='Preserve completed fits; restart incomplete fit from original seed; process exit 0x40010004 without Python exception.')]
    def save_config(): (output/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    save_config()
    for src in ['national_matched_train.py','national_train.py']:
        shutil.copy2(ROOT/'src'/src,output/src)
    shutil.copy2(ROOT/'NATIONAL_PROTOCOL.md',output/'protocol_snapshot.md')
    started=time.perf_counter()
    try:
        assert torch.cuda.is_available()
        torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        device=torch.device('cuda')
        parts=[]; fingerprints={}
        for year in range(2015,2024):
            path=DATA/f'sample_index_{year}_with_met.parquet'
            f=pd.read_parquet(path)
            parts.append(f.loc[f.main_cohort_with_met_provisional,['station','station_index','target_date','target_date_index','label_pm25','split','weather_grid_index']])
            fingerprints[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        index=pd.concat(parts,ignore_index=True)
        assert not index.duplicated(['station','target_date']).any()
        assert index.weather_grid_index.ge(0).all()
        masks={s:index.split.eq(s).to_numpy() for s in ['train','validation','development_test']}
        assert [int(masks[s].sum()) for s in masks]==[1992472,311881,321327]
        assert index.loc[masks['train'],'target_date'].max()<index.loc[masks['validation'],'target_date'].min()
        assert index.loc[masks['validation'],'target_date'].max()<index.loc[masks['development_test'],'target_date'].min()
        index.to_parquet(output/'cohort.parquet',index=False)
        raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
        met_raw=np.load(DATA/'weather_daily_provisional.npy',mmap_mode='r')
        train=index.loc[masks['train']]
        air,air_stats=fit_transform(raw,train)
        weather_train=train[['target_date_index','weather_grid_index']].rename(columns={'weather_grid_index':'station_index'})
        weather,weather_stats=fit_transform(met_raw,weather_train)
        scale=float(train.label_pm25.std(ddof=0))
        np.savez(output/'preprocessor_air.npz',**air_stats,target_scale=scale)
        np.savez(output/'preprocessor_weather.npz',**weather_stats)
        for name in ['pollutant_daily.npy','weather_daily_provisional.npy','station_to_weather_grid.npy','tensor_dates.parquet','tensor_stations.csv']:
            with (DATA/name).open('rb') as handle: fingerprints[name]=hashlib.file_digest(handle,'sha256').hexdigest()
        if prior: assert fingerprints==prior['data_sha256'], 'Data changed since interrupted run'
        config.update(data_sha256=fingerprints,stations=int(index.station.nunique()),
                      samples={s:int(m.sum()) for s,m in masks.items()},target_scale=scale,
                      unique_air_training_input_days=air_stats['unique_training_input_days'],
                      unique_weather_training_input_days=weather_stats['unique_training_input_days'])
        save_config()
        air=torch.from_numpy(air).to(device); weather=torch.from_numpy(weather).to(device)
        days=torch.tensor(index.target_date_index.to_numpy(),device=device)
        stations=torch.tensor(index.station_index.to_numpy(),device=device)
        grids=torch.tensor(index.weather_grid_index.to_numpy(),device=device)
        mapping=np.load(DATA/'station_to_weather_grid.npy')
        np.testing.assert_array_equal(mapping[index.station_index],index.weather_grid_index)
        origins=pd.DatetimeIndex(index.target_date)-pd.Timedelta(days=1)
        season=torch.tensor(np.stack([np.sin(2*np.pi*origins.dayofyear/365.25),np.cos(2*np.pi*origins.dayofyear/365.25)],axis=1),dtype=torch.float32,device=device)
        labels=index.label_pm25.to_numpy(dtype='float32')
        y=torch.tensor(labels/scale,device=device)
        high=torch.tensor(labels>75,device=device)
        base_np=np.asarray(raw[index.target_date_index.to_numpy()-1,index.station_index.to_numpy(),0]).copy()
        base=torch.tensor(base_np/scale,device=device)
        positions={s:torch.tensor(np.flatnonzero(m),device=device) for s,m in masks.items()}
        # Independent raw-window checks include the grid axis rather than the station axis.
        rng=np.random.default_rng(2026)
        probe=rng.choice(np.flatnonzero(masks['train']),size=100,replace=False)
        d=index.target_date_index.to_numpy()[probe]; g=index.weather_grid_index.to_numpy()[probe]
        original=met_raw[d[:,None]-np.arange(7,0,-1),g[:,None]]
        assert np.isfinite(original).all()
        expected=(original-weather_stats['mean'])/weather_stats['std']
        actual=gather(weather,days[probe],grids[probe]).cpu().numpy()
        np.testing.assert_allclose(actual[:,:,:13],expected,rtol=1e-6)
        assert not actual[:,:,13:].any()
        log(f'GPU={config["gpu"]}; {config["stations"]} stations; sample counts={config["samples"]}; 100 weather windows verified; no subsampling')
        records=pd.read_csv(output/'metrics.csv').to_dict('records') if prior else []
        def save_prediction(method,seed,split,p):
            f=index.loc[masks[split],['station','target_date']].copy()
            f['y']=labels[masks[split]]; f['prediction']=p
            f.to_parquet(output/f'{method}_{seed}_{split}.parquet',index=False)
            records.append(dict(method=method,seed=seed,split=split,**score(f.y,p)))
            pd.DataFrame(records).to_csv(output/'metrics.csv',index=False)
        for split in ['validation','development_test']:
            mask=masks[split]; d=index.loc[mask,'target_date_index'].to_numpy(); s=index.loc[mask,'station_index'].to_numpy()
            if not prior:
                save_prediction('Persistence',0,split,base_np[mask])
                save_prediction('Mean7',0,split,raw[d[:,None]-np.arange(7,0,-1),s[:,None],0].mean(axis=1,dtype='float64'))
        def predict(model,split,use_weather):
            model.eval(); result=[]
            with torch.inference_mode():
                for ids in positions[split].split(args.batch_size):
                    x=batch_inputs(air,weather,days[ids],stations[ids],grids[ids],use_weather)
                    result.append((model(x,stations[ids],season[ids],base[ids])*scale).clamp(min=0).cpu().numpy())
            return np.concatenate(result)
        for seed in args.seeds:
            for use_weather in [False,True]:
                for weighted in [False,True]:
                    method=('air_met_' if use_weather else 'air_')+('LSTM_weighted' if weighted else 'LSTM')
                    completed=[r for r in records if r['method']==method and r['seed']==seed]
                    if prior and len(completed)==2 and {r['split'] for r in completed}=={'validation','development_test'}:
                        assert (output/f'{method}_{seed}.pt').exists()
                        for row in completed:
                            f=pd.read_parquet(output/f'{method}_{seed}_{row["split"]}.parquet')
                            for key,value in score(f.y,f.prediction).items(): np.testing.assert_allclose(value,row[key],rtol=1e-9,atol=1e-9)
                        log(f'RESUME kept completed {method} seed={seed}')
                        continue
                    if prior:
                        records=[r for r in records if not (r['method']==method and r['seed']==seed)]
                        pd.DataFrame(records).to_csv(output/'metrics.csv',index=False)
                        partial=output/f'{method}_{seed}_history.csv'
                        if partial.exists():
                            shutil.copy2(partial,output/f'{method}_{seed}_interrupted_history.csv')
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    model=MatchedForecast(raw.shape[1],38 if use_weather else 12).to(device)
                    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
                    best=float('inf'); best_epoch=0; history=[]
                    checkpoint=output/f'{method}_{seed}.pt'; run_started=time.perf_counter()
                    torch.cuda.reset_peak_memory_stats(); log(f'Training {method} seed={seed}')
                    for epoch in range(1,args.epochs+1):
                        tick=time.perf_counter(); model.train()
                        generator=torch.Generator(device=device).manual_seed(seed*100000+epoch)
                        order=positions['train'][torch.randperm(len(positions['train']),device=device,generator=generator)]
                        loss_sum=torch.zeros((),device=device); weight_sum=torch.zeros((),device=device)
                        for ids in order.split(args.batch_size):
                            optimizer.zero_grad(set_to_none=True)
                            x=batch_inputs(air,weather,days[ids],stations[ids],grids[ids],use_weather)
                            p=model(x,stations[ids],season[ids],base[ids])
                            w=1+high[ids].float() if weighted else torch.ones_like(p)
                            numerator=((p-y[ids]).square()*w).sum(); denominator=w.sum()
                            loss=numerator/denominator
                            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optimizer.step()
                            loss_sum+=numerator.detach(); weight_sum+=denominator
                        p=predict(model,'validation',use_weather); metrics=score(labels[masks['validation']],p)
                        if metrics['selection_score']<best-.001:
                            best=metrics['selection_score']; best_epoch=epoch
                            torch.save(dict(state_dict=model.state_dict(),stations=raw.shape[1],input_features=38 if use_weather else 12,
                                            hidden=48,seed=seed,method=method,epoch=epoch,target_scale=scale,validation_score=best,use_weather=use_weather),checkpoint)
                        row=dict(epoch=epoch,train_normalized_loss=float(loss_sum/weight_sum),seconds=time.perf_counter()-tick,
                                 gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
                        history.append(row); pd.DataFrame(history).to_csv(output/f'{method}_{seed}_history.csv',index=False)
                        log(f'{method} seed={seed} epoch={epoch} loss={row["train_normalized_loss"]:.4f} val_RMSE={metrics["RMSE"]:.3f} high={metrics["RMSE_high"]:.3f} best={best_epoch} seconds={row["seconds"]:.1f} GPU_peak={row["gpu_peak_allocated_mb"]:.0f}MB')
                        if epoch>=10 and epoch-best_epoch>=8: break
                    saved=torch.load(checkpoint,map_location=device,weights_only=True); model.load_state_dict(saved['state_dict'])
                    for split in ['validation','development_test']:
                        p=predict(model,split,use_weather); save_prediction(method,seed,split,p)
                        if split=='validation': np.testing.assert_allclose(score(labels[masks[split]],p)['selection_score'],best,rtol=1e-6)
                    log(f'FINISHED {method} seed={seed}; best_epoch={best_epoch}; seconds={time.perf_counter()-run_started:.1f}')
                    del model,optimizer; torch.cuda.empty_cache()
        config.update(status='complete',seconds=time.perf_counter()-started)
        if prior: config['seconds_scope']='This recovery process only; complete per-fit timing remains in histories and progress.log.'
        save_config(); log(f'COMPLETE seconds={config["seconds"]:.1f}')
    except Exception as exc:
        config.update(status='failed',error=repr(exc)); save_config(); log(f'FAILED {exc!r}'); raise

if __name__=='__main__': main()
