"""Past-only preprocessing, station eligibility and fixed-epoch temporal OOF residuals."""
import argparse
import gc
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT, DATA, BASE, fingerprint, write_json, normalize, stamp
from national_train import fit_transform, score
from national_matched_train import MatchedForecast, batch_inputs

OUTPUT = ROOT/'results/national_oof_support_v1'
YEARS = [2020,2021]
SEED = 42
EPOCHS = 10


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def prepare_folds():
    sources=['src/national_oof_support.py','src/national_train.py','src/national_matched_train.py','src/national_gan.py','OOF_PROTOCOL.md']
    locked=dict(years=YEARS,seed=SEED,epochs=EPOCHS,purge_days=7,coverage_threshold=.70,
        sources={p:fingerprint(ROOT/p) for p in sources},
        inputs={n:fingerprint(DATA/n) for n in ['pollutant_daily.npy','weather_daily_provisional.npy',
            'tensor_dates.parquet','station_to_weather_grid.npy']+[f'sample_index_{year}_with_met.parquet' for year in range(2015,2022)]})
    lockpath=OUTPUT/'protocol_lock.json'
    if lockpath.exists():assert json.loads(lockpath.read_text(encoding='utf-8'))==locked
    else:
        write_json(lockpath,locked)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    mapping=np.load(DATA/'station_to_weather_grid.npy')
    columns=['station','station_index','target_date','target_date_index','label_pm25',
             'weather_grid_index','weather_history_complete_provisional']
    # Explicitly omit global training-eligibility flags and all 2022/2023 indices.
    annual={year:pd.read_parquet(DATA/f'sample_index_{year}_with_met.parquet',columns=columns) for year in range(2015,2022)}
    reports=[]
    for year in YEARS:
        directory=OUTPUT/f'fold_{year}';directory.mkdir(exist_ok=True)
        cutoff=pd.Timestamp(year-1,12,24)
        eligible_days=(dates>='2015-01-01')&(dates<=cutoff)
        coverage=np.isfinite(raw[eligible_days,:,0]).mean(axis=0)
        allowed=(coverage>=.70)&(mapping>=0)
        pieces=[]
        for previous_year in range(2015,year):
            f=annual[previous_year]
            keep=(f.target_date<=cutoff)&allowed[f.station_index.to_numpy()]&f.weather_history_complete_provisional
            pieces.append(f.loc[keep,columns[:-1]].copy())
        train=pd.concat(pieces,ignore_index=True)
        seen=np.zeros(raw.shape[1],dtype=bool);seen[train.station_index.unique()]=True
        future=annual[year]
        keep=allowed[future.station_index.to_numpy()]&seen[future.station_index.to_numpy()]&future.weather_history_complete_provisional
        oof=future.loc[keep,columns[:-1]].copy()
        assert train.target_date.max()<=cutoff and oof.target_date.min()>cutoff
        assert train.target_date_index.max()<oof.target_date_index.min()-7
        assert np.isfinite(raw[train.target_date_index.to_numpy(),train.station_index.to_numpy(),0]).all()
        train['split']='fit';oof['split']='oof'
        cohort=pd.concat([train,oof],ignore_index=True)
        assert not cohort.duplicated(['station','target_date']).any()
        path=directory/'cohort.parquet'
        if path.exists():pd.testing.assert_frame_equal(cohort,pd.read_parquet(path))
        else:cohort.to_parquet(path,index=False)
        pd.DataFrame(dict(station_index=np.arange(raw.shape[1]),training_label_coverage=coverage,
            grid_index=mapping,eligible=allowed,seen_in_fit=seen)).to_csv(directory/'past_station_eligibility.csv',index=False)
        report=dict(year=year,fit_cutoff=str(cutoff.date()),qualification_days=int(eligible_days.sum()),
            eligible_stations=int(allowed.sum()),fit_stations=int(train.station.nunique()),oof_stations=int(oof.station.nunique()),
            fit_rows=len(train),oof_rows=len(oof),oof_high_rows=int(oof.label_pm25.gt(75).sum()),
            excluded_future_index_rows=len(future)-len(oof),cohort_sha256=fingerprint(path))
        write_json(directory/'cohort_metadata.json',report);reports.append(report)
    pd.DataFrame(reports).to_csv(OUTPUT/'fold_counts.csv',index=False)
    log('FOLDS PREPARED: '+json.dumps(reports,ensure_ascii=False))


class FoldStudy:
    def __init__(self,year,fit_stats=False):
        self.directory=OUTPUT/f'fold_{year}'
        self.index=pd.read_parquet(self.directory/'cohort.parquet')
        end=int(self.index.target_date_index.max())+1
        # Restrict loaded feature arrays to this fold; later years never reach this model.
        self.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')[:end]
        met=np.load(DATA/'weather_daily_provisional.npy',mmap_mode='r')[:end]
        train=self.index.loc[self.index.split.eq('fit')]
        if fit_stats:
            air,astats=fit_transform(self.raw,train)
            weather,mstats=fit_transform(met,train[['target_date_index','weather_grid_index']].rename(columns={'weather_grid_index':'station_index'}))
            self.scale=float(train.label_pm25.std(ddof=0))
            np.savez(self.directory/'preprocessor_air.npz',**astats,target_scale=self.scale)
            np.savez(self.directory/'preprocessor_weather.npz',**mstats)
        else:
            astats=np.load(self.directory/'preprocessor_air.npz');mstats=np.load(self.directory/'preprocessor_weather.npz')
            self.scale=float(astats['target_scale']);air=normalize(self.raw,astats);weather=normalize(met,mstats)
        self.air=torch.tensor(air,device='cuda');self.weather=torch.tensor(weather,device='cuda')
        del air,weather;gc.collect()
        self.days=torch.tensor(self.index.target_date_index.to_numpy(),device='cuda')
        self.stations=torch.tensor(self.index.station_index.to_numpy(),device='cuda')
        self.grids=torch.tensor(self.index.weather_grid_index.to_numpy(),device='cuda')
        origin=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],axis=1),dtype=torch.float32,device='cuda')
        self.labels=self.index.label_pm25.to_numpy(dtype='float32')
        self.y=torch.tensor(self.labels/self.scale,device='cuda')
        self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device='cuda')
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device='cuda') for s in ['fit','oof']}

    def inputs(self,ids):
        return batch_inputs(self.air,self.weather,self.days[ids],self.stations[ids],self.grids[ids],True)

    def predict(self,model):
        model.eval();parts=[]
        with torch.no_grad():
            for ids in self.positions['oof'].split(2048):
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])*self.scale
                parts.append(p.clamp_min(0).cpu().numpy())
        return np.concatenate(parts)


def fit_fold(year):
    directory=OUTPUT/f'fold_{year}';marker=directory/'completion.json'
    if marker.exists():
        assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete'
        log(f'Kept complete OOF fold {year}');return
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    started=time.perf_counter();study=FoldStudy(year,fit_stats=True)
    model=MatchedForecast(study.raw.shape[1],38).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[];path=directory/'training_history.csv'
    if path.exists():shutil.copy2(path,directory/f'interrupted_history_{int(time.time())}.csv')
    for epoch in range(1,EPOCHS+1):
        tick=time.perf_counter();model.train()
        rng=torch.Generator(device='cuda').manual_seed(SEED*100000+epoch)
        ids=study.positions['fit'][torch.randperm(len(study.positions['fit']),device='cuda',generator=rng)]
        loss_sum=torch.zeros((),device='cuda')
        for batch in ids.split(2048):
            optimizer.zero_grad(set_to_none=True)
            p=model(study.inputs(batch),study.stations[batch],study.season[batch],study.base[batch])
            loss=(p-study.y[batch]).square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite OOF loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            loss_sum+=loss.detach()*len(batch)
        history.append(dict(epoch=epoch,fit_normalized_MSE=float(loss_sum/len(ids)),seconds=time.perf_counter()-tick))
        pd.DataFrame(history).to_csv(path,index=False)
        log(f'OOF {year} epoch={epoch}/{EPOCHS}, fit_loss={history[-1]["fit_normalized_MSE"]:.5f}; no outer-fold scoring')
    checkpoint=directory/'fixed_epoch_model.pt'
    torch.save(dict(state_dict=model.state_dict(),stations=study.raw.shape[1],input_features=38,hidden=48,
        year=year,seed=SEED,epoch=EPOCHS,target_scale=study.scale),checkpoint)
    state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
    p=study.predict(model)
    f=study.index.loc[study.index.split.eq('oof'),['station','station_index','target_date','target_date_index','label_pm25']].rename(columns={'label_pm25':'y'}).reset_index(drop=True)
    f['prediction']=p;f['error_prediction_minus_y']=p-f.y;f['underprediction_y_minus_prediction']=f.y-p
    f.to_parquet(directory/'oof_predictions.parquet',index=False)
    write_json(marker,dict(status='complete',year=year,seed=SEED,epochs=EPOCHS,seconds=time.perf_counter()-started,
        metrics=score(f.y,f.prediction),checkpoint_sha256=fingerprint(checkpoint),
        air_stats_sha256=fingerprint(directory/'preprocessor_air.npz'),met_stats_sha256=fingerprint(directory/'preprocessor_weather.npz'),
        selection='Fixed final epoch; no external-fold scoring before fitting completed'))
    log(f'OOF fold {year} COMPLETE: '+json.dumps(score(f.y,f.prediction),ensure_ascii=False))
    del model,optimizer,study;gc.collect();torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','fit','all'],default='all')
    args=parser.parse_args();OUTPUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available()
    prepare_folds()
    if args.stage=='prepare':return
    for year in YEARS:fit_fold(year)
    write_json(OUTPUT/'completion.json',dict(status='complete',folds=YEARS,seed=SEED,fixed_epochs=EPOCHS))


if __name__=='__main__':main()
