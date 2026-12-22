"""Expanded past-only LAST-input OOF support; separate immutable feature extension."""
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
from national_evening_features import OUTPUT as OLD_HOUR, pm_only, extract_frame
from national_preprocess import SOURCE, parse_source
from national_train import fit_transform,gather,score
from national_matched_train import MatchedForecast,batch_inputs

OUTPUT=ROOT/'results/night_oof_last_v1'
EXT=ROOT/'data/night_oof_hour_v1'
YEARS=list(range(2016,2022))
LOSSES=['MSE','W2']


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);EXT.mkdir(parents=True,exist_ok=True)
    sources=['src/night_oof_last.py','src/national_evening_features.py','src/national_train.py',
        'src/national_matched_train.py','src/national_preprocess.py','NIGHT_OOF_LAST_PROTOCOL.md']
    lock=dict(years=YEARS,losses=LOSSES,seed=42,epochs=10,purge=7,sources={p:fingerprint(ROOT/p) for p in sources},
        old_hour_sha256=fingerprint(OLD_HOUR/'hour_features.npy'),manifest_sha256=fingerprint(DATA/'source_manifest.csv'),
        air_sha256=fingerprint(DATA/'pollutant_daily.npy'),weather_sha256=fingerprint(DATA/'weather_daily_provisional.npy'),
        dates_sha256=fingerprint(DATA/'tensor_dates.parquet'),station_map_sha256=fingerprint(DATA/'station_to_weather_grid.npy'),
        annual_sha256={str(y):fingerprint(DATA/f'sample_index_{y}_with_met.parquet') for y in range(2015,2022)})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');mapping=np.load(DATA/'station_to_weather_grid.npy')
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    columns=['station','station_index','target_date','target_date_index','label_pm25','weather_grid_index','weather_history_complete_provisional']
    annual={y:pd.read_parquet(DATA/f'sample_index_{y}_with_met.parquet',columns=columns) for y in range(2015,2022)}
    used=np.zeros(raw.shape[:2],dtype=bool);counts=[]
    for year in YEARS:
        directory=OUTPUT/f'fold_{year}';directory.mkdir(exist_ok=True)
        cutoff=pd.Timestamp(year-1,12,24);period=(dates>='2015-01-01')&(dates<=cutoff)
        coverage=np.isfinite(raw[period,:,0]).mean(0);eligible=(coverage>=.70)&(mapping>=0)
        fit=pd.concat([annual[y].loc[(annual[y].target_date<=cutoff)&eligible[annual[y].station_index.to_numpy()]
            &annual[y].weather_history_complete_provisional,columns[:-1]] for y in range(2015,year)],ignore_index=True)
        seen=np.zeros(raw.shape[1],dtype=bool);seen[fit.station_index.unique()]=True
        f=annual[year];outer=f.loc[eligible[f.station_index.to_numpy()]&seen[f.station_index.to_numpy()]&f.weather_history_complete_provisional,columns[:-1]].copy()
        assert fit.target_date_index.max()<outer.target_date_index.min()-7
        fit['split']='fit';outer['split']='oof';cohort=pd.concat([fit,outer],ignore_index=True)
        path=directory/'cohort.parquet'
        if path.exists():pd.testing.assert_frame_equal(cohort,pd.read_parquet(path))
        else:cohort.to_parquet(path,index=False)
        pd.DataFrame(dict(station_index=np.arange(raw.shape[1]),past_coverage=coverage,eligible=eligible,seen=seen)).to_csv(directory/'past_eligibility.csv',index=False)
        for lag in range(1,8):used[cohort.target_date_index.to_numpy()-lag,cohort.station_index.to_numpy()]=True
        counts.append(dict(year=year,cutoff=str(cutoff.date()),fit_rows=len(fit),oof_rows=len(outer),fit_stations=int(fit.station.nunique()),oof_stations=int(outer.station.nunique())))
    pd.DataFrame(counts).to_csv(OUTPUT/'fold_counts.csv',index=False)
    feature_path=EXT/'hour_features.npy';marker=EXT/'completion.json'
    if marker.exists():assert fingerprint(feature_path)==json.loads(marker.read_text(encoding='utf-8'))['feature_sha256']
    else:
        old=np.load(OLD_HOUR/'hour_features.npy',mmap_mode='r')
        temp=EXT/'hour_features.partial.npy';new=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=old.shape);new[:]=old
        old_sources=pd.read_csv(OLD_HOUR/'source_manifest.csv');known=pd.DatetimeIndex(pd.to_datetime(old_sources.date))
        needed=np.flatnonzero(used.any(1));extra=needed[~dates[needed].isin(known)]
        manifest=pd.read_csv(DATA/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date);manifest=manifest.set_index('date')
        codes=pd.Index(pd.read_csv(DATA/'tensor_stations.csv').station);records=[]
        for day in extra:
            date=dates[day];entry=manifest.loc[date];assert entry.status=='ok'
            content=(SOURCE/entry.source).read_bytes();assert fingerprint(SOURCE/entry.source)==entry.sha256
            frame,stations,qc=parse_source(pm_only(content));features,daily,n,flags=extract_frame(frame,stations,date)
            s=codes.get_indexer(stations);assert (s>=0).all();np.testing.assert_array_equal(daily,raw[day,s,0]);new[day,s]=features
            records.append(dict(date=str(date.date()),source=entry.source,sha256=entry.sha256))
        new.flush();del new;temp.replace(feature_path)
        check=np.load(feature_path,mmap_mode='r');np.testing.assert_array_equal(check[dates.isin(known)],old[dates.isin(known)])
        assert np.isfinite(check[used][:,0]).all()
        pd.DataFrame(records,columns=['date','source','sha256']).to_csv(EXT/'extra_source_checks.csv',index=False)
        write_json(marker,dict(status='complete',new_source_days=len(extra),feature_sha256=fingerprint(feature_path),old_processed_dates_unchanged=True))
    log('PREPARED six past-only OOF folds and verified hour-feature extension')


class LastFold:
    def __init__(self,year,fit_stats=False):
        self.directory=OUTPUT/f'fold_{year}';self.index=pd.read_parquet(self.directory/'cohort.parquet')
        end=int(self.index.target_date_index.max())+1
        self.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')[:end]
        met=np.load(DATA/'weather_daily_provisional.npy',mmap_mode='r')[:end]
        hour=np.load(EXT/'hour_features.npy',mmap_mode='r')[:end]
        train=self.index.loc[self.index.split.eq('fit')]
        if fit_stats:
            air,a=fit_transform(self.raw,train);weather,m=fit_transform(met,train[['target_date_index','weather_grid_index']].rename(columns={'weather_grid_index':'station_index'}))
            hnorm,h=fit_transform(hour,train);self.scale=float(train.label_pm25.std(ddof=0))
            for name,stats in [('air',dict(**a,target_scale=self.scale)),('weather',m),('hour',h)]:
                path=self.directory/f'preprocessor_{name}.npz'
                if path.exists():
                    saved=np.load(path)
                    for k,v in stats.items():np.testing.assert_array_equal(saved[k],v)
                else:np.savez(path,**stats)
        else:
            a=np.load(self.directory/'preprocessor_air.npz');m=np.load(self.directory/'preprocessor_weather.npz');h=np.load(self.directory/'preprocessor_hour.npz')
            self.scale=float(a['target_scale']);air=normalize(self.raw,a);weather=normalize(met,m);hnorm=normalize(hour,h)
        self.air=torch.from_numpy(air).cuda();self.weather=torch.from_numpy(weather).cuda();self.hour=torch.from_numpy(hnorm).cuda()
        del air,weather,hnorm;gc.collect()
        self.mask=torch.zeros(12,device='cuda');self.mask[[0,4,6,10]]=1
        self.days=torch.tensor(self.index.target_date_index.to_numpy(),device='cuda');self.stations=torch.tensor(self.index.station_index.to_numpy(),device='cuda')
        self.grids=torch.tensor(self.index.weather_grid_index.to_numpy(),device='cuda')
        origins=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origins.dayofyear/365.25),np.cos(2*np.pi*origins.dayofyear/365.25)],1),dtype=torch.float32,device='cuda')
        self.labels=self.index.label_pm25.to_numpy(dtype='float32');self.y=torch.tensor(self.labels/self.scale,device='cuda')
        self.high=torch.tensor(self.labels>75,device='cuda');self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device='cuda')
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device='cuda') for s in ['fit','oof']}

    def inputs(self,ids):
        return torch.cat([batch_inputs(self.air,self.weather,self.days[ids],self.stations[ids],self.grids[ids],True),
            gather(self.hour,self.days[ids],self.stations[ids])*self.mask],2)

    def predict(self,model):
        model.eval();parts=[]
        with torch.inference_mode():
            for ids in self.positions['oof'].split(2048):parts.append((model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])*self.scale).clamp_min(0).cpu().numpy())
        return np.concatenate(parts)


def fit(year,loss_kind):
    directory=OUTPUT/f'fold_{year}';marker=directory/f'{loss_kind}_completion.json'
    if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    study=LastFold(year,True);model=MatchedForecast(study.raw.shape[1],50).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[]
    for epoch in range(1,11):
        tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(42*100000+epoch)
        ids=study.positions['fit'][torch.randperm(len(study.positions['fit']),device='cuda',generator=rng)]
        num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
        for batch in ids.split(2048):
            optimizer.zero_grad(set_to_none=True);p=model(study.inputs(batch),study.stations[batch],study.season[batch],study.base[batch])
            w=torch.where(study.high[batch],2.,1.) if loss_kind=='W2' else torch.ones(len(batch),device='cuda')
            numerator=((p-study.y[batch]).square()*w).sum();denominator=w.sum();loss=numerator/denominator
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite OOF loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
        history.append(dict(epoch=epoch,fit_loss=float(num/den),seconds=time.perf_counter()-tick))
        pd.DataFrame(history).to_csv(directory/f'{loss_kind}_history.csv',index=False)
        log(f'OOF {year} {loss_kind} epoch={epoch}/10, no outer selection')
    path=directory/f'{loss_kind}_model.pt';torch.save(dict(state_dict=model.state_dict(),stations=study.raw.shape[1],input_features=50,year=year,loss=loss_kind,epoch=10,seed=42),path)
    p=study.predict(model);f=study.index.loc[study.index.split.eq('oof'),['station','station_index','target_date','target_date_index','label_pm25']].rename(columns={'label_pm25':'y'}).reset_index(drop=True)
    f['prediction']=p;f['underprediction']=f.y-f.prediction;f.to_parquet(directory/f'{loss_kind}_predictions.parquet',index=False)
    write_json(marker,dict(status='complete',year=year,loss=loss_kind,epochs=10,seed=42,checkpoint_sha256=fingerprint(path),metrics=score(f.y,f.prediction)))
    del model,optimizer,study;gc.collect();torch.cuda.empty_cache();log(f'COMPLETE OOF {year} {loss_kind}')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','fit','all'],default='all');args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    prepare()
    if args.stage=='prepare':return
    for year in YEARS:
        for loss in LOSSES:fit(year,loss)
    write_json(OUTPUT/'completion.json',dict(status='complete',models=12,fold_years=YEARS,seed=42,epochs=10))


if __name__=='__main__':main()
