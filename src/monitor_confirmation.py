"""Frozen pure-monitor information/balancing controls and one-pass unseen-period review."""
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
from national_gan import ROOT,DATA,BASE,SEEDS,Study,normalize,fingerprint,write_json,stamp
from national_evening_features import OUTPUT as OLD_HOUR,pm_only,extract_frame
from national_preprocess import SOURCE,parse_source
from national_train import fit_transform,gather,score
from national_matched_train import MatchedForecast,batch_inputs
from national_evening_train import initial_hash
from national_lds import fit_weights

OUTPUT=ROOT/'results/monitor_confirmation_v1'
EXT=ROOT/'data/monitor_confirmation_v1'
KINDS=['PAD','LAST','WEIGHT2','LDS','ALL_ROS','ROW_ROS','EPISODE_ROS']


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);EXT.mkdir(parents=True,exist_ok=True)
    sources=['src/monitor_confirmation.py','src/national_evening_features.py','src/national_preprocess.py',
        'src/national_train.py','src/national_matched_train.py','src/national_lds.py','MONITOR_CONFIRMATION_PROTOCOL.md']
    lock=dict(seeds=SEEDS,kinds=KINDS,confirm_start='2024-01-01',confirm_end='2024-10-26',no_meteorology=True,
        sources={p:fingerprint(ROOT/p) for p in sources},cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        old_hour_sha256=fingerprint(OLD_HOUR/'hour_features.npy'),raw_pm_sha256=fingerprint(DATA/'pollutant_daily.npy'),
        source_manifest_sha256=fingerprint(DATA/'source_manifest.csv'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    main=pd.read_parquet(BASE/'cohort.parquet');raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    stations=np.sort(main.loc[main.split.eq('train'),'station_index'].unique())
    observed=np.isfinite(raw[:,:,0]);cumulative=np.r_[np.zeros((1,raw.shape[1]),dtype='int32'),np.cumsum(observed,0,dtype='int32')]
    history=np.zeros_like(observed);history[7:]=(cumulative[7:len(dates)]-cumulative[:len(dates)-7])==7
    allowed=np.zeros(raw.shape[1],dtype=bool);allowed[stations]=True
    period=(dates>=lock['confirm_start'])&(dates<=lock['confirm_end'])
    day,station=np.nonzero(observed&history&allowed[None]&period[:,None])
    codes=pd.Index(pd.read_csv(DATA/'tensor_stations.csv').station)
    confirm=pd.DataFrame(dict(station=codes.to_numpy()[station],station_index=station,target_date=dates[day],target_date_index=day,label_pm25=raw[day,station,0],split='confirmation'))
    grid=np.load(DATA/'station_to_weather_grid.npy');confirm['weather_grid_index']=grid[station]
    assert not confirm.duplicated(['station','target_date']).any() and set(station).issubset(set(stations))
    assert (confirm.target_date>main.target_date.max()).all()
    combined=pd.concat([main,confirm],ignore_index=True);path=EXT/'cohort.parquet'
    if path.exists():pd.testing.assert_frame_equal(combined,pd.read_parquet(path))
    else:combined.to_parquet(path,index=False)
    feature_path=EXT/'hour_features.npy';marker=EXT/'features_complete.json'
    if marker.exists():assert fingerprint(feature_path)==json.loads(marker.read_text(encoding='utf-8'))['feature_sha256']
    else:
        old=np.load(OLD_HOUR/'hour_features.npy',mmap_mode='r');temp=EXT/'hour_features.partial.npy'
        new=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=old.shape);new[:]=old
        needed=np.zeros(len(dates),dtype=bool)
        for lag in range(1,8):needed[day-lag]=True
        known=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(OLD_HOUR/'source_manifest.csv').date))
        extra=np.flatnonzero(needed&~dates.isin(known))
        manifest=pd.read_csv(DATA/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date);manifest=manifest.set_index('date')
        checks=[]
        for number,d in enumerate(extra,1):
            date=dates[d];entry=manifest.loc[date];assert entry.status=='ok'
            content=(SOURCE/entry.source).read_bytes();assert fingerprint(SOURCE/entry.source)==entry.sha256
            frame,source_codes,qc=parse_source(pm_only(content));features,daily,n,flags=extract_frame(frame,source_codes,date)
            s=codes.get_indexer(source_codes);assert (s>=0).all();np.testing.assert_array_equal(daily,raw[d,s,0]);new[d,s]=features
            checks.append(dict(date=str(date.date()),source=entry.source,sha256=entry.sha256))
            if number%100==0:log(f'Confirmation history extraction {number}/{len(extra)}; no model error viewing')
        new.flush();del new;temp.replace(feature_path)
        check=np.load(feature_path,mmap_mode='r');np.testing.assert_array_equal(check[dates.isin(known)],old[dates.isin(known)])
        for lag in range(1,8):assert np.isfinite(check[day-lag,station,0]).all()
        pd.DataFrame(checks,columns=['date','source','sha256']).to_csv(EXT/'new_source_checks.csv',index=False)
        write_json(marker,dict(status='complete',new_days=len(extra),feature_sha256=fingerprint(feature_path),old_dates_preserved=True))
    write_json(EXT/'cohort_metadata.json',dict(status='complete',confirmation_rows=len(confirm),confirmation_stations=int(confirm.station.nunique()),
        confirm_start=lock['confirm_start'],confirm_end=lock['confirm_end'],no_future_weather=True,
        eligibility='fixed seen training-station set + target/7-day valid PM2.5; no2024-error selection'))
    log('PURE-MONITOR CONFIRMATION COHORT PREPARED; predictions remain sealed until all choices freeze')


class MonitorStudy(Study):
    def __init__(self,output,fit_stats=False):
        # Base preprocessors are past-only and cohort remains identical; weather never enters this model.
        super().__init__(output)
        self.index=pd.read_parquet(EXT/'cohort.parquet');self.days=torch.tensor(self.index.target_date_index.to_numpy(),device='cuda')
        self.stations=torch.tensor(self.index.station_index.to_numpy(),device='cuda');self.grids=torch.tensor(self.index.weather_grid_index.to_numpy(),device='cuda')
        origin=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],1),dtype=torch.float32,device='cuda')
        self.labels=self.index.label_pm25.to_numpy(dtype='float32');self.y=torch.tensor(self.labels/self.scale,device='cuda')
        self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device='cuda')
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device='cuda') for s in ['train','validation','development_test','confirmation']}
        raw=np.load(EXT/'hour_features.npy',mmap_mode='r');train=self.index.loc[self.index.split.eq('train')]
        if fit_stats:
            values,stats=fit_transform(raw,train);path=output/'preprocessor_hour.npz'
            if path.exists():
                saved=np.load(path)
                for k,v in stats.items():np.testing.assert_array_equal(saved[k],v)
            else:np.savez(path,**stats)
        else:values=normalize(raw,np.load(output/'preprocessor_hour.npz'))
        self.hour=torch.from_numpy(values).cuda();self.mask=torch.zeros(12,device='cuda');self.mask[[0,4,6,10]]=1
        w,table,kernel=fit_weights(self.labels[self.positions['train'].cpu().numpy()]);self.lds=torch.tensor(w,device='cuda')
        np.save(output/'training_lds_weights.npy',w);table.to_csv(output/'label_density_weights.csv',index=False)
        self.high=torch.tensor(self.labels>75,device='cuda');self.active='LAST'
        del values;gc.collect()

    def inputs(self,ids):
        air=gather(self.air,self.days[ids],self.stations[ids]);zero=torch.zeros(len(ids),7,26,device='cuda')
        h=torch.zeros(len(ids),7,12,device='cuda') if self.active=='PAD' else gather(self.hour,self.days[ids],self.stations[ids])*self.mask
        return torch.cat([air,zero,h],2)

    def fit_method(self,kind,seed):
        marker=self.output/f'{kind}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
        self.active=kind
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],50).cuda();init=initial_hash(model);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        train=self.positions['train'];n_real=len(train);extra=0
        if kind.endswith('ROS'):
            anchor=torch.tensor(np.load(self.output/f'{kind}_anchors_{seed}.npy'),device='cuda');ids_all=torch.cat([train,anchor]);extra=len(anchor)
        else:ids_all=train
        checkpoint=self.output/f'{kind}_{seed}.pt';history=[];path=self.output/f'{kind}_{seed}_history.csv';best=float('inf');best_epoch=0
        if path.exists():shutil.copy2(path,self.output/f'{kind}_{seed}_interrupted_{int(time.time())}.csv')
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(ids_all),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
            for positions in order.split(2048):
                ids=ids_all[positions];optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids]);error=(p-self.y[ids]).square()
                if kind=='WEIGHT2':w=torch.where(self.high[ids],2.,1.)
                elif kind=='LDS':w=self.lds[positions]
                else:w=torch.ones(len(ids),device='cuda')
                numerator=(error*w).sum();denominator=w.sum();loss=numerator/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite monitor loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
            p=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],p)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=50,seed=seed,kind=kind,
                    epoch=epoch,initial_sha256=init,no_meteorology=True),checkpoint)
            history.append(dict(epoch=epoch,fit_loss=float(num/den),seconds=time.perf_counter()-tick,**metrics));pd.DataFrame(history).to_csv(path,index=False)
            log(f'Monitor {kind} seed={seed} epoch={epoch},2022={metrics["RMSE"]:.3f}/{metrics["RMSE_high"]:.3f}, best={best_epoch}; confirmation unopened')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        val=self.save_predictions(kind,seed,'validation',self.predict(model,'validation'));np.testing.assert_allclose(val['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',kind=kind,seed=seed,best_epoch=best_epoch,epochs_run=len(history),n_extra=extra,
            initial_sha256=init,validation=val,checkpoint_sha256=fingerprint(checkpoint)))
        del model,optimizer;torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','confirm','all'],default='all');args=parser.parse_args()
    prepare()
    balance=ROOT/'results/national_last_balancing_v1'
    for seed in SEEDS:
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            source=balance/f'{kind}_anchors_{seed}.npy';dest=OUTPUT/source.name
            if dest.exists():assert fingerprint(dest)==fingerprint(source)
            else:shutil.copy2(source,dest)
    if args.stage=='prepare':return
    study=MonitorStudy(OUTPUT,True)
    if args.stage in ['train','all']:
        for seed in SEEDS:
            for kind in KINDS:study.fit_method(kind,seed)
        choices=[]
        for seed in SEEDS:
            infos=[json.loads((OUTPUT/f'{k}_{seed}.json').read_text(encoding='utf-8')) for k in KINDS]
            assert len({i['initial_sha256'] for i in infos})==1
            for i in infos:choices.append(dict(kind=i['kind'],seed=seed,best_epoch=i['best_epoch'],validation=i['validation']))
        frozen=dict(status='frozen_before_confirmation_predictions',choices=choices,protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
        path=OUTPUT/'selection.json'
        if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
        else:write_json(path,frozen)
    if args.stage=='train':return
    if (OUTPUT/'confirmation_exposure.json').exists():
        assert json.loads((OUTPUT/'confirmation_exposure.json').read_text(encoding='utf-8'))['status']=='complete'
        log('Kept completed one-pass confirmation; no re-selection');return
    choices=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))['choices']
    write_json(OUTPUT/'confirmation_started.json',dict(started_at=stamp(),selection_sha256=fingerprint(OUTPUT/'selection.json'),warning='After this evaluation2024is viewed; no tuning on it'))
    for choice in choices:
        kind,seed=choice['kind'],choice['seed'];study.active=kind
        state=torch.load(OUTPUT/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(state['stations'],50).cuda();model.load_state_dict(state['state_dict'])
        for split in ['development_test','confirmation']:study.save_predictions(kind,seed,split,study.predict(model,split))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'confirmation_exposure.json',dict(status='complete',first_evaluated_at=stamp(),model_count=21,
        note='2024 Jan1-Oct26 no longer unviewed; complete methods reported, no test-driven adjustments'))
    log('ONE-PASS PURE-MONITOR CONFIRMATION COMPLETE')


if __name__=='__main__':main()
