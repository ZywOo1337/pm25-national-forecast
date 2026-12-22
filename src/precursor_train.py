"""Fixed same-width pure-monitor precursor information and loss controls."""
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
from national_gan import ROOT,DATA,BASE,SEEDS,normalize,fingerprint,write_json,stamp
from national_train import fit_transform,gather,score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_lds import fit_weights
from precursor_features import OUTPUT as FEATURES,OLD
from night_alarm_calibration import calibration_cut,operating
from report_national_comparison import ensemble

OUTPUT=ROOT/'results/precursor_information_v1'
METHODS=['BASE','PM10','REGION','BOTH','BASE_W2','BASE_LDS','BOTH_W2','BOTH_LDS']
SPLITS=['train','validation','development_test','development_2024']
WIDTH=74


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((FEATURES/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    sources=['src/precursor_train.py','src/precursor_features.py','src/national_train.py','src/national_matched_train.py',
             'src/national_evening_train.py','src/national_lds.py','PRECURSOR_INFORMATION_PROTOCOL.md']
    lock=dict(methods=METHODS,seeds=SEEDS,input_features=WIDTH,no_meteorology=True,no_augmentation=True,
        sources={p:fingerprint(ROOT/p) for p in sources},feature_completion_sha256=fingerprint(FEATURES/'completion.json'),
        feature_lock_sha256=fingerprint(FEATURES/'protocol_lock.json'),cohort_sha256=fingerprint(FEATURES/'cohort.parquet'),
        air_stats_sha256=fingerprint(BASE/'preprocessor_air.npz'),hour_stats_sha256=fingerprint(ROOT/'results/monitor_confirmation_v1/preprocessor_hour.npz'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    for name,source in [('preprocessor_air.npz',BASE/'preprocessor_air.npz'),
                        ('preprocessor_hour.npz',ROOT/'results/monitor_confirmation_v1/preprocessor_hour.npz')]:
        dest=OUTPUT/name
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)


class PrecursorStudy:
    def __init__(self,output=OUTPUT,fit_stats=False):
        self.output=output;torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        assert torch.cuda.is_available()
        self.index=pd.read_parquet(FEATURES/'cohort.parquet');self.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
        stats=np.load(output/'preprocessor_air.npz');self.scale=float(stats['target_scale'])
        self.air=torch.from_numpy(normalize(self.raw,stats)).cuda()
        self.days=torch.tensor(self.index.target_date_index.to_numpy(),device='cuda');self.stations=torch.tensor(self.index.station_index.to_numpy(),device='cuda')
        origin=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],1),dtype=torch.float32,device='cuda')
        self.labels=self.index.label_pm25.to_numpy(dtype='float32');self.y=torch.tensor(self.labels/self.scale,device='cuda')
        self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device='cuda')
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device='cuda') for s in SPLITS}
        self.high=torch.tensor(self.labels>75,device='cuda');self.active='BASE'
        hour=np.load(OLD/'hour_features.npy',mmap_mode='r');self.hour=torch.from_numpy(normalize(hour,np.load(output/'preprocessor_hour.npz'))).cuda()
        self.mask=torch.zeros(12,device='cuda');self.mask[[0,4,6,10]]=1
        train=self.index.loc[self.index.split.eq('train')]
        for name,file in [('pm10','pm10_features.npy'),('regional','regional_features.npy')]:
            raw=np.load(FEATURES/file,mmap_mode='r');path=output/f'preprocessor_{name}.npz'
            if fit_stats:
                values,st=fit_transform(raw,train)
                if path.exists():
                    saved=np.load(path)
                    for key,value in st.items():np.testing.assert_array_equal(value,saved[key])
                else:np.savez(path,**st)
            else:values=normalize(raw,np.load(path))
            setattr(self,name,torch.from_numpy(values).cuda());del values;gc.collect()
        weights,table,kernel=fit_weights(self.labels[self.positions['train'].cpu().numpy()])
        self.lds=torch.tensor(weights,device='cuda')
        path=output/'training_lds_weights.npy'
        if path.exists():np.testing.assert_array_equal(np.load(path),weights)
        else:np.save(path,weights)
        if fit_stats:table.to_csv(output/'label_density_weights.csv',index=False);np.save(output/'lds_kernel.npy',kernel)

    def inputs(self,ids):
        air=gather(self.air,self.days[ids],self.stations[ids]);zeros=lambda n:torch.zeros(len(ids),7,n,device='cuda')
        arm=self.active.split('_')[0]
        h=gather(self.hour,self.days[ids],self.stations[ids])*self.mask
        p=gather(self.pm10,self.days[ids],self.stations[ids]) if arm in ['PM10','BOTH'] else zeros(12)
        r=gather(self.regional,self.days[ids],self.stations[ids]) if arm in ['REGION','BOTH'] else zeros(12)
        return torch.cat([air,zeros(26),h,p,r],2)

    def predict(self,model,split):
        model.eval();parts=[]
        with torch.inference_mode():
            for ids in self.positions[split].split(2048):
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                parts.append((p*self.scale).clamp_min(0).cpu().numpy())
        return np.concatenate(parts)

    def save_predictions(self,method,seed,split,p):
        f=self.index.loc[self.index.split.eq(split),['station','target_date']].copy()
        f['y']=self.labels[self.index.split.eq(split)];f['prediction']=p
        f.to_parquet(self.output/f'{method}_{seed}_{split}.parquet',index=False)
        return score(f.y,p)

    def fit(self,method,seed):
        marker=self.output/f'{method}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
        self.active=method;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],WIDTH).cuda();init=initial_hash(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        path=self.output/f'{method}_{seed}_history.csv';checkpoint=self.output/f'{method}_{seed}.pt'
        if path.exists():shutil.copy2(path,self.output/f'{method}_{seed}_interrupted_{int(time.time())}.csv')
        history=[];best=float('inf');best_epoch=0;train=self.positions['train']
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(train),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
            for positions in order.split(2048):
                ids=train[positions];optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids]);error=(p-self.y[ids]).square()
                w=self.lds[positions] if method.endswith('_LDS') else (torch.where(self.high[ids],2.,1.) if method.endswith('_W2') else torch.ones(len(ids),device='cuda'))
                numerator=(error*w).sum();denominator=w.sum();loss=numerator/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite precursor loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
            p=self.predict(model,'validation');m=score(self.labels[self.index.split.eq('validation')],p)
            if m['selection_score']<best-.001:
                best=m['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=WIDTH,hidden=48,
                    method=method,seed=seed,epoch=epoch,initial_sha256=init,no_meteorology=True,no_augmentation=True),checkpoint)
            history.append(dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**m))
            pd.DataFrame(history).to_csv(path,index=False)
            log(f'{method} seed={seed} epoch={epoch} val={m["RMSE"]:.3f}/{m["RMSE_high"]:.3f},best={best_epoch},seconds={history[-1]["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        val=self.save_predictions(method,seed,'validation',self.predict(model,'validation'));np.testing.assert_allclose(val['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',method=method,seed=seed,best_epoch=best_epoch,epochs_run=len(history),all_real_rows=len(train),n_extra=0,
            initial_sha256=init,checkpoint_sha256=fingerprint(checkpoint),validation=val,parameter_count=sum(p.numel() for p in model.parameters())))
        del model,optimizer;torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','all'],default='all');parser.add_argument('--wait-for-features',action='store_true');args=parser.parse_args()
    if args.wait_for_features:
        while not (FEATURES/'completion.json').exists():time.sleep(20)
    prepare();study=PrecursorStudy(fit_stats=True)
    if args.stage=='prepare':return
    for seed in SEEDS:
        for method in METHODS:study.fit(method,seed)
    choices=[]
    for seed in SEEDS:
        infos=[json.loads((OUTPUT/f'{m}_{seed}.json').read_text(encoding='utf-8')) for m in METHODS]
        assert len({i['initial_sha256'] for i in infos})==1
        for i in infos:choices.append(dict(method=i['method'],seed=seed,best_epoch=i['best_epoch'],validation=i['validation'],checkpoint_sha256=i['checkpoint_sha256']))
    cuts=[]
    for method in METHODS:
        val_frames=[pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS]
        for seed,frame in zip(SEEDS+['ensemble'],val_frames+[ensemble(val_frames)]):
            for q in [.01,.02,.05]:cuts.append(dict(method=method,seed=str(seed),nominal_validation_FPR=q,prediction_cut=calibration_cut(frame.y,frame.prediction,q)))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices,validation_alarm_cuts=cuts,
        note='2023/2024 already viewed; development only',protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
    else:write_json(path,frozen)
    if args.stage=='train':return
    for c in choices:
        method,seed=c['method'],c['seed'];study.active=method
        state=torch.load(OUTPUT/f'{method}_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(study.raw.shape[1],WIDTH).cuda();model.load_state_dict(state['state_dict'])
        for split in ['development_test','development_2024']:study.save_predictions(method,seed,split,study.predict(model,split))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=24,input_features=WIDTH,development_years=[2023,2024],no_GAN=True))
    log('PRECURSOR MODEL STUDY COMPLETE')


if __name__=='__main__':main()
