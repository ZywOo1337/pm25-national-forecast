"""Conditional recurrent GAN and matched oversampling controls for national PM2.5."""
import argparse
import hashlib
import json
import random
import shutil
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from national_train import ROOT, DATA, gather, score
from national_matched_train import MatchedForecast, batch_inputs

BASE=ROOT/'results/national_matched_v1'
SEEDS=[42,123,2026]

def stamp():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')

def fingerprint(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def normalize(raw,stats):
    missing=~np.isfinite(raw)
    clean=(np.where(missing,stats['median'],raw)-stats['mean'])/stats['std']
    return np.concatenate([clean,missing.astype('float32')],axis=-1).astype('float32')

class Context(nn.Module):
    def __init__(self,stations,clusters):
        super().__init__(); self.station=nn.Embedding(stations,8); self.cluster=nn.Embedding(clusters,8)
    def forward(self,station,cluster,season,high,weather):
        metadata=torch.cat([self.station(station),self.cluster(cluster),season,high[:,None]],dim=1)
        # Only seven observed past days: repeat day 7 for the label step, never read future weather.
        met=torch.cat([weather,weather[:,-1:]],dim=1)
        return torch.cat([met,metadata[:,None].expand(-1,8,-1)],dim=2)

class SequenceGenerator(nn.Module):
    def __init__(self,stations,clusters,mean,std,high_scale):
        super().__init__(); self.context=Context(stations,clusters)
        self.lstm=nn.LSTM(48,48,batch_first=True); self.head=nn.Linear(48,6)
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
        self.register_buffer('high_scale',torch.tensor(float(high_scale)))
    def forward(self,noise,station,cluster,season,high,weather):
        cond=self.context(station,cluster,season,high,weather)
        sequence,_=self.lstm(torch.cat([noise,cond],dim=2)); output=self.head(sequence)
        raw_log=nn.functional.softplus(output*self.std+self.mean)
        # Conditional support for the GENERATED label, never supplied to the forecast network.
        label=torch.where(high.bool(),75+nn.functional.softplus(output[:,-1,0])*self.high_scale,
                          75*torch.sigmoid(output[:,-1,0]))
        last=raw_log[:,-1].clone(); last[:,0]=torch.log1p(label)
        raw_log=torch.cat([raw_log[:,:-1],last[:,None]],dim=1)
        return (raw_log-self.mean)/self.std
    def inverse(self,z): return torch.expm1(z*self.std+self.mean)

class SequenceDiscriminator(nn.Module):
    def __init__(self,stations,clusters):
        super().__init__(); self.context=Context(stations,clusters)
        self.lstm=nn.LSTM(38,64,batch_first=True); self.head=nn.Linear(64,1)
    def forward(self,sequence,station,cluster,season,high,weather):
        cond=self.context(station,cluster,season,high,weather)
        h,_=self.lstm(torch.cat([sequence,cond],dim=2))
        return self.head(h.mean(dim=1)).squeeze(-1)

def statistical_penalty(fake,real):
    # Distribution/temporal stabilization, not a physical/chemical law.
    result=(fake.mean((0,1))-real.mean((0,1))).square().mean()
    result=result+(fake.std((0,1),unbiased=False)-real.std((0,1),unbiased=False)).square().mean()
    a=fake[:,1:]-fake[:,:-1]; b=real[:,1:]-real[:,:-1]
    return result+(a.std((0,1),unbiased=False)-b.std((0,1),unbiased=False)).square().mean()

class Study:
    def __init__(self,output):
        self.output=output; self.cache=output/'cache'; self.cache.mkdir(exist_ok=True)
        torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        assert torch.cuda.is_available(); self.device=torch.device('cuda')
        self.index=pd.read_parquet(BASE/'cohort.parquet')
        self.stats=np.load(BASE/'preprocessor_air.npz'); self.met_stats=np.load(BASE/'preprocessor_weather.npz')
        self.scale=float(self.stats['target_scale'])
        self.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
        self.air=torch.from_numpy(normalize(self.raw,self.stats)).cuda()
        self.weather=torch.from_numpy(normalize(np.load(DATA/'weather_daily_provisional.npy',mmap_mode='r'),self.met_stats)).cuda()
        self.days=torch.tensor(self.index.target_date_index.to_numpy(),device=self.device)
        self.stations=torch.tensor(self.index.station_index.to_numpy(),device=self.device)
        self.grids=torch.tensor(self.index.weather_grid_index.to_numpy(),device=self.device)
        origins=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origins.dayofyear/365.25),np.cos(2*np.pi*origins.dayofyear/365.25)],axis=1),dtype=torch.float32,device=self.device)
        self.labels=self.index.label_pm25.to_numpy(dtype='float32')
        self.y=torch.tensor(self.labels/self.scale,device=self.device)
        self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device=self.device)
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device=self.device) for s in ['train','validation','development_test']}
    def log(self,message):
        line=stamp()+' '+message; print(line,flush=True)
        with (self.output/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
    def inputs(self,ids):
        return batch_inputs(self.air,self.weather,self.days[ids],self.stations[ids],self.grids[ids],True)
    def joint_raw(self,ids):
        # Includes the target only for joint GAN training; predictor inputs remain first 7 days.
        days=self.index.target_date_index.to_numpy()[ids]; stations=self.index.station_index.to_numpy()[ids]
        raw=self.raw[days[:,None]-np.arange(7,-1,-1),stations[:,None]]
        return np.where(np.isfinite(raw),raw,self.stats['median']).astype('float32')
    def descriptors(self,ids):
        x=self.inputs(ids)
        return torch.cat([x[:,-1,:6],x[:,:,:6].mean(1),
                          (x[:,-1,0]-x[:,0,0])[:,None],x[:,:,0].std(1,unbiased=False)[:,None],
                          x[:,-1,12:25],self.season[ids]],dim=1)
    def prepare(self):
        marker=self.cache/'metadata.json'
        if marker.exists(): return json.loads(marker.read_text(encoding='utf-8'))
        rng=np.random.default_rng(42); train=self.positions['train'].cpu().numpy()
        high=train[self.labels[train]>75]; normal=train[self.labels[train]<=75]
        assert len(high)>70000 and len(normal)>70000
        # Representative training pool, with disjoint training-period diagnostic anchors.
        h=rng.choice(high,size=65536+4096,replace=False); n=rng.choice(normal,size=65536+4096,replace=False)
        pool=np.concatenate([h[:65536],n[:65536]]); rng.shuffle(pool)
        diagnostic=np.concatenate([h[65536:],n[65536:]])
        assert self.index.iloc[pool].split.eq('train').all()
        assert not np.intersect1d(pool,diagnostic).size
        real=self.joint_raw(pool); assert np.isfinite(real).all() and (real>=0).all()
        logreal=np.log1p(real); mean=logreal.mean((0,1),dtype='float64').astype('float32')
        std=logreal.std((0,1),dtype='float64').astype('float32'); std=np.maximum(std,1e-6)
        np.save(self.cache/'gan_pool_ids.npy',pool); np.save(self.cache/'diagnostic_ids.npy',diagnostic)
        np.save(self.cache/'gan_real_z.npy',((logreal-mean)/std).astype('float32'))
        np.savez(self.cache/'gan_preprocessor.npz',mean=mean,std=std,
                 high_scale=float(self.labels[high].std(ddof=0)))
        descriptors=[]
        for chunk in np.array_split(pool,32): descriptors.append(self.descriptors(torch.tensor(chunk,device=self.device)).cpu().numpy())
        descriptors=np.concatenate(descriptors)
        # AP on 1,024 training representatives: exact all-window AP would require an O(N^2) matrix.
        representative=np.concatenate([rng.choice(np.flatnonzero(self.labels[pool]>75),512,replace=False),rng.choice(np.flatnonzero(self.labels[pool]<=75),512,replace=False)])
        scaler=StandardScaler().fit(descriptors[representative]); standardized=scaler.transform(descriptors)
        fitted=None
        for damping,max_iter in [(.9,500),(.95,1000)]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                ap=AffinityPropagation(damping=damping,max_iter=max_iter,convergence_iter=30,random_state=42).fit(standardized[representative])
            if not any(issubclass(w.category,ConvergenceWarning) for w in caught) and len(ap.cluster_centers_indices_)>1:
                fitted=ap;break
        assert fitted is not None,'AP did not converge; no silent fallback'
        centers=fitted.cluster_centers_; clusters=fitted.predict(standardized)
        np.save(self.cache/'gan_pool_clusters.npy',clusters)
        np.savez(self.cache/'cluster_parameters.npz',mean=scaler.mean_,std=scaler.scale_,centers=centers,representative_pool_indices=representative)
        pd.DataFrame({'pool_index':np.arange(len(pool)),'cohort_index':pool,'cluster':clusters,'station':self.index.iloc[pool].station.to_numpy(),'target_date':self.index.iloc[pool].target_date.to_numpy(),'high':self.labels[pool]>75}).to_parquet(self.cache/'gan_pool_inventory.parquet',index=False)
        meta=dict(status='complete',real_gan_pool=len(pool),diagnostic_anchors=len(diagnostic),clusters=len(centers),
                  cluster_method='AP on 1024 training representatives then nearest-exemplar assignment; not all-window AP',
                  descriptor='7-day air last/mean/trend/std, last past weather13, season2; excludes target value',
                  damping=damping,iterations=int(fitted.n_iter_),pool_station_codes=int(self.index.iloc[pool].station.nunique()),
                  cutoff=str(self.index.iloc[pool].target_date.max()),gan_pool_sha256=fingerprint(self.cache/'gan_pool_ids.npy'))
        write_json(marker,meta);self.log(f'Prepared GAN pool={len(pool)}, stations={meta["pool_station_codes"]}, AP clusters={len(centers)}')
        return meta
    def gan_conditions(self):
        pool=np.load(self.cache/'gan_pool_ids.npy'); ids=torch.tensor(pool,device=self.device)
        return (pool,torch.from_numpy(np.load(self.cache/'gan_real_z.npy')).cuda(),
                self.stations[ids],torch.tensor(np.load(self.cache/'gan_pool_clusters.npy'),device=self.device),
                self.season[ids],torch.tensor((self.labels[pool]>75).astype('float32'),device=self.device),
                gather(self.weather,self.days[ids],self.grids[ids])[:,:,:13])
    def fit_gan(self,seed,epochs=60):
        marker=self.output/f'gan_{seed}.json'
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['status']=='complete':
            self.log(f'Kept completed GAN seed={seed}');return
        meta=json.loads((self.cache/'metadata.json').read_text(encoding='utf-8'))
        stats=np.load(self.cache/'gan_preprocessor.npz')
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        pool,real,station,cluster,season,high,weather=self.gan_conditions()
        g=SequenceGenerator(self.raw.shape[1],meta['clusters'],stats['mean'],stats['std'],stats['high_scale']).cuda()
        d=SequenceDiscriminator(self.raw.shape[1],meta['clusters']).cuda()
        og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9)); od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        last=self.output/f'gan_{seed}_last.pt'; history=[]; start_epoch=1
        if last.exists():
            state=torch.load(last,map_location='cuda',weights_only=True)
            g.load_state_dict(state['g']);d.load_state_dict(state['d']);og.load_state_dict(state['og']);od.load_state_dict(state['od'])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
            history=pd.read_csv(self.output/f'gan_{seed}_history.csv').to_dict('records');history=history[:state['epoch']]
            start_epoch=state['epoch']+1;self.log(f'Resumed GAN seed={seed} at epoch={start_epoch}')
        criterion=nn.BCEWithLogitsLoss(); torch.cuda.reset_peak_memory_stats()
        for epoch in range(start_epoch,epochs+1):
            tick=time.perf_counter();g.train();d.train(); order=torch.randperm(len(pool),device=self.device)
            total_d=0.;total_g=0.;total_stat=0.;steps=0
            for ids in order.split(512):
                args=(station[ids],cluster[ids],season[ids],high[ids],weather[ids])
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                fake=g(torch.randn(len(ids),8,16,device=self.device),*args)
                loss_d=criterion(d(real[ids],*args),torch.ones(len(ids),device=self.device)) + criterion(d(fake.detach(),*args),torch.zeros(len(ids),device=self.device))
                loss_d.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True)
                fake=g(torch.randn(len(ids),8,16,device=self.device),*args)
                stat=statistical_penalty(fake,real[ids])
                loss_g=criterion(d(fake,*args),torch.ones(len(ids),device=self.device))+.1*stat
                if not torch.isfinite(loss_g+loss_d): raise RuntimeError('Nonfinite GAN objective')
                loss_g.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step()
                total_d+=float(loss_d.detach());total_g+=float(loss_g.detach());total_stat+=float(stat.detach());steps+=1
            row=dict(epoch=epoch,discriminator_loss=total_d/steps,generator_loss=total_g/steps,statistical_penalty=total_stat/steps,seconds=time.perf_counter()-tick,gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
            history.append(row);pd.DataFrame(history).to_csv(self.output/f'gan_{seed}_history.csv',index=False)
            temporary=last.with_suffix('.tmp.pt')
            torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,
                            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),temporary)
            temporary.replace(last)
            self.log(f'GAN seed={seed} epoch={epoch}/{epochs} D={row["discriminator_loss"]:.3f} G={row["generator_loss"]:.3f} stat={row["statistical_penalty"]:.3f} seconds={row["seconds"]:.1f}')
        torch.save(dict(state_dict=g.state_dict(),stations=self.raw.shape[1],clusters=meta['clusters'],mean=stats['mean'].tolist(),std=stats['std'].tolist(),high_scale=float(stats['high_scale']),seed=seed,epochs=epochs),self.output/f'generator_{seed}.pt')
        write_json(marker,dict(status='complete',seed=seed,epochs=epochs,real_windows=len(pool),pretraining='No forecaster or evaluation labels used',physical_priors=False))
        del g,d,og,od,real;torch.cuda.empty_cache()
    def generate(self,seed):
        marker=self.output/f'synthetic_{seed}.json'
        if marker.exists(): return
        saved=torch.load(self.output/f'generator_{seed}.pt',map_location='cuda',weights_only=True)
        g=SequenceGenerator(saved['stations'],saved['clusters'],saved['mean'],saved['std'],saved['high_scale']).cuda();g.load_state_dict(saved['state_dict']);g.eval()
        pool,real,station,cluster,season,high,weather=self.gan_conditions()
        count=int(np.ceil(len(self.positions['train'])*.10))
        rng=np.random.default_rng(seed+10000); selected=rng.choice(np.flatnonzero(self.labels[pool]>75),count,replace=True)
        anchor=pool[selected]; np.save(self.output/f'synthetic_{seed}_anchor_ids.npy',anchor)
        noise_rng=torch.Generator(device=self.device).manual_seed(seed+20000)
        fake=np.lib.format.open_memmap(self.output/f'synthetic_{seed}_joint.npy',mode='w+',dtype='float32',shape=(count,8,6))
        with torch.inference_mode():
            for start in range(0,count,2048):
                ids=torch.tensor(selected[start:start+2048],device=self.device)
                z=g(torch.randn(len(ids),8,16,device=self.device,generator=noise_rng),station[ids],cluster[ids],season[ids],high[ids],weather[ids])
                values=g.inverse(z).cpu().numpy()
                assert np.isfinite(values).all() and (values>=0).all() and (values[:,-1,0]>75).all()
                fake[start:start+len(ids)]=values
        fake.flush();write_json(marker,dict(status='complete',seed=seed,count=count,anchor_split='train only',joint_shape=[count,8,6],label='generated last-step PM2.5; not copied anchor label',physical_priors=False,
                                           synthetic_sha256=fingerprint(self.output/f'synthetic_{seed}_joint.npy')))
        self.log(f'Generated {count} joint sequences seed={seed}');del g,real;torch.cuda.empty_cache()

    def predict(self,model,split):
        model.eval();chunks=[]
        with torch.inference_mode():
            for ids in self.positions[split].split(2048):
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                chunks.append((p*self.scale).clamp(min=0).cpu().numpy())
        return np.concatenate(chunks)
    def save_predictions(self,name,seed,split,p):
        f=self.index.loc[self.index.split.eq(split),['station','target_date']].copy()
        f['y']=self.labels[self.index.split.eq(split)];f['prediction']=p
        f.to_parquet(self.output/f'{name}_{seed}_{split}.parquet',index=False)
        return score(f.y,p)
    def synthetic_inputs(self,seed):
        anchor=torch.tensor(np.load(self.output/f'synthetic_{seed}_anchor_ids.npy'),device=self.device)
        joint=np.load(self.output/f'synthetic_{seed}_joint.npy',mmap_mode='r')
        history=torch.from_numpy(np.asarray(joint[:,:7]).copy()).cuda()
        original_air=gather(self.air,self.days[anchor],self.stations[anchor])
        missing=original_air[:,:,6:]
        median=torch.tensor(self.stats['median'],device=self.device)
        mean=torch.tensor(self.stats['mean'],device=self.device);std=torch.tensor(self.stats['std'],device=self.device)
        filled=torch.where(missing.bool(),median,history)
        air=torch.cat([(filled-mean)/std,missing],dim=2)
        x=torch.cat([air,gather(self.weather,self.days[anchor],self.grids[anchor])],dim=2)
        label=torch.tensor(np.asarray(joint[:,-1,0]).copy()/self.scale,device=self.device)
        base=history[:,-1,0]/self.scale
        return anchor,x,label,base
    def fit_candidate(self,seed,kind,ratio,anchor,fake_x,fake_y,fake_base):
        name=f'{kind}_{int(ratio*100):02d}';marker=self.output/f'{name}_{seed}.json'
        if marker.exists():
            info=json.loads(marker.read_text(encoding='utf-8'))
            if info['status']=='complete':self.log(f'Kept completed {name} seed={seed}');return info
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],38).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        n_real=len(self.positions['train']);n_extra=int(np.ceil(n_real*ratio))
        checkpoint=self.output/f'{name}_{seed}.pt'; history_path=self.output/f'{name}_{seed}_history.csv'
        if history_path.exists():shutil.copy2(history_path,self.output/f'{name}_{seed}_interrupted_history_{int(time.time())}.csv')
        best=float('inf');best_epoch=0;history=[];started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        self.log(f'Forecast training {name} seed={seed}; all real={n_real}, extra high={n_extra}')
        for epoch in range(1,31):
            tick=time.perf_counter();model.train()
            generator=torch.Generator(device=self.device).manual_seed(seed*100000+epoch)
            order=torch.randperm(n_real+n_extra,device=self.device,generator=generator)
            loss_sum=torch.zeros((),device=self.device)
            for batch in order.split(2048):
                is_real=batch<n_real; nr=int(is_real.sum()); nf=len(batch)-nr
                x=torch.empty(len(batch),7,38,device=self.device)
                station=torch.empty(len(batch),dtype=torch.int64,device=self.device)
                season=torch.empty(len(batch),2,device=self.device)
                y=torch.empty(len(batch),device=self.device);base=torch.empty_like(y)
                if nr:
                    ids=self.positions['train'][batch[is_real]]
                    x[is_real]=self.inputs(ids);station[is_real]=self.stations[ids];season[is_real]=self.season[ids]
                    y[is_real]=self.y[ids];base[is_real]=self.base[ids]
                if nf:
                    synthetic_ids=batch[~is_real]-n_real;ids=anchor[synthetic_ids]
                    station[~is_real]=self.stations[ids];season[~is_real]=self.season[ids]
                    if kind=='ROS':
                        x[~is_real]=self.inputs(ids);y[~is_real]=self.y[ids];base[~is_real]=self.base[ids]
                    else:
                        x[~is_real]=fake_x[synthetic_ids];y[~is_real]=fake_y[synthetic_ids];base[~is_real]=fake_base[synthetic_ids]
                optimizer.zero_grad(set_to_none=True)
                p=model(x,station,season,base);loss=(p-y).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite forecast loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();loss_sum+=loss.detach()*len(batch)
            p=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],p)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=38,hidden=48,
                                seed=seed,kind=kind,ratio=ratio,epoch=epoch,target_scale=self.scale,validation_score=best),checkpoint)
            row=dict(epoch=epoch,train_normalized_loss=float(loss_sum/(n_real+n_extra)),seconds=time.perf_counter()-tick,
                     gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
            history.append(row);pd.DataFrame(history).to_csv(history_path,index=False)
            self.log(f'{name} seed={seed} epoch={epoch} val_RMSE={metrics["RMSE"]:.3f} high={metrics["RMSE_high"]:.3f} best={best_epoch} seconds={row["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        p=self.predict(model,'validation');metrics=self.save_predictions(name,seed,'validation',p)
        np.testing.assert_allclose(metrics['selection_score'],best,rtol=1e-6)
        info=dict(status='complete',kind=kind,ratio=ratio,seed=seed,n_extra=n_extra,best_epoch=best_epoch,
                  epochs_run=len(history),seconds=time.perf_counter()-started,validation=metrics,checkpoint_sha256=fingerprint(checkpoint))
        write_json(marker,info);self.log(f'FINISHED {name} seed={seed}; best_epoch={best_epoch}')
        del model,optimizer;torch.cuda.empty_cache();return info
    def fit_forecasts(self,seed):
        marker=self.output/f'selection_{seed}.json'
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['status']=='complete':
            self.log(f'Kept complete forecast selection seed={seed}');return
        anchor,x,y,base=self.synthetic_inputs(seed)
        assert self.index.iloc[anchor.cpu().numpy()].split.eq('train').all()
        base_table=pd.read_csv(BASE/'metrics.csv')
        baseline=base_table.loc[base_table.method.eq('air_met_LSTM')&base_table.seed.eq(seed)&base_table.split.eq('validation')].iloc[0]
        selections={}; candidates=[]
        for kind in ['ROS','GAN']:
            selected=dict(kind=kind,ratio=0.,seed=seed,validation_score=float(baseline.selection_score),model_name='BASE')
            for ratio in [.05,.10]:
                info=self.fit_candidate(seed,kind,ratio,anchor,x,y,base);candidates.append(info)
                if info['validation']['selection_score']<selected['validation_score']:
                    selected=dict(kind=kind,ratio=ratio,seed=seed,validation_score=info['validation']['selection_score'],model_name=f'{kind}_{int(ratio*100):02d}')
            selections[kind]=selected
        # Freeze ALL validation selections before reading/predicting 2023 for this seed.
        write_json(marker,dict(status='selected_before_development_evaluation',selections=selections,candidates=candidates))
        for candidate in candidates:
            name=f'{candidate["kind"]}_{int(candidate["ratio"]*100):02d}'
            state=torch.load(self.output/f'{name}_{seed}.pt',map_location='cuda',weights_only=True)
            model=MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
            self.save_predictions(name,seed,'development_test',self.predict(model,'development_test'));del model
        for kind,chosen in selections.items():
            for split in ['validation','development_test']:
                source=BASE/f'air_met_LSTM_{seed}_{split}.parquet' if chosen['ratio']==0 else self.output/f'{chosen["model_name"]}_{seed}_{split}.parquet'
                shutil.copy2(source,self.output/f'{kind}_selected_{seed}_{split}.parquet')
        write_json(marker,dict(status='complete',selections=selections,candidates=candidates,selection_data='2022 validation only; all 2023 predictions followed frozen choices'))
        self.log(f'SELECTION seed={seed}: ROS ratio={selections["ROS"]["ratio"]}, GAN ratio={selections["GAN"]["ratio"]}')
        del x,y,base;torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_gan_v1')
    parser.add_argument('--stage',choices=['prepare','gan','forecast','all'],default='all')
    parser.add_argument('--gan-epochs',type=int,default=60);parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=parser.parse_args();output=ROOT/'results'/args.run_name;output.mkdir(parents=True,exist_ok=True)
    locked=dict(gan_epochs=args.gan_epochs,seeds=args.seeds,base_cohort_sha256=fingerprint(BASE/'cohort.parquet'),
                base_air_preprocessor_sha256=fingerprint(BASE/'preprocessor_air.npz'),base_weather_preprocessor_sha256=fingerprint(BASE/'preprocessor_weather.npz'),
                synthetic_ratios=[.05,.10],pool_per_class=65536,noise_dimension=16,gan_batch=512,source_sha256=fingerprint(__file__))
    lockpath=output/'protocol_lock.json'
    if lockpath.exists(): assert json.loads(lockpath.read_text(encoding='utf-8'))==locked,'Protocol or source changed; choose a new run name'
    else:
        write_json(lockpath,locked);shutil.copy2(__file__,output/'national_gan_snapshot.py');shutil.copy2(ROOT/'GAN_PROTOCOL.md',output/'protocol_snapshot.md')
    study=Study(output); study.prepare()
    if args.stage=='prepare': return
    for seed in args.seeds:
        if args.stage in ['gan','all']:study.fit_gan(seed,args.gan_epochs);study.generate(seed)
        if args.stage in ['forecast','all']:study.fit_forecasts(seed)
    study.log(f'STAGE COMPLETE: {args.stage}')

if __name__=='__main__':main()
