"""Tail-aware recurrent GAN: separate label head and conditional target loss."""
import argparse
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT,BASE,Study,Context,SEEDS,fingerprint,write_json,stamp

V1=ROOT/'results/national_gan_v1'

def label_scales(labels,high):
    assert np.isfinite(labels).all()
    h=np.log1p(labels[high]-75.)
    # Endpoint adjustment is used only to fit a logit SCALE, never to truncate raw observations.
    fraction=np.clip(labels[~high]/75.,1e-5,1-1e-5)
    l=np.log(fraction/(1-fraction))
    return np.array([h.mean(),l.mean()],dtype='float32'),np.maximum(np.array([h.std(),l.std()],dtype='float32'),1e-6)

class TailGenerator(nn.Module):
    def __init__(self,stations,clusters,mean,std,label_mean,label_std):
        super().__init__();self.context=Context(stations,clusters)
        self.lstm=nn.LSTM(48,48,batch_first=True);self.head=nn.Linear(48,6);self.label_head=nn.Linear(48,1)
        for name,value in [('mean',mean),('std',std),('label_mean',label_mean),('label_std',label_std)]:
            self.register_buffer(name,torch.tensor(value,dtype=torch.float32))
    def forward(self,noise,station,cluster,season,high,weather):
        condition=self.context(station,cluster,season,high,weather)
        sequence,_=self.lstm(torch.cat([noise,condition],dim=2))
        raw_log=nn.functional.softplus(self.head(sequence)*self.std+self.mean)
        t=self.label_head(sequence[:,-1]).squeeze(-1)
        high_log_excess=nn.functional.softplus(t*self.label_std[0]+self.label_mean[0])
        low_label=75*torch.sigmoid(t*self.label_std[1]+self.label_mean[1])
        label=torch.where(high.bool(),75+torch.expm1(high_log_excess),low_label)
        last=raw_log[:,-1].clone();last[:,0]=torch.log1p(label)
        raw_log=torch.cat([raw_log[:,:-1],last[:,None]],dim=1)
        return (raw_log-self.mean)/self.std
    def inverse(self,z):return torch.expm1(z*self.std+self.mean)

class TailDiscriminator(nn.Module):
    def __init__(self,stations,clusters):
        super().__init__();self.context=Context(stations,clusters)
        self.lstm=nn.LSTM(38,64,batch_first=True);self.head=nn.Linear(128,1)
    def forward(self,sequence,station,cluster,season,high,weather):
        context=self.context(station,cluster,season,high,weather)
        hidden,_=self.lstm(torch.cat([sequence,context],dim=2))
        return self.head(torch.cat([hidden.mean(1),hidden[:,-1]],dim=1)).squeeze(-1)

def target_loss(fake,real,high):
    """Class-conditional log-label moments, quantiles and last-history covariance."""
    losses=[]
    for category in [False,True]:
        mask=high.bool()==category
        if int(mask.sum())<8:continue
        a=fake[mask,-1,0];b=real[mask,-1,0]
        last_a=fake[mask,-2,0];last_b=real[mask,-2,0]
        q=torch.tensor([.5,.9,.99],dtype=a.dtype,device=a.device)
        covariance_a=((a-a.mean())*(last_a-last_a.mean())).mean()
        covariance_b=((b-b.mean())*(last_b-last_b.mean())).mean()
        losses.append((a.mean()-b.mean()).square()+(a.std(unbiased=False)-b.std(unbiased=False)).square()
                      +.5*(torch.quantile(a,q)-torch.quantile(b,q)).square().mean()
                      +.5*(covariance_a-covariance_b).square())
    return torch.stack(losses).mean() if losses else fake.sum()*0

class TailStudy(Study):
    def __init__(self,output,target_weight):
        super().__init__(output);self.target_weight=target_weight
    def fit_gan(self,seed,epochs=60):
        from national_gan import statistical_penalty
        marker=self.output/f'gan_{seed}.json'
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['status']=='complete':
            self.log(f'Kept completed tail GAN seed={seed}');return
        metadata=json.loads((self.cache/'metadata.json').read_text(encoding='utf-8'))
        stats=np.load(self.cache/'gan_preprocessor.npz');pool,real,station,cluster,season,high,weather=self.gan_conditions()
        lm,ls=label_scales(self.labels[pool],self.labels[pool]>75)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        g=TailGenerator(self.raw.shape[1],metadata['clusters'],stats['mean'],stats['std'],lm,ls).cuda()
        d=TailDiscriminator(self.raw.shape[1],metadata['clusters']).cuda()
        og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        last=self.output/f'gan_{seed}_last.pt';history=[];first=1
        if last.exists():
            state=torch.load(last,map_location='cuda',weights_only=True)
            g.load_state_dict(state['g']);d.load_state_dict(state['d']);og.load_state_dict(state['og']);od.load_state_dict(state['od'])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
            history=pd.read_csv(self.output/f'gan_{seed}_history.csv').to_dict('records')[:state['epoch']];first=state['epoch']+1
            self.log(f'Resumed tail GAN seed={seed} at epoch={first}')
        criterion=nn.BCEWithLogitsLoss();torch.cuda.reset_peak_memory_stats()
        for epoch in range(first,epochs+1):
            tick=time.perf_counter();g.train();d.train();order=torch.randperm(len(pool),device='cuda');totals=np.zeros(4);steps=0
            for ids in order.split(512):
                context=(station[ids],cluster[ids],season[ids],high[ids],weather[ids])
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                fake=g(torch.randn(len(ids),8,16,device='cuda'),*context)
                loss_d=criterion(d(real[ids],*context),torch.ones(len(ids),device='cuda'))+criterion(d(fake.detach(),*context),torch.zeros(len(ids),device='cuda'))
                loss_d.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True)
                fake=g(torch.randn(len(ids),8,16,device='cuda'),*context)
                stat=statistical_penalty(fake,real[ids]);target=target_loss(fake,real[ids],high[ids])
                loss_g=criterion(d(fake,*context),torch.ones(len(ids),device='cuda'))+.1*stat+self.target_weight*target
                if not torch.isfinite(loss_g+loss_d):raise RuntimeError('Nonfinite tail GAN loss')
                loss_g.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step()
                totals+=np.array([float(loss_d.detach()),float(loss_g.detach()),float(stat.detach()),float(target.detach())]);steps+=1
            values=totals/steps
            row=dict(epoch=epoch,discriminator_loss=values[0],generator_loss=values[1],statistical_penalty=values[2],target_penalty=values[3],seconds=time.perf_counter()-tick,gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
            history.append(row);pd.DataFrame(history).to_csv(self.output/f'gan_{seed}_history.csv',index=False)
            temporary=last.with_suffix('.tmp.pt')
            torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),temporary);temporary.replace(last)
            self.log(f'Tail GAN seed={seed} epoch={epoch}/{epochs} D={values[0]:.3f} G={values[1]:.3f} target={values[3]:.3f} seconds={row["seconds"]:.1f}')
        torch.save(dict(architecture='tail_label_head_v2',state_dict=g.state_dict(),stations=self.raw.shape[1],clusters=metadata['clusters'],
                        mean=stats['mean'].tolist(),std=stats['std'].tolist(),label_mean=lm.tolist(),label_std=ls.tolist(),seed=seed,epochs=epochs,target_weight=self.target_weight),self.output/f'generator_{seed}.pt')
        write_json(marker,dict(status='complete',seed=seed,epochs=epochs,target_weight=self.target_weight,real_windows=len(pool),physical_priors=False,
                              training='Real training-period joint windows and labels only; no forecasting validation/development labels used for GAN fit.'))
        del g,d,og,od,real;torch.cuda.empty_cache()
    def generate(self,seed):
        marker=self.output/f'synthetic_{seed}.json'
        if marker.exists():return
        saved=torch.load(self.output/f'generator_{seed}.pt',map_location='cuda',weights_only=True)
        g=TailGenerator(saved['stations'],saved['clusters'],saved['mean'],saved['std'],saved['label_mean'],saved['label_std']).cuda()
        g.load_state_dict(saved['state_dict']);g.eval()
        pool,real,station,cluster,season,high,weather=self.gan_conditions()
        anchor=np.load(V1/f'synthetic_{seed}_anchor_ids.npy');selected=pd.Index(pool).get_indexer(anchor);assert (selected>=0).all()
        np.save(self.output/f'synthetic_{seed}_anchor_ids.npy',anchor)
        generator=torch.Generator(device='cuda').manual_seed(seed+20000)
        fake=np.lib.format.open_memmap(self.output/f'synthetic_{seed}_joint.npy',mode='w+',dtype='float32',shape=(len(anchor),8,6))
        with torch.inference_mode():
            for start in range(0,len(anchor),2048):
                ids=torch.tensor(selected[start:start+2048],device='cuda')
                z=g(torch.randn(len(ids),8,16,device='cuda',generator=generator),station[ids],cluster[ids],season[ids],high[ids],weather[ids])
                values=g.inverse(z).cpu().numpy()
                assert np.isfinite(values).all() and (values>=0).all() and (values[:,-1,0]>75).all()
                fake[start:start+len(ids)]=values
        fake.flush();write_json(marker,dict(status='complete',seed=seed,count=len(anchor),joint_shape=[len(anchor),8,6],label='generated last-step PM2.5',physical_priors=False,
            architecture='tail_label_head_v2',target_weight=self.target_weight,anchors_identical_to_v1=True,synthetic_sha256=fingerprint(self.output/f'synthetic_{seed}_joint.npy')))
        self.log(f'Generated {len(anchor)} tail-aware sequences seed={seed}');del g,real;torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_gan_v2')
    parser.add_argument('--stage',choices=['gan','all'],default='all');parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    parser.add_argument('--target-weight',type=float,default=1.);args=parser.parse_args()
    output=ROOT/'results'/args.run_name;output.mkdir(parents=True,exist_ok=True)
    locked=dict(schema_version=2,gan_epochs=60,seeds=args.seeds,target_weight=args.target_weight,synthetic_ratios=[.05,.10],
                source_sha256=fingerprint(__file__),helper_sha256=fingerprint(ROOT/'src/national_gan.py'),
                base_cohort_sha256=fingerprint(BASE/'cohort.parquet'),base_air_preprocessor_sha256=fingerprint(BASE/'preprocessor_air.npz'),
                base_weather_preprocessor_sha256=fingerprint(BASE/'preprocessor_weather.npz'),v1_protocol_sha256=fingerprint(V1/'protocol_lock.json'),
                cache_hashes={p.name:fingerprint(p) for p in (V1/'cache').iterdir() if p.is_file()})
    lock=output/'protocol_lock.json'
    if lock.exists():assert json.loads(lock.read_text(encoding='utf-8'))==locked,'Source/protocol changed; use a new output'
    else:
        write_json(lock,locked);shutil.copy2(__file__,output/'national_gan_v2_snapshot.py');shutil.copy2(ROOT/'GAN_V2_PROTOCOL.md',output/'protocol_snapshot.md')
        shutil.copytree(V1/'cache',output/'cache')
        # ROS trajectories/labels and all predictor settings are identical: reuse verified fits.
        for seed in args.seeds:
            for ratio in ['05','10']:
                for suffix in ['.pt','.json','_history.csv','_validation.parquet','_development_test.parquet']:
                    name=f'ROS_{ratio}_{seed}{suffix}';shutil.copy2(V1/name,output/name)
        write_json(output/'reused_controls.json',dict(source=str(V1),models=[f'ROS_{r}_{s}' for s in args.seeds for r in ['05','10']],
            reason='Exact same anchor sequence, real cohort, predictor initialization/settings and added counts. Previously reloaded and verified.'))
    study=TailStudy(output,args.target_weight)
    for seed in args.seeds:
        study.fit_gan(seed);study.generate(seed)
        if args.stage=='all':study.fit_forecasts(seed)
    study.log(f'TAIL STAGE COMPLETE: {args.stage}')

if __name__=='__main__':main()
