"""Conditional one-step increment GAN with immutable real historical inputs."""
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
from national_gan import ROOT, BASE, Study, SEEDS, fingerprint, write_json
from national_event_composition import CLASSES, classify
from national_matched_train import MatchedForecast

OUTPUT=ROOT/'results/national_conditional_increment_v1'
OLD=ROOT/'results/national_event_composition_v1/EPISODE_CEPISODE'
INVENTORY=ROOT/'results/national_event_sampling_v1/high_candidate_inventory.parquet'
AP=ROOT/'results/national_gan_v1/cache/cluster_parameters.npz'
KINDS=['CGAN_BASE','CGAN_DELTA']
EPOCHS=60
STEPS=128


def support_label(z,category):
    mid=75+75*torch.sigmoid(z)
    extreme=150+torch.exp(torch.where(category.remainder(2).bool(),z,torch.zeros_like(z)))
    lower75=torch.nextafter(torch.tensor(75.,device=z.device,dtype=z.dtype),torch.tensor(float('inf'),device=z.device,dtype=z.dtype))
    lower150=torch.nextafter(torch.tensor(150.,device=z.device,dtype=z.dtype),torch.tensor(float('inf'),device=z.device,dtype=z.dtype))
    return torch.where(category.remainder(2).bool(),extreme.clamp_min(lower150),mid.clamp_min(lower75))


class HistoryContext(nn.Module):
    def __init__(self,stations,clusters):
        super().__init__();self.lstm=nn.LSTM(38,48,batch_first=True)
        self.station=nn.Embedding(stations,8);self.cluster=nn.Embedding(clusters,8);self.category=nn.Embedding(4,4)
    def forward(self,x,station,cluster,season,category):
        h,_=self.lstm(x)
        return torch.cat([h[:,-1],self.station(station),self.cluster(cluster),season,self.category(category)],dim=1)


class IncrementGenerator(nn.Module):
    def __init__(self,stations,clusters,mean,std,delta_scale):
        super().__init__();self.context=HistoryContext(stations,clusters)
        self.head=nn.Sequential(nn.Linear(86,128),nn.LeakyReLU(.1),nn.Linear(128,1))
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
        self.register_buffer('delta_scale',torch.tensor(float(delta_scale)))
    def forward(self,noise,x,station,cluster,season,category,previous):
        h=self.context(x,station,cluster,season,category)
        z=self.head(torch.cat([h,noise],dim=1)).squeeze(-1)*self.std[category]+self.mean[category]
        label=support_label(z,category)
        return (label-previous)/self.delta_scale
    def label(self,delta,previous):return previous+delta*self.delta_scale


class IncrementDiscriminator(nn.Module):
    def __init__(self,stations,clusters):
        super().__init__();self.context=HistoryContext(stations,clusters)
        self.head=nn.Sequential(nn.Linear(71,128),nn.LeakyReLU(.1),nn.Linear(128,1))
    def forward(self,delta,x,station,cluster,season,category,previous):
        h=self.context(x,station,cluster,season,category)
        return self.head(torch.cat([h,delta[:,None]],dim=1)).squeeze(-1)


def increment_penalty(fake,real,x,category):
    q=torch.tensor([.5,.9,.99],dtype=fake.dtype,device=fake.device);terms=[]
    for c in range(4):
        mask=category==c;a=fake[mask];b=real[mask]
        last=x[mask,-1,0];trend=x[mask,-1,0]-x[mask,0,0]
        loss=(a.mean()-b.mean()).square()+(a.std(unbiased=False)-b.std(unbiased=False)).square()
        loss=loss+.5*(torch.quantile(a,q)-torch.quantile(b,q)).square().mean()
        for context in [last,trend]:
            ca=((a-a.mean())*(context-context.mean())).mean()
            cb=((b-b.mean())*(context-context.mean())).mean()
            loss=loss+.25*(ca-cb).square()
        terms.append(loss)
    return torch.stack(terms).mean()


class IncrementStudy(Study):
    def prepare_increment(self):
        inv=pd.read_parquet(INVENTORY);inv['stratum']=classify(inv)
        ids=inv.cohort_index.to_numpy(dtype='int64')
        assert self.index.iloc[ids].split.eq('train').all()
        category=pd.Categorical(inv.stratum,categories=CLASSES).codes.astype('int64');assert (category>=0).all()
        rng=np.random.default_rng(421);diagnostic=np.zeros(len(ids),dtype=bool)
        for c in range(4):diagnostic[rng.choice(np.flatnonzero(category==c),512,replace=False)]=True
        self.high_ids=torch.tensor(ids,device='cuda')
        self.high_x=torch.cat([self.inputs(part) for part in self.high_ids.split(4096)])
        previous=self.raw[self.index.iloc[ids].target_date_index.to_numpy()-1,self.index.iloc[ids].station_index.to_numpy(),0]
        labels=self.labels[ids]
        mean=[];std=[]
        for c in range(4):
            values=labels[(category==c)&~diagnostic].astype('float64')
            if c%2:values=np.log(values-150)
            else:
                fraction=np.clip((values-75)/75,1e-5,1-1e-5);values=np.log(fraction/(1-fraction))
            mean.append(float(values.mean()));std.append(max(float(values.std()),1e-6))
        delta_scale=float((labels[~diagnostic]-previous[~diagnostic]).astype('float64').std())
        ap=np.load(AP);clusters=[]
        for chunk in self.high_ids.split(4096):
            desc=self.descriptors(chunk).cpu().numpy().astype('float64')
            standardized=(desc-ap['mean'])/ap['std']
            distances=((standardized[:,None]-ap['centers'][None])**2).sum(axis=2)
            clusters.append(distances.argmin(axis=1))
        clusters=np.concatenate(clusters).astype('int64')
        self.category=torch.tensor(category,device='cuda');self.cluster=torch.tensor(clusters,device='cuda')
        self.previous=torch.tensor(previous,device='cuda')
        self.delta=torch.tensor((labels-previous)/delta_scale,device='cuda')
        self.fit_groups=[torch.tensor(np.flatnonzero((category==c)&~diagnostic),device='cuda') for c in range(4)]
        self.diagnostic=torch.tensor(np.flatnonzero(diagnostic),device='cuda')
        self.increment_config=dict(stations=self.raw.shape[1],clusters=len(ap['centers']),mean=mean,std=std,delta_scale=delta_scale)
        np.savez(self.cache/'increment_preprocessor.npz',mean=mean,std=std,delta_scale=delta_scale)
        inventory=inv.copy();inventory['category']=category;inventory['cluster']=clusters;inventory['diagnostic']=diagnostic
        path=self.cache/'high_context.parquet'
        if path.exists():pd.testing.assert_frame_equal(inventory,pd.read_parquet(path))
        else:inventory.to_parquet(path,index=False)
        write_json(self.cache/'increment_config.json',self.increment_config)
        self.log(f'Conditional pool={len(ids)-int(diagnostic.sum())}, diagnostic={int(diagnostic.sum())}; fixed history, four classes')

    def context(self,ids):
        global_ids=self.high_ids[ids]
        return (self.high_x[ids],self.stations[global_ids],self.cluster[ids],self.season[global_ids],self.category[ids],self.previous[ids])

    def fit_increment(self,seed,kind):
        marker=self.output/f'{kind}_generator_{seed}.json'
        if marker.exists():
            assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete'
            self.log(f'Kept complete {kind} generator seed={seed}');return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        g=IncrementGenerator(**self.increment_config).cuda()
        d=IncrementDiscriminator(self.increment_config['stations'],self.increment_config['clusters']).cuda()
        og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        sampling=torch.Generator(device='cuda').manual_seed(seed+10000)
        last=self.output/f'{kind}_last_{seed}.pt';history=[];first=1
        if last.exists():
            state=torch.load(last,map_location='cuda',weights_only=True)
            for obj,key in [(g,'g'),(d,'d'),(og,'og'),(od,'od')]:obj.load_state_dict(state[key])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
            sampling.set_state(state['sampling_rng'].cpu())
            history=pd.read_csv(self.output/f'{kind}_history_{seed}.csv').to_dict('records')[:state['epoch']]
            first=state['epoch']+1;self.log(f'Resumed {kind} seed={seed} at epoch={first}')
        criterion=nn.BCEWithLogitsLoss();weight=.1 if kind=='CGAN_DELTA' else 0.
        for epoch in range(first,EPOCHS+1):
            tick=time.perf_counter();g.train();d.train();totals=torch.zeros(3,device='cuda')
            for step in range(STEPS):
                ids=torch.cat([group[torch.randint(len(group),(128,),device='cuda',generator=sampling)] for group in self.fit_groups])
                context=self.context(ids);real=self.delta[ids]
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                with torch.no_grad():fake=g(torch.randn(512,16,device='cuda',generator=sampling),*context)
                doubled=tuple(torch.cat([value,value]) for value in context)
                logits=d(torch.cat([real,fake]),*doubled)
                loss_d=criterion(logits,torch.cat([torch.full((512,),.9,device='cuda'),torch.zeros(512,device='cuda')]))
                if not torch.isfinite(loss_d):raise RuntimeError('Nonfinite conditional D loss')
                loss_d.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True)
                fake=g(torch.randn(512,16,device='cuda',generator=sampling),*context)
                penalty=increment_penalty(fake,real,context[0],context[4]) if weight else fake.sum()*0
                loss_g=criterion(d(fake,*context),torch.ones(512,device='cuda'))+weight*penalty
                if not torch.isfinite(loss_g):raise RuntimeError('Nonfinite conditional G loss')
                loss_g.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step()
                totals+=torch.stack([loss_d.detach(),loss_g.detach(),penalty.detach()])
            values=(totals/STEPS).cpu().numpy()
            row=dict(epoch=epoch,D=float(values[0]),G=float(values[1]),increment_penalty=float(values[2]),seconds=time.perf_counter()-tick)
            history.append(row);pd.DataFrame(history).to_csv(self.output/f'{kind}_history_{seed}.csv',index=False)
            tmp=last.with_suffix('.tmp.pt')
            torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampling_rng=sampling.get_state()),tmp);tmp.replace(last)
            self.log(f'{kind} seed={seed} epoch={epoch}/{EPOCHS} D={values[0]:.3f} G={values[1]:.3f} delta={values[2]:.3f} seconds={row["seconds"]:.1f}')
        checkpoint=self.output/f'{kind}_generator_{seed}.pt'
        torch.save(dict(state_dict=g.state_dict(),config=self.increment_config,kind=kind,seed=seed,epochs=EPOCHS,increment_weight=weight),checkpoint)
        write_json(marker,dict(status='complete',kind=kind,seed=seed,epochs=EPOCHS,increment_weight=weight,
            checkpoint_sha256=fingerprint(checkpoint)))
        del g,d,og,od;torch.cuda.empty_cache()

    def generation(self,seed,kind,diagnostic=False):
        saved=torch.load(self.output/f'{kind}_generator_{seed}.pt',map_location='cuda',weights_only=True)
        g=IncrementGenerator(**saved['config']).cuda();g.load_state_dict(saved['state_dict']);g.eval()
        if diagnostic:positions=self.diagnostic;anchor=self.high_ids[positions].cpu().numpy()
        else:
            anchor=np.load(self.output/f'anchors_{seed}.npy')
            positions=torch.tensor(pd.Index(self.high_ids.cpu().numpy()).get_indexer(anchor),device='cuda')
            assert (positions>=0).all()
        rng=torch.Generator(device='cuda').manual_seed(seed+(30000 if diagnostic else 20000))
        labels=[];deltas=[]
        with torch.inference_mode():
            for ids in positions.split(2048):
                context=self.context(ids);delta=g(torch.randn(len(ids),16,device='cuda',generator=rng),*context)
                label=g.label(delta,context[-1])
                # Restore numerical supports after cancellation against large previous values.
                low75=torch.nextafter(torch.tensor(75.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
                low150=torch.nextafter(torch.tensor(150.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
                label=torch.where(context[4].remainder(2).bool(),label.clamp_min(low150),label.clamp(min=low75,max=150))
                assert torch.isfinite(label).all()
                labels.append(label.cpu().numpy());deltas.append((label-context[-1]).cpu().numpy())
        del g;return anchor,np.concatenate(labels),np.concatenate(deltas)

    def generate(self,seed,kind):
        marker=self.output/f'{kind}_synthetic_{seed}.json'
        if marker.exists():return
        anchor,label,delta=self.generation(seed,kind)
        np.save(self.output/f'{kind}_synthetic_y_{seed}.npy',label)
        np.save(self.output/f'{kind}_synthetic_delta_{seed}.npy',delta)
        _,diagnostic_label,diagnostic_delta=self.generation(seed,kind,True)
        np.save(self.output/f'{kind}_diagnostic_y_{seed}.npy',diagnostic_label)
        write_json(marker,dict(status='complete',seed=seed,kind=kind,n=len(label),history='unchanged real seven days',
            synthetic_y_sha256=fingerprint(self.output/f'{kind}_synthetic_y_{seed}.npy'),
            synthetic_delta_sha256=fingerprint(self.output/f'{kind}_synthetic_delta_{seed}.npy'),
            diagnostic_y_sha256=fingerprint(self.output/f'{kind}_diagnostic_y_{seed}.npy')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','gan','forecast','all'],default='all')
    args=parser.parse_args();OUTPUT.mkdir(parents=True,exist_ok=True)
    sources=['src/national_conditional_increment.py','src/national_gan.py','src/national_train.py',
        'src/national_matched_train.py','src/national_event_composition.py','src/national_event_sampling.py','CONDITIONAL_INCREMENT_PROTOCOL.md']
    lock=dict(seeds=SEEDS,kinds=KINDS,epochs=EPOCHS,steps=STEPS,ratio=.10,
        source_hashes={p:fingerprint(ROOT/p) for p in sources},inventory_sha256=fingerprint(INVENTORY),
        ap_sha256=fingerprint(AP),cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        air_stats_sha256=fingerprint(BASE/'preprocessor_air.npz'),met_stats_sha256=fingerprint(BASE/'preprocessor_weather.npz'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    for seed in SEEDS:
        for name in [f'anchors_{seed}.npy',f'ROS_10_{seed}.pt',f'ROS_10_{seed}.json',f'ROS_10_{seed}_history.csv',
                     f'ROS_10_{seed}_validation.parquet',f'ROS_10_{seed}_development_test.parquet']:
            source,dest=OLD/name,OUTPUT/name;digest=fingerprint(source)
            if dest.exists():assert fingerprint(dest)==digest
            else:shutil.copy2(source,dest)
            provenance.append(dict(source=str(source.relative_to(ROOT)),filename=name,sha256=digest))
    write_json(OUTPUT/'reuse_provenance.json',provenance)
    study=IncrementStudy(OUTPUT);study.prepare_increment()
    if args.stage=='prepare':return
    if args.stage in ['gan','all']:
        for seed in SEEDS:
            for kind in KINDS:study.fit_increment(seed,kind);study.generate(seed,kind)
    if args.stage=='gan':return
    for seed in SEEDS:
        anchor=torch.tensor(np.load(OUTPUT/f'anchors_{seed}.npy'),device='cuda')
        x=torch.cat([study.inputs(ids) for ids in anchor.split(4096)])
        for kind in KINDS:
            y=torch.tensor(np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')/study.scale,device='cuda')
            study.fit_candidate(seed,kind,.10,anchor,x,y,study.base[anchor])
        del x,y;torch.cuda.empty_cache()
    baseline=pd.read_csv(BASE/'metrics.csv');choices=[]
    for kind in ['ROS']+KINDS:
        for seed in SEEDS:
            info=json.loads((OUTPUT/f'{kind}_10_{seed}.json').read_text(encoding='utf-8'))
            base_score=float(baseline.loc[baseline.method.eq('air_met_LSTM')&baseline.seed.eq(seed)&baseline.split.eq('validation'),'selection_score'].iloc[0])
            candidate=info['validation']['selection_score']
            choices.append(dict(kind=kind,seed=seed,ratio=.10 if candidate<base_score else 0.,base_validation_score=base_score,candidate_validation_score=candidate))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices,
        note='ROS development predictions were previously viewed and are reused; 2023 is development.')
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
    else:write_json(path,frozen)
    for choice in choices:
        kind,seed=choice['kind'],choice['seed']
        if kind!='ROS':
            state=torch.load(OUTPUT/f'{kind}_10_{seed}.pt',map_location='cuda',weights_only=True)
            model=MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
            study.save_predictions(f'{kind}_10',seed,'development_test',study.predict(model,'development_test'));del model
        for split in ['validation','development_test']:
            source=OUTPUT/f'{kind}_10_{seed}_{split}.parquet' if choice['ratio'] else BASE/f'air_met_LSTM_{seed}_{split}.parquet'
            shutil.copy2(source,OUTPUT/f'{kind}_selected_{seed}_{split}.parquet')
    write_json(OUTPUT/'completion.json',dict(status='complete',new_generators=6,new_forecasters=6,reused_forecasters=3))
    study.log('CONDITIONAL INCREMENT EXPERIMENT COMPLETE')


if __name__=='__main__':main()
