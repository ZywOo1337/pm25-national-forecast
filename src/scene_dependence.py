"""Observable covariance GAN ablations and representative nearest-scene donors."""
import ctypes
import gc
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import regional_generation_v2 as primary
from national_gan import ROOT,SEEDS,fingerprint,write_json
from national_evening_train import initial_hash
from national_conditional_increment import increment_penalty
from night_alarm_calibration import calibration_cut
from report_national_comparison import ensemble
from national_matched_train import MatchedForecast

SOURCE=ROOT/'results/regional_generation_v2'
OUTPUT=ROOT/'results/scene_dependence_v1'
KINDS=['NN_LABEL','NN_HOUR','HCOV','RCOV']
METHODS=[k+'_'+loss for k in KINDS for loss in ['MSE','W2']]
REFERENCES=['REGION','REGION_W2','REGION_LDS','EP_MSE','EP_W2','DONOR_MSE','DONOR_W2','GAN_MSE','GAN_W2']


def covariance_loss(fake,real,context,valid,category,minimum=8):
    """Compare covariances only at observed conditioning values, never imputed missing."""
    terms=[]
    for c in range(4):
        for j in range(context.shape[1]):
            mask=(category==c)&valid[:,j]
            if int(mask.sum())<minimum:continue
            x=context[mask,j];a=fake[mask];b=real[mask]
            cf=((a-a.mean())*(x-x.mean())).mean();cr=((b-b.mean())*(x-x.mean())).mean()
            terms.append((cf-cr).square())
    return torch.stack(terms).mean() if terms else fake.sum()*0


def transfer_hour(labels,donor_last,recipient_last,category):
    raw=(labels.astype('float64')-donor_last.astype('float64')+recipient_last.astype('float64')).astype('float32')
    low75=np.nextafter(np.float32(75),np.float32(np.inf));low150=np.nextafter(np.float32(150),np.float32(np.inf))
    result=np.where(category%2==1,np.maximum(raw,low150),np.clip(raw,low75,np.float32(150))).astype('float32')
    return result,raw


def nearest_positions(query,bank,query_episodes,bank_episodes,maximum=32):
    """Float64 squared Euclidean; sorted banks make ties stable in row-id order."""
    distances=(query[:,None]-bank[None]).square().sum(2)
    distances=distances.masked_fill(query_episodes[:,None]==bank_episodes[None],float('inf'))
    k=min(maximum,len(bank));positions=torch.argsort(distances,dim=1,stable=True)[:,:k]
    valid=torch.isfinite(distances.gather(1,positions));return positions,valid


class SceneStudy(primary.RegionalStudy):
    def setup(self):
        self.pool=pd.read_parquet(SOURCE/'cache/high_context.parquet');self.config=json.loads((SOURCE/'cache/generator_config.json').read_text())
        ids=self.pool.cohort_index.to_numpy();assert self.index.iloc[ids].split.eq('train').all()
        self.high_ids=torch.tensor(ids,device='cuda');self.category=torch.tensor(self.pool.category.to_numpy(),device='cuda')
        self.cluster=torch.tensor(self.pool.cluster.to_numpy(),device='cuda');self.diagnostic=torch.tensor(np.flatnonzero(self.pool.diagnostic),device='cuda')
        self.high_x=torch.cat([self.inputs(chunk) for chunk in self.high_ids.split(4096)])
        rows=self.index.iloc[ids];previous=self.raw[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]
        self.previous=torch.tensor(previous,device='cuda');self.delta=torch.tensor((self.labels[ids]-previous)/self.config['delta_scale'],device='cuda')
        fit=~self.pool.diagnostic.to_numpy();self.fit_groups=[torch.tensor(np.flatnonzero(fit&(self.pool.category.to_numpy()==c)),device='cuda') for c in range(4)]
        self.raw_hour=np.load(primary.OLD/'hour_features.npy',mmap_mode='r');self.last=self.raw_hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]
        assert np.isfinite(self.last).all();self.last_high=self.last>75
        region=np.load(primary.FEATURES/'regional_features.npy',mmap_mode='r')[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy()]
        diff=region[:,2]-region[:,0];valid=np.isfinite(diff);mean=float(diff[fit&valid].astype('float64').mean());std=max(float(diff[fit&valid].astype('float64').std()),1e-6)
        self.regional_config=dict(mean=mean,std=std,fit_rows=int((fit&valid).sum()))
        path=OUTPUT/'regional_difference_stats.json'
        if path.exists():assert json.loads(path.read_text())==self.regional_config
        else:write_json(path,self.regional_config)
        self.own_context=self.high_x[:,-1,38:39];self.own_valid=torch.ones_like(self.own_context,dtype=torch.bool)
        self.region_context=torch.stack([self.high_x[:,-1,64],self.high_x[:,-1,65],torch.tensor(np.where(valid,(diff-mean)/std,0).astype('float32'),device='cuda')],1)
        self.region_valid=torch.tensor(np.stack([np.isfinite(region[:,2]),np.isfinite(region[:,3]),valid],1),device='cuda')

    def nearest_donors(self):
        ap=np.load(SOURCE/'cache/cluster_parameters.npz');desc=[]
        for chunk in self.high_ids.split(4096):desc.append(self.descriptors(chunk).cpu().numpy().astype('float64'))
        desc=(np.concatenate(desc)-ap['mean'])/ap['std'];save=primary.save_array
        save(OUTPUT/'scene_descriptors.npy',desc)
        all_anchor=np.unique(np.concatenate([np.load(OUTPUT/f'anchors_{s}.npy') for s in SEEDS]));lookup=pd.Index(self.pool.cohort_index)
        all_positions=lookup.get_indexer(all_anchor);assert (all_positions>=0).all()
        neighbors=np.full((len(all_anchor),32),-1,dtype='int64');episodes=self.pool.episode_key.to_numpy();category=self.pool.category.to_numpy()
        fit=~self.pool.diagnostic.to_numpy();rng=np.random.default_rng(9001);summary=[]
        for c in range(4):
            for h in [False,True]:
                bank=np.flatnonzero(fit&(category==c)&(self.last_high==h));bank=rng.choice(bank,min(4096,len(bank)),replace=False)
                bank=bank[np.argsort(self.pool.cohort_index.to_numpy()[bank],kind='stable')]
                save(OUTPUT/f'bank_{c}_{int(h)}.npy',self.pool.cohort_index.to_numpy()[bank])
                q=np.flatnonzero((category[all_positions]==c)&(self.last_high[all_positions]==h))
                if len(bank):
                    bank_tensor=torch.tensor(desc[bank],device='cuda');bank_e=torch.tensor(episodes[bank],device='cuda')
                    for start in range(0,len(q),128):
                        positions=q[start:start+128];original=all_positions[positions]
                        near,valid=nearest_positions(torch.tensor(desc[original],device='cuda'),bank_tensor,torch.tensor(episodes[original],device='cuda'),bank_e)
                        near=near.cpu().numpy();good=valid.cpu().numpy();values=self.pool.cohort_index.to_numpy()[bank[near]];values[~good]=-1
                        neighbors[positions,:values.shape[1]]=values
                summary.append(dict(category=c,origin_last_high=h,fit_rows=int((fit&(category==c)&(self.last_high==h)).sum()),bank_rows=len(bank),unique_queries=len(q)))
        save(OUTPUT/'nearest_query_ids.npy',all_anchor);save(OUTPUT/'nearest_donor_ids.npy',neighbors)
        pd.DataFrame(summary).to_csv(OUTPUT/'nearest_bank_summary.csv',index=False)
        records=[]
        for seed in SEEDS:
            anchor=np.load(OUTPUT/f'anchors_{seed}.npy');matrix=neighbors[pd.Index(all_anchor).get_indexer(anchor)];sizes=(matrix>=0).sum(1)
            u=np.random.default_rng(seed+40000).random(len(anchor));slot=np.floor(u*np.maximum(sizes,1)).astype('int64')
            donors=matrix[np.arange(len(anchor)),slot];fallback=sizes==0;donors[fallback]=anchor[fallback]
            save(OUTPUT/f'NN_donor_ids_{seed}.npy',donors);save(OUTPUT/f'NN_fallback_{seed}.npy',fallback)
            target=self.labels[donors];donor_rows=self.index.iloc[donors];recipient_rows=self.index.iloc[anchor]
            donor_last=self.raw_hour[donor_rows.target_date_index.to_numpy()-1,donor_rows.station_index.to_numpy(),0]
            recipient_last=self.raw_hour[recipient_rows.target_date_index.to_numpy()-1,recipient_rows.station_index.to_numpy(),0]
            cats=self.pool.set_index('cohort_index').loc[anchor].category.to_numpy()
            moved,raw=transfer_hour(target,donor_last,recipient_last,cats)
            moved[fallback]=self.labels[anchor[fallback]];raw[fallback]=moved[fallback]
            save(OUTPUT/f'NN_LABEL_synthetic_y_{seed}.npy',target);save(OUTPUT/f'NN_HOUR_synthetic_y_{seed}.npy',moved);save(OUTPUT/f'NN_HOUR_raw_y_{seed}.npy',raw)
            records.append(dict(seed=seed,n=len(anchor),no_available_donor=int(fallback.sum()),projected=int((moved!=raw).sum()),distinct_donors=len(np.unique(donors))))
        pd.DataFrame(records).to_csv(OUTPUT/'nearest_transfer_diagnostics.csv',index=False)
        primary.log('NEAREST SCENE DONORS COMPLETE')

    def fit_cov_generator(self,seed,kind):
        marker=OUTPUT/f'{kind}_generator_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text())['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        g=primary.RegionalGenerator(**self.config).cuda();d=primary.RegionalDiscriminator(self.config['stations'],self.config['clusters']).cuda()
        init=initial_hash(g);og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        rng=torch.Generator(device='cuda').manual_seed(seed+10000);last=OUTPUT/f'{kind}_last_{seed}.pt';history=[];first=1
        if last.exists():
            state=torch.load(last,map_location='cuda',weights_only=True)
            for obj,key in [(g,'g'),(d,'d'),(og,'og'),(od,'od')]:obj.load_state_dict(state[key])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu());rng.set_state(state['sampling_rng'].cpu())
            history=pd.read_csv(OUTPUT/f'{kind}_history_{seed}.csv').to_dict('records')[:state['epoch']];first=state['epoch']+1
        criterion=nn.BCEWithLogitsLoss()
        for epoch in range(first,61):
            tick=time.perf_counter();g.train();d.train();totals=torch.zeros(5,device='cuda')
            for step in range(128):
                ids=torch.cat([group[torch.randint(len(group),(128,),device='cuda',generator=rng)] for group in self.fit_groups]);context=self.context(ids);real=self.delta[ids]
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                with torch.no_grad():fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                logits=d(torch.cat([real,fake]),*(torch.cat([v,v]) for v in context))
                ld=criterion(logits,torch.cat([torch.full((512,),.9,device='cuda'),torch.zeros(512,device='cuda')]))
                assert torch.isfinite(ld);ld.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True);fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                day=increment_penalty(fake,real,context[0],context[4]);own=covariance_loss(fake,real,self.own_context[ids],self.own_valid[ids],context[4])
                regional=covariance_loss(fake,real,self.region_context[ids],self.region_valid[ids],context[4]) if kind=='RCOV' else fake.sum()*0
                lg=criterion(d(fake,*context),torch.ones(512,device='cuda'))+.1*day+.1*own+.1*regional
                assert torch.isfinite(lg);lg.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step();totals+=torch.stack([ld.detach(),lg.detach(),day.detach(),own.detach(),regional.detach()])
            v=(totals/128).cpu().numpy();history.append(dict(epoch=epoch,D=float(v[0]),G=float(v[1]),day=float(v[2]),own=float(v[3]),regional=float(v[4]),seconds=time.perf_counter()-tick))
            pd.DataFrame(history).to_csv(OUTPUT/f'{kind}_history_{seed}.csv',index=False)
            tmp=last.with_suffix('.tmp.pt');torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampling_rng=rng.get_state()),tmp);tmp.replace(last)
            primary.log(f'{kind} seed={seed} GAN epoch={epoch}/60 own={v[3]:.4f} regional={v[4]:.4f} seconds={history[-1]["seconds"]:.1f}')
        path=OUTPUT/f'{kind}_generator_{seed}.pt';torch.save(dict(state_dict=g.state_dict(),config=self.config,kind=kind,seed=seed,epochs=60,initial_sha256=init),path)
        write_json(marker,dict(status='complete',kind=kind,seed=seed,epochs=60,initial_sha256=init,checkpoint_sha256=fingerprint(path)))
        del g,d,og,od;torch.cuda.empty_cache()

    def generate(self,seed,kind,diagnostic=False):
        state=torch.load(OUTPUT/f'{kind}_generator_{seed}.pt',map_location='cuda',weights_only=True);g=primary.RegionalGenerator(**state['config']).cuda();g.load_state_dict(state['state_dict']);g.eval()
        anchor=self.high_ids[self.diagnostic].cpu().numpy() if diagnostic else np.load(OUTPUT/f'anchors_{seed}.npy')
        positions=torch.tensor(pd.Index(self.pool.cohort_index).get_indexer(anchor),device='cuda');rng=torch.Generator(device='cuda').manual_seed(seed+(30000 if diagnostic else 20000));labels=[]
        low75=torch.nextafter(torch.tensor(75.,device='cuda'),torch.tensor(float('inf'),device='cuda'));low150=torch.nextafter(torch.tensor(150.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
        with torch.inference_mode():
            for ids in positions.split(2048):
                context=self.context(ids);label=g.label(g(torch.randn(len(ids),16,device='cuda',generator=rng),*context),context[-1])
                label=torch.where(context[4].remainder(2).bool(),label.clamp_min(low150),label.clamp(min=low75,max=150));assert torch.isfinite(label).all();labels.append(label.cpu().numpy())
        del g;return anchor,np.concatenate(labels)


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);assert json.loads((SOURCE/'verification.json').read_text())['status']=='passed'
    sources=['src/scene_dependence.py','SCENE_DEPENDENCE_PROTOCOL.md','src/regional_generation_v2.py','src/precursor_train.py',
        'src/national_conditional_increment.py','src/national_train.py','src/national_matched_train.py','src/national_gan.py','src/national_evening_train.py','src/night_alarm_calibration.py','src/report_national_comparison.py']
    inputs=[SOURCE/'verification.json',SOURCE/'protocol_lock.json',SOURCE/'cache/high_context.parquet',SOURCE/'cache/generator_config.json',SOURCE/'cache/cluster_parameters.npz',primary.FEATURES/'cohort.parquet']
    inputs += [SOURCE/f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]+[SOURCE/f'anchors_{s}.npy' for s in SEEDS]
    lock=dict(methods=METHODS,seeds=SEEDS,generators=['HCOV','RCOV'],representative_bank_max=4096,nearest_max=32,same_episode_excluded=True,
        epochs=60,steps=128,day_weight=.1,own_weight=.1,regional_weight=.1,sources={p:fingerprint(ROOT/p) for p in sources},inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in inputs})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text())==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    names=[f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]+[f'REGION_{s}.json' for s in SEEDS]+[f'anchors_{s}.npy' for s in SEEDS]
    for name in names:
        src=SOURCE/name;dest=OUTPUT/name
        if dest.exists():assert fingerprint(dest)==fingerprint(src)
        else:shutil.copy2(src,dest)
        provenance.append(dict(source=str(src.relative_to(ROOT)),destination=name,sha256=fingerprint(src)))
    write_json(OUTPUT/'reuse_provenance.json',provenance)


def main():
    prepare();primary.OUTPUT=OUTPUT;study=SceneStudy();study.setup();study.nearest_donors()
    for seed in SEEDS:
        for kind in ['HCOV','RCOV']:
            study.fit_cov_generator(seed,kind)
            for diagnostic,suffix in [(False,'synthetic_y'),(True,'diagnostic_y')]:
                _,labels=study.generate(seed,kind,diagnostic);primary.save_array(OUTPUT/f'{kind}_{suffix}_{seed}.npy',labels)
    del study.high_x;gc.collect();torch.cuda.empty_cache()
    for seed in SEEDS:
        for method in METHODS:study.fit_forecaster(method,seed)
    choices=[];cuts=[]
    for method in METHODS:
        for seed in SEEDS:
            i=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choices.append(dict(method=method,seed=seed,best_epoch=i['best_epoch'],validation=i['validation'],checkpoint_sha256=i['checkpoint_sha256']))
        frames=[pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS]
        for seed,frame in zip(SEEDS+['ensemble'],frames+[ensemble(frames)]):
            for q in [.01,.02,.05]:cuts.append(dict(method=method,seed=str(seed),nominal_validation_FPR=q,prediction_cut=calibration_cut(frame.y,frame.prediction,q)))
    selection=dict(status='frozen_before_new_development_predictions',choices=choices,validation_alarm_cuts=cuts,protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selection
    else:write_json(path,selection)
    for c in choices:
        state=torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True);model=MatchedForecast(study.raw.shape[1],74).cuda();model.load_state_dict(state['state_dict'])
        for split in ['development_test','development_2024']:study.save_predictions(c['method'],c['seed'],split,study.predict(model,split))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=24,new_generators=6));primary.log('SCENE DEPENDENCE STUDY COMPLETE')


if __name__=='__main__':
    kernel=ctypes.windll.kernel32;kernel.SetThreadExecutionState(0x80000001)
    try:main()
    finally:kernel.SetThreadExecutionState(0x80000000)
