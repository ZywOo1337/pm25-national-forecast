"""Same-LAST information generation and observable-pulse conditional residual calibration."""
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
from national_gan import ROOT, BASE, SEEDS, fingerprint, write_json, normalize
from national_evening_train import initial_hash
from national_conditional_increment import IncrementStudy, IncrementGenerator, IncrementDiscriminator, support_label, increment_penalty
from national_matched_train import MatchedForecast
from national_train import gather,score

OUTPUT=ROOT/'results/night_last_increment_v1'
BALANCE=ROOT/'results/national_last_balancing_v1'
HOUR=ROOT/'data/national_evening_v1'
GENERATORS=['HBASE','HDAY','HPULSE']
EPOCHS=60;STEPS=128


class HourGenerator(IncrementGenerator):
    def __init__(self,**config):
        super().__init__(**config)
        self.context.lstm=nn.LSTM(50,48,batch_first=True)


class HourDiscriminator(IncrementDiscriminator):
    def __init__(self,stations,clusters):
        super().__init__(stations,clusters)
        self.context.lstm=nn.LSTM(50,48,batch_first=True)


def shrunk_target(group,parent,effective,kappa=32.):
    alpha=effective/(effective+kappa)
    gm,pm=group.mean(),parent.mean()
    mean=alpha*gm+(1-alpha)*pm
    variance=alpha*group.var(unbiased=False)+(1-alpha)*parent.var(unbiased=False)+alpha*(1-alpha)*(gm-pm).square()
    q=torch.tensor([.5,.9,.99],device=group.device,dtype=group.dtype)
    quantile=alpha*torch.quantile(group,q)+(1-alpha)*torch.quantile(parent,q)
    return mean,variance.clamp_min(0).sqrt(),quantile


def pulse_penalty(fake_labels,real_labels,last,category,episodes,scale):
    fake=(fake_labels-last)/scale;real=(real_labels-last)/scale
    q=torch.tensor([.5,.9,.99],device=fake.device,dtype=fake.dtype);terms=[]
    for c in range(4):
        parent=real[category==c]
        for high in [False,True]:
            mask=(category==c)&((last>75)==high)
            if int(mask.sum())<8:continue
            effective=int(torch.unique(episodes[mask]).numel())
            mean,std,quantile=shrunk_target(real[mask],parent,effective)
            a=fake[mask]
            terms.append((a.mean()-mean).square()+(a.std(unbiased=False)-std).square()+.5*(torch.quantile(a,q)-quantile).square().mean())
    return torch.stack(terms).mean() if terms else fake.sum()*0


class NightStudy(IncrementStudy):
    def __init__(self,output):
        super().__init__(output)
        raw=np.load(HOUR/'hour_features.npy',mmap_mode='r');stats=np.load(output/'preprocessor_hour.npz')
        self.hour=torch.from_numpy(normalize(raw,stats)).cuda()
        self.hour_mask=torch.zeros(12,device='cuda');self.hour_mask[[0,4,6,10]]=1
        self.raw_hour=raw

    def inputs(self,ids):
        old=super().inputs(ids)
        return torch.cat([old,gather(self.hour,self.days[ids],self.stations[ids])*self.hour_mask],dim=2)

    def prepare_night(self):
        super().prepare_increment()
        inv=pd.read_parquet(self.cache/'high_context.parquet')
        ids=self.high_ids.cpu().numpy();rows=self.index.iloc[ids]
        last=self.raw_hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]
        assert np.isfinite(last).all()
        self.last=torch.tensor(last,device='cuda');self.episodes=torch.tensor(inv.episode_key.to_numpy(),device='cuda')
        self.real_labels=torch.tensor(self.labels[ids],device='cuda')
        fit=np.ones(len(ids),dtype=bool);fit[self.diagnostic.cpu().numpy()]=False
        self.hour_residual_scale=float((self.labels[ids][fit].astype('float64')-last[fit]).std())
        write_json(self.cache/'pulse_configuration.json',dict(hour_residual_scale=self.hour_residual_scale,kappa=32.,minimum_group_rows=8))

    def fit_generator(self,seed,kind):
        marker=self.output/f'{kind}_generator_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        g=HourGenerator(**self.increment_config).cuda();d=HourDiscriminator(self.increment_config['stations'],self.increment_config['clusters']).cuda()
        og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        rng=torch.Generator(device='cuda').manual_seed(seed+10000)
        last_path=self.output/f'{kind}_last_{seed}.pt';history=[];first=1
        if last_path.exists():
            state=torch.load(last_path,map_location='cuda',weights_only=True)
            for obj,key in [(g,'g'),(d,'d'),(og,'og'),(od,'od')]:obj.load_state_dict(state[key])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu());rng.set_state(state['sampling_rng'].cpu())
            history=pd.read_csv(self.output/f'{kind}_history_{seed}.csv').to_dict('records')[:state['epoch']];first=state['epoch']+1
        criterion=nn.BCEWithLogitsLoss()
        for epoch in range(first,EPOCHS+1):
            tick=time.perf_counter();g.train();d.train();totals=torch.zeros(4,device='cuda')
            for step in range(STEPS):
                ids=torch.cat([group[torch.randint(len(group),(128,),device='cuda',generator=rng)] for group in self.fit_groups])
                context=self.context(ids);real=self.delta[ids]
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                with torch.no_grad():fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                logits=d(torch.cat([real,fake]),*(torch.cat([value,value]) for value in context))
                ld=criterion(logits,torch.cat([torch.full((512,),.9,device='cuda'),torch.zeros(512,device='cuda')]))
                if not torch.isfinite(ld):raise RuntimeError('Nonfinite D loss')
                ld.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True);fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                day=increment_penalty(fake,real,context[0],context[4]) if kind!='HBASE' else fake.sum()*0
                pulse=pulse_penalty(g.label(fake,context[-1]),self.real_labels[ids],self.last[ids],
                    context[4],self.episodes[ids],self.hour_residual_scale) if kind=='HPULSE' else fake.sum()*0
                lg=criterion(d(fake,*context),torch.ones(512,device='cuda'))+.1*day+.1*pulse
                if not torch.isfinite(lg):raise RuntimeError('Nonfinite G loss')
                lg.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step();totals+=torch.stack([ld.detach(),lg.detach(),day.detach(),pulse.detach()])
            v=(totals/STEPS).cpu().numpy();row=dict(epoch=epoch,D=float(v[0]),G=float(v[1]),day=float(v[2]),pulse=float(v[3]),seconds=time.perf_counter()-tick)
            history.append(row);pd.DataFrame(history).to_csv(self.output/f'{kind}_history_{seed}.csv',index=False)
            tmp=last_path.with_suffix('.tmp.pt')
            torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampling_rng=rng.get_state()),tmp);tmp.replace(last_path)
            self.log(f'{kind} seed={seed} GAN epoch={epoch}/{EPOCHS} day={v[2]:.3f} pulse={v[3]:.3f}, seconds={row["seconds"]:.1f}')
        path=self.output/f'{kind}_generator_{seed}.pt'
        torch.save(dict(state_dict=g.state_dict(),config=self.increment_config,kind=kind,seed=seed,epochs=EPOCHS),path)
        write_json(marker,dict(status='complete',kind=kind,seed=seed,epochs=EPOCHS,checkpoint_sha256=fingerprint(path)))
        del g,d,og,od;torch.cuda.empty_cache()

    def generation(self,seed,kind,diagnostic=False):
        state=torch.load(self.output/f'{kind}_generator_{seed}.pt',map_location='cuda',weights_only=True)
        g=HourGenerator(**state['config']).cuda();g.load_state_dict(state['state_dict']);g.eval()
        if diagnostic:positions=self.diagnostic;anchor=self.high_ids[positions].cpu().numpy()
        else:
            anchor=np.load(self.output/f'anchors_{seed}.npy')
            positions=torch.tensor(pd.Index(self.high_ids.cpu().numpy()).get_indexer(anchor),device='cuda');assert (positions>=0).all()
        rng=torch.Generator(device='cuda').manual_seed(seed+(30000 if diagnostic else 20000));labels=[];deltas=[]
        low75=torch.nextafter(torch.tensor(75.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
        low150=torch.nextafter(torch.tensor(150.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
        with torch.inference_mode():
            for ids in positions.split(2048):
                context=self.context(ids);delta=g(torch.randn(len(ids),16,device='cuda',generator=rng),*context);label=g.label(delta,context[-1])
                label=torch.where(context[4].remainder(2).bool(),label.clamp_min(low150),label.clamp(min=low75,max=150))
                assert torch.isfinite(label).all();labels.append(label.cpu().numpy());deltas.append((label-context[-1]).cpu().numpy())
        del g;return anchor,np.concatenate(labels),np.concatenate(deltas)

    def fit_forecaster(self,seed,method,weighted,anchor=None,fake_y=None):
        marker=self.output/f'{method}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],50).cuda();init=initial_hash(model)
        assert init==json.loads((BALANCE/f'PLAIN_{seed}.json').read_text(encoding='utf-8'))['initial_sha256']
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        n_real=len(self.positions['train']);n_extra=0 if anchor is None else len(anchor)
        ids_all=self.positions['train'] if not n_extra else torch.cat([self.positions['train'],anchor])
        high=torch.tensor(self.labels>75,device='cuda')
        fake_tensor=None if fake_y is None else torch.tensor(fake_y/self.scale,device='cuda')
        fake_high=None if fake_y is None else torch.tensor(fake_y>75,device='cuda')
        checkpoint=self.output/f'{method}_{seed}.pt';history_path=self.output/f'{method}_{seed}_history.csv'
        if history_path.exists():shutil.copy2(history_path,self.output/f'{method}_{seed}_interrupted_history_{int(time.time())}.csv')
        best=float('inf');best_epoch=0;history=[];start=time.perf_counter()
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(ids_all),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
            for positions in order.split(2048):
                ids=ids_all[positions];target=self.y[ids].clone();h=high[ids].clone()
                if fake_tensor is not None:
                    extra=positions>=n_real;local=positions[extra]-n_real
                    target[extra]=fake_tensor[local];h[extra]=fake_high[local]
                w=torch.where(h,2.,1.) if weighted else torch.ones(len(ids),device='cuda')
                optimizer.zero_grad(set_to_none=True);p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                numerator=((p-target).square()*w).sum();denominator=w.sum();loss=numerator/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite forecast loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
            p=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],p)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=50,hidden=48,seed=seed,
                    method=method,weighted=weighted,epoch=epoch,target_scale=self.scale,initial_sha256=init),checkpoint)
            row=dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**metrics)
            history.append(row);pd.DataFrame(history).to_csv(history_path,index=False)
            self.log(f'{method} seed={seed} forecast epoch={epoch} val={metrics["RMSE"]:.3f}/{metrics["RMSE_high"]:.3f} best={best_epoch}, seconds={row["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        metrics=self.save_predictions(method,seed,'validation',self.predict(model,'validation'))
        np.testing.assert_allclose(metrics['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',method=method,seed=seed,weighted=weighted,n_extra=n_extra,
            all_real_rows=n_real,initial_sha256=init,best_epoch=best_epoch,epochs_run=len(history),seconds=time.perf_counter()-start,
            validation=metrics,checkpoint_sha256=fingerprint(checkpoint)))
        del model,optimizer;torch.cuda.empty_cache()


def prepare():
    assert json.loads((BALANCE/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    sources=['src/night_last_increment.py','src/national_conditional_increment.py','src/national_evening_train.py',
        'src/national_gan.py','src/national_matched_train.py','src/national_train.py','NIGHT_LAST_INCREMENT_PROTOCOL.md']
    lock=dict(seeds=SEEDS,generators=GENERATORS,epochs=EPOCHS,steps=STEPS,kappa=32.,pulse_weight=.1,
        sources={p:fingerprint(ROOT/p) for p in sources},cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        balancing_lock_sha256=fingerprint(BALANCE/'protocol_lock.json'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    for seed in SEEDS:
        for method in ['PLAIN','WEIGHT2','LDS','ALL_ROS','ROW_ROS','EPISODE_ROS']:
            for suffix in ['.pt','.json','_history.csv','_validation.parquet','_development_test.parquet']:
                source=BALANCE/f'{method}_{seed}{suffix}';dest=OUTPUT/source.name;digest=fingerprint(source)
                if dest.exists():assert fingerprint(dest)==digest
                else:shutil.copy2(source,dest)
                provenance.append(dict(source=str(source.relative_to(ROOT)),filename=dest.name,sha256=digest))
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            source=BALANCE/f'{kind}_anchors_{seed}.npy';dest=OUTPUT/source.name
            if dest.exists():assert fingerprint(dest)==fingerprint(source)
            else:shutil.copy2(source,dest)
        shutil.copy2(BALANCE/f'EPISODE_ROS_anchors_{seed}.npy',OUTPUT/f'anchors_{seed}.npy')
    source=BALANCE/'preprocessor_hour.npz';dest=OUTPUT/source.name
    if dest.exists():assert fingerprint(dest)==fingerprint(source)
    else:shutil.copy2(source,dest)
    write_json(OUTPUT/'reuse_provenance.json',provenance)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','gan','forecast','all'],default='all')
    args=parser.parse_args();OUTPUT.mkdir(parents=True,exist_ok=True);prepare()
    study=NightStudy(OUTPUT);study.prepare_night()
    if args.stage=='prepare':return
    if args.stage in ['gan','all']:
        for seed in SEEDS:
            for kind in GENERATORS:study.fit_generator(seed,kind);study.generate(seed,kind)
    if args.stage=='gan':return
    methods=[]
    for seed in SEEDS:
        for real in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            method=real+'_W2';anchor=torch.tensor(np.load(OUTPUT/f'{real}_anchors_{seed}.npy'),device='cuda')
            study.fit_forecaster(seed,method,True,anchor);methods.append((method,seed))
        anchor=torch.tensor(np.load(OUTPUT/f'anchors_{seed}.npy'),device='cuda')
        for kind in GENERATORS:
            labels=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')
            for weighted in [False,True]:
                method=kind+('_W2' if weighted else '_MSE')
                study.fit_forecaster(seed,method,weighted,anchor,labels);methods.append((method,seed))
    choices=[]
    for method,seed in methods:
        info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf-8'))
        choices.append(dict(method=method,seed=seed,best_epoch=info['best_epoch'],validation=info['validation']))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices,note='2023 development; no blind claims')
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
    else:write_json(path,frozen)
    for method,seed in methods:
        state=torch.load(OUTPUT/f'{method}_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(state['stations'],50).cuda();model.load_state_dict(state['state_dict'])
        study.save_predictions(method,seed,'development_test',study.predict(model,'development_test'));del model
    write_json(OUTPUT/'completion.json',dict(status='complete',new_generators=9,new_forecasters=27,reused_forecasters=18))
    study.log('NIGHT LAST INCREMENT STAGE COMPLETE')


if __name__=='__main__':main()
