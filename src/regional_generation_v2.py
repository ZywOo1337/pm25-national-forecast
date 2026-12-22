"""Pure-monitor matched label augmentation and past-OOF support controls."""
import argparse
import gc
import json
import random
import shutil
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from national_gan import ROOT,DATA,SEEDS,fingerprint,write_json,stamp
from precursor_train import PrecursorStudy,OUTPUT as PRECURSOR,FEATURES,WIDTH
from precursor_features import OLD
from national_train import score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_conditional_increment import IncrementGenerator,IncrementDiscriminator,increment_penalty
from national_last_balancing import OUTPUT as BALANCE
from night_last_increment import OUTPUT as PRIMARY
from pure_monitor_oof import OUTPUT as OOF
from night_label_donor import donor_ids
from night_alarm_calibration import calibration_cut
from report_national_comparison import ensemble

OUTPUT=ROOT/'results/regional_generation_v2'
KINDS=['EP','DONOR','GAN','DONOR_GATE','GAN_GATE']
NEW_METHODS=['REGION_W2','REGION_LDS']+[k+'_'+loss for k in ['EP','DONOR','GAN'] for loss in ['MSE','W2']]+['DONOR_GATE_MSE','GAN_GATE_MSE']
METHODS=['REGION']+NEW_METHODS
EPOCHS=60
STEPS=128


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


def save_array(path,values):
    if path.exists():np.testing.assert_array_equal(np.load(path),values)
    else:np.save(path,values)


def support_bounds(pool,index,hour,predictions):
    """Fit residual support with only observed training OOF rows; never impute support."""
    ids=pool.cohort_index.to_numpy();rows=index.iloc[ids]
    assert rows.split.eq('train').all()
    high=hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]>75
    fit=pool.loc[~pool.diagnostic].copy();fit['origin_last_high']=high[~pool.diagnostic]
    fit['teacher']=predictions[fit.cohort_index.to_numpy()]
    fit=fit.loc[np.isfinite(fit.teacher)].copy()
    fit['residual']=index.iloc[fit.cohort_index.to_numpy()].label_pm25.to_numpy(dtype='float64')-fit.teacher
    parents={int(c):np.quantile(f.residual,[.01,.99]) for c,f in fit.groupby('category')}
    records=[]
    for c in range(4):
        for h in [False,True]:
            g=fit.loc[fit.category.eq(c)&fit.origin_last_high.eq(h)];n=len(g);e=g.episode_key.nunique()
            alpha=e/(e+32.) if n>=128 and e>=32 else 0.
            own=np.quantile(g.residual,[.01,.99]) if n else parents[c]
            bounds=alpha*own+(1-alpha)*parents[c]
            records.append(dict(category=c,origin_last_high=h,rows=n,proxy_episodes=int(e),alpha=alpha,
                parent_low=float(parents[c][0]),parent_high=float(parents[c][1]),low=float(bounds[0]),high=float(bounds[1])))
    return pd.DataFrame(records)


def gate_labels(candidate,truth,teacher,category,last_high,bounds):
    assert len(candidate)==len(truth)==len(teacher)==len(category)==len(last_high)
    assert np.isin(category,[0,1,2,3]).all() and len(bounds)==8
    lo=np.empty(len(candidate));hi=np.empty(len(candidate))
    for r in bounds.itertuples(index=False):
        mask=(category==r.category)&(last_high==r.origin_last_high);lo[mask]=r.low;hi[mask]=r.high
    available=np.isfinite(teacher);residual=candidate.astype('float64')-teacher
    accepted=available&np.isfinite(candidate)&(residual>=lo)&(residual<=hi)
    labels=np.where(accepted,candidate,truth).astype('float32')
    reason=np.where(~available,0,np.where(accepted,2,1)).astype('int8') # 0 missing,1 rejected,2 accepted
    return labels,reason


class RegionalGenerator(IncrementGenerator):
    def __init__(self,**config):
        super().__init__(**config);self.context.lstm=nn.LSTM(WIDTH,48,batch_first=True)


class RegionalDiscriminator(IncrementDiscriminator):
    def __init__(self,stations,clusters):
        super().__init__(stations,clusters);self.context.lstm=nn.LSTM(WIDTH,48,batch_first=True)


class RegionalStudy(PrecursorStudy):
    def __init__(self):
        super().__init__(OUTPUT);self.active='REGION';self.cache=OUTPUT/'cache';self.cache.mkdir(exist_ok=True)

    def descriptors(self,ids):
        x=self.inputs(ids)
        return torch.cat([x[:,-1,:6],x[:,:,:6].mean(1),(x[:,-1,0]-x[:,0,0])[:,None],
            x[:,:,0].std(1,unbiased=False)[:,None],x[:,-1,[38,42,44,48]],x[:,-1,62:74],self.season[ids]],1)

    def prepare_pool(self):
        original=pd.read_parquet(PRIMARY/'cache/high_context.parquet');pool=original.drop(columns='cluster').copy()
        ids=pool.cohort_index.to_numpy();assert self.index.iloc[ids].split.eq('train').all()
        assert (self.labels[ids]>75).all();self.high_ids=torch.tensor(ids,device='cuda')
        rng=np.random.default_rng(42);train=self.positions['train'].cpu().numpy()
        representative=np.r_[rng.choice(train[self.labels[train]>75],512,False),rng.choice(train[self.labels[train]<=75],512,False)]
        x=self.descriptors(torch.tensor(representative,device='cuda')).cpu().numpy().astype('float64')
        path=self.cache/'cluster_parameters.npz'
        if not path.exists():
            scaler=StandardScaler().fit(x);z=scaler.transform(x);fitted=None
            for damping,max_iter in [(.9,500),(.95,1000)]:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    ap=AffinityPropagation(damping=damping,max_iter=max_iter,convergence_iter=30,random_state=42).fit(z)
                if not any(issubclass(w.category,ConvergenceWarning) for w in caught) and len(ap.cluster_centers_indices_)>1:
                    fitted=ap;break
            assert fitted is not None,'Pure-monitor AP failed; no silent fallback'
            np.savez(path,mean=scaler.mean_,std=scaler.scale_,centers=fitted.cluster_centers_,representative=representative,
                exemplars=representative[fitted.cluster_centers_indices_])
            write_json(self.cache/'cluster_metadata.json',dict(clusters=len(fitted.cluster_centers_),damping=damping,iterations=int(fitted.n_iter_),no_meteorology=True))
        ap=np.load(path);np.testing.assert_array_equal(ap['representative'],representative)
        assigned=[]
        for chunk in self.high_ids.split(4096):
            d=(self.descriptors(chunk).cpu().numpy().astype('float64')-ap['mean'])/ap['std']
            assigned.append(((d[:,None]-ap['centers'][None])**2).sum(2).argmin(1))
        pool['cluster']=np.concatenate(assigned).astype('int64')
        path=self.cache/'high_context.parquet'
        if path.exists():pd.testing.assert_frame_equal(pool,pd.read_parquet(path))
        else:pool.to_parquet(path,index=False)
        self.pool=pool;self.category=torch.tensor(pool.category.to_numpy(),device='cuda');self.cluster=torch.tensor(pool.cluster.to_numpy(),device='cuda')
        self.high_x=torch.cat([self.inputs(chunk) for chunk in self.high_ids.split(4096)])
        rows=self.index.iloc[ids];previous=self.raw[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]
        labels=self.labels[ids];fit=~pool.diagnostic.to_numpy();mean=[];std=[]
        for c in range(4):
            values=labels[(pool.category.to_numpy()==c)&fit].astype('float64')
            if c%2:values=np.log(values-150)
            else:
                fraction=np.clip((values-75)/75,1e-5,1-1e-5);values=np.log(fraction/(1-fraction))
            mean.append(float(values.mean()));std.append(max(float(values.std()),1e-6))
        scale=float((labels[fit]-previous[fit]).astype('float64').std())
        self.config=dict(stations=self.raw.shape[1],clusters=len(ap['centers']),mean=mean,std=std,delta_scale=scale)
        self.previous=torch.tensor(previous,device='cuda');self.delta=torch.tensor((labels-previous)/scale,device='cuda')
        self.fit_groups=[torch.tensor(np.flatnonzero(fit&(pool.category.to_numpy()==c)),device='cuda') for c in range(4)]
        self.diagnostic=torch.tensor(np.flatnonzero(~fit),device='cuda')
        write_json(self.cache/'generator_config.json',self.config)
        support=pd.read_parquet(OOF/'MSE_main_train_support.parquet');main=self.index.loc[self.index.split.eq('train')]
        np.testing.assert_array_equal(support.station,main.station);np.testing.assert_array_equal(support.target_date,main.target_date)
        np.testing.assert_array_equal(support.label_pm25,main.label_pm25)
        prediction=np.full(len(self.index),np.nan);prediction[self.positions['train'].cpu().numpy()]=support.prediction.to_numpy()
        hour=np.load(OLD/'hour_features.npy',mmap_mode='r');bounds=support_bounds(pool,self.index,hour,prediction)
        bounds.to_csv(self.cache/'oof_support_bounds.csv',index=False)
        for seed in SEEDS:
            anchor=np.load(OUTPUT/f'anchors_{seed}.npy');draws,table=donor_ids(seed,pool,self.index,self.raw,hour,anchor)
            table.to_csv(OUTPUT/f'donor_group_support_{seed}.csv',index=False)
            donor=draws['GROUP_DONOR'];save_array(OUTPUT/f'DONOR_donor_ids_{seed}.npy',donor)
            save_array(OUTPUT/f'DONOR_synthetic_y_{seed}.npy',self.labels[donor])
        self.teacher=prediction;self.bounds=bounds;self.raw_hour=hour
        log(f'PURE-MONITOR POOL prepared: high={len(pool)}, fit={int(fit.sum())}, clusters={self.config["clusters"]}')

    def context(self,ids):
        global_ids=self.high_ids[ids]
        return self.high_x[ids],self.stations[global_ids],self.cluster[ids],self.season[global_ids],self.category[ids],self.previous[ids]

    def fit_generator(self,seed):
        marker=OUTPUT/f'GAN_generator_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text())['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        g=RegionalGenerator(**self.config).cuda();d=RegionalDiscriminator(self.config['stations'],self.config['clusters']).cuda()
        og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(.5,.9));od=torch.optim.Adam(d.parameters(),lr=2e-4,betas=(.5,.9))
        rng=torch.Generator(device='cuda').manual_seed(seed+10000);last=OUTPUT/f'GAN_last_{seed}.pt';history=[];first=1
        if last.exists():
            state=torch.load(last,map_location='cuda',weights_only=True)
            for obj,key in [(g,'g'),(d,'d'),(og,'og'),(od,'od')]:obj.load_state_dict(state[key])
            torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu());rng.set_state(state['sampling_rng'].cpu())
            history=pd.read_csv(OUTPUT/f'GAN_history_{seed}.csv').to_dict('records')[:state['epoch']];first=state['epoch']+1
        criterion=nn.BCEWithLogitsLoss()
        for epoch in range(first,EPOCHS+1):
            tick=time.perf_counter();g.train();d.train();totals=torch.zeros(3,device='cuda')
            for step in range(STEPS):
                ids=torch.cat([group[torch.randint(len(group),(128,),device='cuda',generator=rng)] for group in self.fit_groups])
                context=self.context(ids);real=self.delta[ids]
                for p in d.parameters():p.requires_grad_(True)
                od.zero_grad(set_to_none=True)
                with torch.no_grad():fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                logits=d(torch.cat([real,fake]),*(torch.cat([v,v]) for v in context))
                ld=criterion(logits,torch.cat([torch.full((512,),.9,device='cuda'),torch.zeros(512,device='cuda')]))
                assert torch.isfinite(ld);ld.backward();nn.utils.clip_grad_norm_(d.parameters(),1);od.step()
                for p in d.parameters():p.requires_grad_(False)
                og.zero_grad(set_to_none=True);fake=g(torch.randn(512,16,device='cuda',generator=rng),*context)
                day=increment_penalty(fake,real,context[0],context[4])
                lg=criterion(d(fake,*context),torch.ones(512,device='cuda'))+.1*day
                assert torch.isfinite(lg);lg.backward();nn.utils.clip_grad_norm_(g.parameters(),1);og.step()
                totals+=torch.stack([ld.detach(),lg.detach(),day.detach()])
            v=(totals/STEPS).cpu().numpy();row=dict(epoch=epoch,D=float(v[0]),G=float(v[1]),day=float(v[2]),seconds=time.perf_counter()-tick)
            history.append(row);pd.DataFrame(history).to_csv(OUTPUT/f'GAN_history_{seed}.csv',index=False)
            tmp=last.with_suffix('.tmp.pt');torch.save(dict(g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),epoch=epoch,
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampling_rng=rng.get_state()),tmp);tmp.replace(last)
            log(f'GAN seed={seed} epoch={epoch}/{EPOCHS} day={v[2]:.4f} seconds={row["seconds"]:.1f}')
        path=OUTPUT/f'GAN_generator_{seed}.pt';torch.save(dict(state_dict=g.state_dict(),config=self.config,seed=seed,epochs=EPOCHS,input_features=WIDTH),path)
        write_json(marker,dict(status='complete',seed=seed,epochs=EPOCHS,checkpoint_sha256=fingerprint(path)))
        del g,d,og,od;torch.cuda.empty_cache()

    def generation(self,seed,diagnostic=False):
        state=torch.load(OUTPUT/f'GAN_generator_{seed}.pt',map_location='cuda',weights_only=True)
        g=RegionalGenerator(**state['config']).cuda();g.load_state_dict(state['state_dict']);g.eval()
        anchor=self.high_ids[self.diagnostic].cpu().numpy() if diagnostic else np.load(OUTPUT/f'anchors_{seed}.npy')
        positions=torch.tensor(pd.Index(self.pool.cohort_index).get_indexer(anchor),device='cuda');assert (positions>=0).all()
        rng=torch.Generator(device='cuda').manual_seed(seed+(30000 if diagnostic else 20000));labels=[]
        low75=torch.nextafter(torch.tensor(75.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
        low150=torch.nextafter(torch.tensor(150.,device='cuda'),torch.tensor(float('inf'),device='cuda'))
        with torch.inference_mode():
            for ids in positions.split(2048):
                context=self.context(ids);delta=g(torch.randn(len(ids),16,device='cuda',generator=rng),*context);label=g.label(delta,context[-1])
                label=torch.where(context[4].remainder(2).bool(),label.clamp_min(low150),label.clamp(min=low75,max=150))
                assert torch.isfinite(label).all();labels.append(label.cpu().numpy())
        del g;return anchor,np.concatenate(labels)

    def make_labels(self,seed):
        anchor,labels=self.generation(seed);save_array(OUTPUT/f'GAN_synthetic_y_{seed}.npy',labels)
        _,diagnostic=self.generation(seed,True);save_array(OUTPUT/f'GAN_diagnostic_y_{seed}.npy',diagnostic)
        rows=self.index.iloc[anchor];cats=self.pool.set_index('cohort_index').loc[anchor].category.to_numpy()
        high=self.raw_hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]>75
        records=[]
        for kind in ['DONOR','GAN']:
            candidate=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')
            label,reason=gate_labels(candidate,self.labels[anchor],self.teacher[anchor],cats,high,self.bounds)
            save_array(OUTPUT/f'{kind}_GATE_synthetic_y_{seed}.npy',label);save_array(OUTPUT/f'{kind}_GATE_reason_{seed}.npy',reason)
            for c in range(4):
                mask=cats==c;records.append(dict(kind=kind,seed=seed,category=c,n=int(mask.sum()),
                    missing=int((mask&(reason==0)).sum()),rejected=int((mask&(reason==1)).sum()),accepted=int((mask&(reason==2)).sum())))
        pd.DataFrame(records).to_csv(OUTPUT/f'gate_coverage_{seed}.csv',index=False)

    def fit_forecaster(self,method,seed):
        marker=OUTPUT/f'{method}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text())['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],WIDTH).cuda();init=initial_hash(model)
        assert init==json.loads((OUTPUT/f'REGION_{seed}.json').read_text())['initial_sha256']
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        train=self.positions['train'];n_real=len(train);kind=method.rsplit('_',1)[0];n_extra=0 if kind=='REGION' else 199248
        anchor=torch.tensor(np.load(OUTPUT/f'anchors_{seed}.npy'),device='cuda') if n_extra else None
        ids_all=torch.cat([train,anchor]) if n_extra else train
        fake_values=None if kind in ['REGION','EP'] else np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')
        fake=None if fake_values is None else torch.tensor(fake_values/self.scale,device='cuda')
        fake_high=None if fake_values is None else torch.tensor(fake_values>75,device='cuda')
        checkpoint=OUTPUT/f'{method}_{seed}.pt';path=OUTPUT/f'{method}_{seed}_history.csv';history=[];best=float('inf');best_epoch=0
        if path.exists():shutil.copy2(path,OUTPUT/f'{method}_{seed}_interrupted_{int(time.time())}.csv')
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(ids_all),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
            for positions in order.split(2048):
                ids=ids_all[positions];target=self.y[ids].clone();high=self.high[ids].clone()
                if fake is not None:
                    extra=positions>=n_real;local=positions[extra]-n_real;target[extra]=fake[local];high[extra]=fake_high[local]
                w=self.lds[positions] if method.endswith('_LDS') else (torch.where(high,2.,1.) if method.endswith('_W2') else torch.ones(len(ids),device='cuda'))
                optimizer.zero_grad(set_to_none=True);p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                numerator=((p-target).square()*w).sum();denominator=w.sum();loss=numerator/denominator
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
            prediction=self.predict(model,'validation');m=score(self.labels[self.index.split.eq('validation')],prediction)
            if m['selection_score']<best-.001:
                best=m['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=WIDTH,method=method,seed=seed,
                    epoch=epoch,initial_sha256=init,no_meteorology=True,information='REGION',n_extra=n_extra),checkpoint)
            history.append(dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**m));pd.DataFrame(history).to_csv(path,index=False)
            log(f'{method} seed={seed} epoch={epoch} val={m["RMSE"]:.3f}/{m["RMSE_high"]:.3f} best={best_epoch} seconds={history[-1]["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        val=self.save_predictions(method,seed,'validation',self.predict(model,'validation'));np.testing.assert_allclose(val['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',method=method,seed=seed,best_epoch=best_epoch,epochs_run=len(history),all_real_rows=n_real,
            n_extra=n_extra,initial_sha256=init,checkpoint_sha256=fingerprint(checkpoint),validation=val,parameter_count=sum(p.numel() for p in model.parameters())))
        del model,optimizer;torch.cuda.empty_cache()


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for directory in [PRECURSOR,PRIMARY,OOF]:assert json.loads((directory/'verification.json').read_text())['status']=='passed'
    metrics=pd.read_csv(PRECURSOR/'metrics.csv');info=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation')&metrics.kind.isin(['BASE','PM10','REGION','BOTH'])]
    assert info.sort_values('selection_score').iloc[0]['kind']=='REGION'
    sources=['src/regional_generation_v2.py','REGIONAL_GENERATION_V2_PROTOCOL.md','src/pure_monitor_oof.py','PURE_MONITOR_OOF_PROTOCOL.md','src/precursor_train.py','src/precursor_features.py',
        'src/national_conditional_increment.py','src/night_label_donor.py','src/national_train.py','src/national_matched_train.py',
        'src/night_alarm_calibration.py','src/national_evening_train.py','src/national_lds.py']
    inputs=[PRECURSOR/'verification.json',PRECURSOR/'protocol_lock.json',FEATURES/'completion.json',PRIMARY/'cache/high_context.parquet',
        OOF/'verification.json',OOF/'MSE_main_train_support.parquet',FEATURES/'cohort.parquet']
    inputs += [PRECURSOR/f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]
    inputs += [BALANCE/f'EPISODE_ROS_anchors_{s}.npy' for s in SEEDS]
    lock=dict(methods=METHODS,seeds=SEEDS,information='REGION',epochs=EPOCHS,steps=STEPS,n_extra=199248,
        sources={p:fingerprint(ROOT/p) for p in sources},inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in inputs})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text())==lock,'Changed source/input: new output directory required'
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    for name in [f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]+[f'REGION_{s}{suffix}' for s in SEEDS for suffix in ['.pt','.json','_history.csv','_validation.parquet']]:
        source=PRECURSOR/name;dest=OUTPUT/name
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)
        provenance.append(dict(source=str(source.relative_to(ROOT)),destination=name,sha256=fingerprint(source)))
    for seed in SEEDS:
        source=BALANCE/f'EPISODE_ROS_anchors_{seed}.npy';dest=OUTPUT/f'anchors_{seed}.npy'
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)
    write_json(OUTPUT/'reuse_provenance.json',provenance)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','gan','forecast','all'],default='all');args=parser.parse_args()
    while not (OOF/'completion.json').exists():time.sleep(20)
    assert json.loads((OOF/'verification.json').read_text())['no_numeric_meteorology']
    prepare();study=RegionalStudy();study.prepare_pool()
    if args.stage=='prepare':return
    if args.stage in ['gan','all']:
        for seed in SEEDS:study.fit_generator(seed);study.make_labels(seed)
    if args.stage=='gan':return
    del study.high_x;gc.collect();torch.cuda.empty_cache()
    for seed in SEEDS:
        for method in NEW_METHODS:study.fit_forecaster(method,seed)
    choices=[];cuts=[]
    for method in METHODS:
        for seed in SEEDS:
            i=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choices.append(dict(method=method,seed=seed,best_epoch=i['best_epoch'],
                validation=i['validation'],checkpoint_sha256=i['checkpoint_sha256']))
        frames=[pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS]
        for seed,frame in zip(SEEDS+['ensemble'],frames+[ensemble(frames)]):
            for q in [.01,.02,.05]:cuts.append(dict(method=method,seed=str(seed),nominal_validation_FPR=q,prediction_cut=calibration_cut(frame.y,frame.prediction,q)))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices,validation_alarm_cuts=cuts,protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text())==frozen
    else:write_json(path,frozen)
    for c in choices:
        state=torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(study.raw.shape[1],WIDTH).cuda();model.load_state_dict(state['state_dict'])
        for split in ['development_test','development_2024']:study.save_predictions(c['method'],c['seed'],split,study.predict(model,split))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=30,reused_forecasters=3,new_generators=3,input_features=WIDTH))
    log('REGIONAL GENERATION STUDY COMPLETE')


if __name__=='__main__':main()
