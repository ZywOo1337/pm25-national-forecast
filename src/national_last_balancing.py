"""Fair same-information balancing controls, including equal-budget non-targeted replay."""
import argparse
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT, DATA, BASE, SEEDS, fingerprint, write_json
from national_evening_train import EveningStudy, initial_hash
from national_matched_train import MatchedForecast
from national_train import score
from national_lds import fit_weights
from national_event_composition import classify, CLASSES

OUTPUT=ROOT/'results/national_last_balancing_v1'
OLD=ROOT/'results/national_evening_v1'
COMPOSITION=ROOT/'results/national_event_composition_v1'
KINDS=['WEIGHT2','LDS','ALL_ROS','ROW_ROS','EPISODE_ROS']


def prepare():
    assert json.loads((OLD/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    sources=['src/national_last_balancing.py','src/national_evening_train.py','src/national_evening_features.py',
        'src/national_gan.py','src/national_matched_train.py','src/national_train.py','src/national_lds.py',
        'src/national_event_composition.py','LAST_BALANCING_PROTOCOL.md']
    lock=dict(seeds=SEEDS,kinds=KINDS,extra_ratio=.10,information='LAST only; same50 input dimensions',
        source_hashes={p:fingerprint(ROOT/p) for p in sources},cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        old_protocol_sha256=fingerprint(OLD/'protocol_lock.json'),hour_stats_sha256=fingerprint(OLD/'preprocessor_hour.npz'),
        feature_sha256=fingerprint(ROOT/'data/national_evening_v1/hour_features.npy'),
        inventory_sha256=fingerprint(ROOT/'results/national_event_sampling_v1/high_candidate_inventory.parquet'),
        composition_protocol_sha256=fingerprint(COMPOSITION/'protocol_lock.json'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock,'Changed source/protocol: new run needed'
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    for seed in SEEDS:
        for suffix in ['.pt','.json','_history.csv','_validation.parquet','_development_test.parquet']:
            source=OLD/f'LAST_{seed}{suffix}';dest=OUTPUT/f'PLAIN_{seed}{suffix}';digest=fingerprint(source)
            if dest.exists():assert fingerprint(dest)==digest
            else:shutil.copy2(source,dest)
            provenance.append(dict(source=str(source.relative_to(ROOT)),filename=dest.name,sha256=digest))
    source=OLD/'preprocessor_hour.npz';dest=OUTPUT/'preprocessor_hour.npz'
    if dest.exists():assert fingerprint(dest)==fingerprint(source)
    else:shutil.copy2(source,dest)
    provenance.append(dict(source=str(source.relative_to(ROOT)),filename=dest.name,sha256=fingerprint(source)))
    index=pd.read_parquet(BASE/'cohort.parquet');train=np.flatnonzero(index.split.eq('train'));count=int(np.ceil(.10*len(train)))
    inv=pd.read_parquet(ROOT/'results/national_event_sampling_v1/high_candidate_inventory.parquet');inv['stratum']=classify(inv)
    lookup=inv.set_index('cohort_index');summaries=[]
    for seed in SEEDS:
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            if kind=='ALL_ROS':anchor=np.random.default_rng(seed).choice(train,count,replace=True)
            else:
                arm='ROW_CEPISODE' if kind=='ROW_ROS' else 'EPISODE_CEPISODE'
                original=COMPOSITION/arm/f'anchors_{seed}.npy';anchor=np.load(original)
                provenance.append(dict(source=str(original.relative_to(ROOT)),filename=f'{kind}_anchors_{seed}.npy',sha256=fingerprint(original)))
            path=OUTPUT/f'{kind}_anchors_{seed}.npy'
            if path.exists():np.testing.assert_array_equal(anchor,np.load(path))
            else:
                if kind=='ALL_ROS':np.save(path,anchor)
                else:shutil.copy2(original,path)
            assert len(anchor)==count and index.iloc[anchor].split.eq('train').all()
            high=int(index.iloc[anchor].label_pm25.gt(75).sum())
            row=dict(kind=kind,seed=seed,n_extra=count,distinct_rows=len(np.unique(anchor)),high_rows=high,
                anchors_sha256=fingerprint(path))
            if kind!='ALL_ROS':
                counts=lookup.loc[anchor].stratum.value_counts().reindex(CLASSES,fill_value=0)
                row.update({c:int(counts[c]) for c in CLASSES});assert high==count
            summaries.append(row)
        row_anchor=np.load(OUTPUT/f'ROW_ROS_anchors_{seed}.npy');episode_anchor=np.load(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy')
        a=lookup.loc[row_anchor].stratum.value_counts().reindex(CLASSES,fill_value=0)
        b=lookup.loc[episode_anchor].stratum.value_counts().reindex(CLASSES,fill_value=0)
        np.testing.assert_array_equal(a,b)
    pd.DataFrame(summaries).to_csv(OUTPUT/'anchor_summary.csv',index=False)
    write_json(OUTPUT/'reuse_provenance.json',provenance)


class BalancingStudy(EveningStudy):
    def __init__(self,output):
        super().__init__(output);self.active_arm='LAST'
        train=self.positions['train'].cpu().numpy()
        weights,table,kernel=fit_weights(self.labels[train])
        path=output/'training_lds_weights.npy'
        if path.exists():np.testing.assert_array_equal(np.load(path),weights)
        else:np.save(path,weights)
        table.to_csv(output/'label_density_weights.csv',index=False);np.save(output/'lds_kernel.npy',kernel)
        self.weight2=torch.tensor(np.where(self.labels[train]>75,2.,1.),dtype=torch.float32,device='cuda')
        self.lds=torch.tensor(weights,device='cuda')

    def fit_balanced(self,kind,seed):
        marker=self.output/f'{kind}_{seed}.json'
        if marker.exists():
            assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete'
            self.log(f'Kept complete {kind} seed={seed}');return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],50).cuda();init=initial_hash(model)
        assert init==json.loads((self.output/f'PLAIN_{seed}.json').read_text(encoding='utf-8'))['initial_sha256']
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        n_real=len(self.positions['train']);extra=0;anchor=None
        if kind.endswith('ROS'):
            anchor=torch.tensor(np.load(self.output/f'{kind}_anchors_{seed}.npy'),device='cuda');extra=len(anchor)
        training_ids=torch.cat([self.positions['train'],anchor]) if extra else self.positions['train']
        weights=self.weight2 if kind=='WEIGHT2' else (self.lds if kind=='LDS' else None)
        checkpoint=self.output/f'{kind}_{seed}.pt';history_path=self.output/f'{kind}_{seed}_history.csv'
        if history_path.exists():shutil.copy2(history_path,self.output/f'{kind}_{seed}_interrupted_history_{int(time.time())}.csv')
        started=time.perf_counter();best=float('inf');best_epoch=0;history=[]
        self.log(f'TRAIN {kind} seed={seed}; original={n_real}, extra={extra}, LAST input50, same init={init[:12]}')
        for epoch in range(1,31):
            model.train();tick=time.perf_counter();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(training_ids),device='cuda',generator=rng)
            total_num=torch.zeros((),device='cuda');total_den=torch.zeros((),device='cuda')
            for positions in order.split(2048):
                ids=training_ids[positions];optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                errors=(p-self.y[ids]).square()
                if weights is None:numerator=errors.sum();denominator=len(ids)
                else:
                    w=weights[positions];numerator=(errors*w).sum();denominator=w.sum()
                loss=numerator/denominator
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite balancing loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                total_num+=numerator.detach();total_den+=denominator
            p=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],p)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=50,hidden=48,
                    seed=seed,kind=kind,epoch=epoch,target_scale=self.scale,initial_sha256=init,validation_score=best),checkpoint)
            row=dict(epoch=epoch,train_normalized_loss=float(total_num/total_den),seconds=time.perf_counter()-tick,**metrics)
            history.append(row);pd.DataFrame(history).to_csv(history_path,index=False)
            self.log(f'{kind} seed={seed} epoch={epoch} validation={metrics["RMSE"]:.3f}, high={metrics["RMSE_high"]:.3f}, best={best_epoch}, seconds={row["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        p=self.predict(model,'validation');metrics=self.save_predictions(kind,seed,'validation',p)
        np.testing.assert_allclose(metrics['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',kind=kind,seed=seed,all_real_rows=n_real,n_extra=extra,initial_sha256=init,
            best_epoch=best_epoch,epochs_run=len(history),seconds=time.perf_counter()-started,validation=metrics,checkpoint_sha256=fingerprint(checkpoint)))
        del model,optimizer;torch.cuda.empty_cache();self.log(f'FINISHED {kind} seed={seed}')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','evaluate','all'],default='all')
    args=parser.parse_args();OUTPUT.mkdir(parents=True,exist_ok=True);prepare()
    if args.stage=='prepare':return
    study=BalancingStudy(OUTPUT)
    if args.stage in ['all','train']:
        for seed in SEEDS:
            for kind in KINDS:study.fit_balanced(kind,seed)
        choices=[]
        for kind in KINDS:
            for seed in SEEDS:
                info=json.loads((OUTPUT/f'{kind}_{seed}.json').read_text(encoding='utf-8'))
                assert info['status']=='complete'
                choices.append(dict(kind=kind,seed=seed,best_epoch=info['best_epoch'],validation=info['validation']))
        frozen=dict(status='frozen_before_new_development_predictions',choices=choices,
            note='2022 checkpoints only; PLAIN 2023 reused; entire2023 remains development')
        path=OUTPUT/'selection.json'
        if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
        else:write_json(path,frozen)
    if args.stage=='train':return
    choices=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))['choices']
    for choice in choices:
        kind,seed=choice['kind'],choice['seed']
        state=torch.load(OUTPUT/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(state['stations'],50).cuda();model.load_state_dict(state['state_dict'])
        study.save_predictions(kind,seed,'development_test',study.predict(model,'development_test'))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=15,reused_forecasters=3,information='LAST',new_GAN=False))
    study.log('LAST-INFORMATION FAIR BALANCING CONTROLS COMPLETE')


if __name__=='__main__':main()
