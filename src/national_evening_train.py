"""Same-width/same-initialization real-data controls for late-day observed information."""
import argparse
import gc
import hashlib
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT, DATA, BASE, Study, SEEDS, fingerprint, write_json
from national_train import fit_transform, gather, score
from national_matched_train import MatchedForecast
from national_evening_features import OUTPUT as HOUR_DATA, FEATURES

OUTPUT=ROOT/'results/national_evening_v1'
ARMS=['PAD_ZERO','LAST','EVENING']


def initial_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class EveningStudy(Study):
    def __init__(self,output,fit_stats=False):
        super().__init__(output)
        raw=np.load(HOUR_DATA/'hour_features.npy',mmap_mode='r')
        if fit_stats:
            normalized,stats=fit_transform(raw,self.index.loc[self.index.split.eq('train')])
            path=output/'preprocessor_hour.npz'
            if path.exists():
                saved=np.load(path)
                for key,value in stats.items():np.testing.assert_array_equal(saved[key],value)
            else:np.savez(path,**stats)
        else:
            from national_gan import normalize
            normalized=normalize(raw,np.load(output/'preprocessor_hour.npz'))
        self.hour=torch.from_numpy(normalized).cuda();del normalized;gc.collect()
        self.masks={arm:torch.zeros(12,dtype=torch.float32,device='cuda') for arm in ARMS}
        self.masks['LAST'][[0,4,6,10]]=1.;self.masks['EVENING'][:]=1.
        self.active_arm='PAD_ZERO'

    def inputs(self,ids):
        old=super().inputs(ids)
        if self.active_arm=='PAD_ZERO':hour=torch.zeros(len(ids),7,12,device='cuda')
        else:hour=gather(self.hour,self.days[ids],self.stations[ids])*self.masks[self.active_arm]
        return torch.cat([old,hour],dim=2)

    def fit_real(self,arm,seed):
        marker=self.output/f'{arm}_{seed}.json'
        if marker.exists():
            info=json.loads(marker.read_text(encoding='utf-8'));assert info['status']=='complete'
            self.log(f'Kept completed {arm} seed={seed}');return
        self.active_arm=arm
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],50).cuda();init=initial_hash(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        checkpoint=self.output/f'{arm}_{seed}.pt';path=self.output/f'{arm}_{seed}_history.csv'
        if path.exists():shutil.copy2(path,self.output/f'{arm}_{seed}_interrupted_history_{int(time.time())}.csv')
        started=time.perf_counter();history=[];best=float('inf');best_epoch=0
        self.log(f'TRAIN {arm} seed={seed}; all real={len(self.positions["train"])}; input50; init={init[:12]}')
        for epoch in range(1,31):
            model.train();tick=time.perf_counter()
            rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(self.positions['train']),device='cuda',generator=rng)
            loss_sum=torch.zeros((),device='cuda')
            for positions in order.split(2048):
                ids=self.positions['train'][positions]
                optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                loss=(p-self.y[ids]).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite evening forecast loss')
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                loss_sum+=loss.detach()*len(ids)
            p=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],p)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),stations=self.raw.shape[1],input_features=50,
                    hidden=48,arm=arm,seed=seed,epoch=epoch,target_scale=self.scale,validation_score=best,initial_sha256=init),checkpoint)
            row=dict(epoch=epoch,train_normalized_loss=float(loss_sum/len(self.positions['train'])),seconds=time.perf_counter()-tick,**metrics)
            history.append(row);pd.DataFrame(history).to_csv(path,index=False)
            self.log(f'{arm} seed={seed} epoch={epoch} validation_RMSE={metrics["RMSE"]:.3f} high={metrics["RMSE_high"]:.3f} best={best_epoch}, seconds={row["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        p=self.predict(model,'validation');metrics=self.save_predictions(arm,seed,'validation',p)
        np.testing.assert_allclose(metrics['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',arm=arm,seed=seed,input_features=50,all_real_rows=len(self.positions['train']),
            initial_sha256=init,best_epoch=best_epoch,epochs_run=len(history),seconds=time.perf_counter()-started,
            validation=metrics,checkpoint_sha256=fingerprint(checkpoint)))
        del model,optimizer;torch.cuda.empty_cache();self.log(f'FINISHED {arm} seed={seed}')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','evaluate','all'],default='all')
    args=parser.parse_args();OUTPUT.mkdir(parents=True,exist_ok=True)
    hour_meta=json.loads((HOUR_DATA/'metadata.json').read_text(encoding='utf-8'));assert hour_meta['status']=='complete'
    sources=['src/national_evening_train.py','src/national_evening_features.py','src/national_train.py',
        'src/national_matched_train.py','src/national_gan.py','EVENING_INFORMATION_PROTOCOL.md']
    locked=dict(seeds=SEEDS,arms=ARMS,input_features=50,no_augmentation=True,
        source_hashes={p:fingerprint(ROOT/p) for p in sources},cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        hour_data_lock_sha256=fingerprint(HOUR_DATA/'protocol_lock.json'),feature_sha256=fingerprint(HOUR_DATA/'hour_features.npy'),
        air_stats_sha256=fingerprint(BASE/'preprocessor_air.npz'),met_stats_sha256=fingerprint(BASE/'preprocessor_weather.npz'))
    assert locked['feature_sha256']==hour_meta['feature_sha256']
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==locked,'Source/configuration changed: new run needed'
    else:
        write_json(path,locked)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    study=EveningStudy(OUTPUT,fit_stats=True)
    used_raw=np.load(HOUR_DATA/'hour_features.npy',mmap_mode='r')
    for split in ['validation','development_test']:
        f=study.index.loc[study.index.split.eq(split)]
        d=f.target_date_index.to_numpy()-1;s=f.station_index.to_numpy()
        last=used_raw[d,s,0];late=used_raw[d,s,1]
        assert np.isfinite(last).all()
        # These fixed raw-observation references do not tune any learned model.
        study.save_predictions('LastObservedPersistence',0,split,last)
        study.save_predictions('Late6Persistence',0,split,np.where(np.isfinite(late),late,study.raw[d,s,0]))
    study.log('Prepared training-only hourly normalization; same cohort, residual daily base, no augmentation')
    if args.stage=='prepare':return
    if args.stage in ['all','train']:
        for seed in SEEDS:
            for arm in ARMS:study.fit_real(arm,seed)
        choices=[]
        for seed in SEEDS:
            infos=[json.loads((OUTPUT/f'{arm}_{seed}.json').read_text(encoding='utf-8')) for arm in ARMS]
            assert len({info['initial_sha256'] for info in infos})==1
            for info in infos:choices.append(dict(arm=info['arm'],seed=seed,best_epoch=info['best_epoch'],validation=info['validation']))
        frozen=dict(status='frozen_before_learned_development_predictions',choices=choices,
            note='Only 2022 checkpoint choice; 2023 was previously viewed development data')
        path=OUTPUT/'selection.json'
        if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
        else:write_json(path,frozen)
    if args.stage=='train':return
    choices=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))['choices']
    for choice in choices:
        arm,seed=choice['arm'],choice['seed'];study.active_arm=arm
        state=torch.load(OUTPUT/f'{arm}_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(state['stations'],50).cuda();model.load_state_dict(state['state_dict'])
        study.save_predictions(arm,seed,'development_test',study.predict(model,'development_test'))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_models=9,source_hour_features=FEATURES,
        no_GAN=True,identical_initialization_verified_per_seed=True))
    study.log('EVENING INFORMATION EXPERIMENT COMPLETE')


if __name__=='__main__':main()
