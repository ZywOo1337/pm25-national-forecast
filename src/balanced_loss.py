"""CVPR2022 BMC loss, attributed baseline with immutable matched controls."""
import argparse
import ctypes
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from national_gan import ROOT, DATA, SEEDS, fingerprint, write_json, stamp
from precursor_train import PrecursorStudy, OUTPUT as INFO, FEATURES, WIDTH
from precursor_features import OLD
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_train import score
from report_national_comparison import ensemble
from regional_generation_v2 import OUTPUT as CORE

OUTPUT=ROOT/'results/balanced_loss_v1'
SCENE=ROOT/'results/scene_dependence_v1'
METHODS=['REGION_BMC','EP_BMC','NN_LABEL_BMC','GAN_BMC']
REFERENCES={'REGION':INFO,**{k:CORE for k in ['REGION_W2','REGION_LDS','EP_MSE','EP_W2','DONOR_MSE','DONOR_W2','GAN_MSE','GAN_W2']},
            **{k:SCENE for k in ['NN_LABEL_MSE','NN_LABEL_W2']}}
SPLITS=['validation','development_test','development_2024']
PAIRS=[('REGION_BMC',b) for b in ['REGION','REGION_W2','REGION_LDS']]+[
    ('GAN_BMC',b) for b in ['EP_BMC','NN_LABEL_BMC','GAN_MSE','GAN_W2']]+[
    ('NN_LABEL_BMC',b) for b in ['EP_BMC','NN_LABEL_MSE','NN_LABEL_W2']]


def bmc_loss(pred,target,noise_var):
    """One-dimensional author BMC: retain multiplicities in the batch prior."""
    assert pred.ndim==target.ndim==1 and len(pred)==len(target)>0
    logits=-(pred[:,None]-target[None,:]).square()/(2*noise_var)
    return F.cross_entropy(logits,torch.arange(len(pred),device=pred.device))*(2*noise_var).detach()


class BMCLoss(nn.Module):
    def __init__(self):
        super().__init__();self.noise_sigma=nn.Parameter(torch.tensor(1.))
    def forward(self,p,y):
        variance=self.noise_sigma.square()
        assert torch.isfinite(variance) and variance>1e-8,'BMC sigma collapsed; no silent clamp'
        return bmc_loss(p,y,variance)


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as handle:handle.write(line+'\n')


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for directory in [INFO,CORE,SCENE]:
        assert json.loads((directory/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    sources=['src/balanced_loss.py','src/test_balanced_loss.py','BALANCED_LOSS_PROTOCOL.md','src/precursor_train.py','src/precursor_features.py',
             'src/national_gan.py','src/national_train.py','src/national_matched_train.py','src/national_evening_train.py',
             'src/national_lds.py','src/report_national_comparison.py','src/night_report_common.py',
             'src/audit_pollution_events.py','src/verify_report_last_balancing.py']
    inputs=[FEATURES/'cohort.parquet',DATA/'pollutant_daily.npy',OLD/'hour_features.npy',
            FEATURES/'pm10_features.npy',FEATURES/'regional_features.npy',ROOT/'reports/literature_sources/BalancedMSE_provenance.json',
            ROOT/'reports/literature_sources/BalancedMSE_author_README.md',
            ROOT/'reports/literature_sources/BalancedMSE_LICENSE.txt',ROOT/'reports/literature_sources/BalancedMSE_2022_primary.pdf']
    for name in ['air','hour','pm10','regional']:inputs.append(INFO/f'preprocessor_{name}.npz')
    for seed in SEEDS:
        inputs += [CORE/f'anchors_{seed}.npy',CORE/f'GAN_synthetic_y_{seed}.npy',SCENE/f'NN_LABEL_synthetic_y_{seed}.npy']
    provenance=[]
    for method,directory in REFERENCES.items():
        for seed in SEEDS:
            for suffix in ['.json','.pt','_history.csv']+[f'_{s}.parquet' for s in SPLITS]:
                path=directory/f'{method}_{seed}{suffix}'
                provenance.append(dict(method=method,seed=seed,source=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
    inputs += [ROOT/r['source'] for r in provenance]
    lock=dict(methods=METHODS,seeds=SEEDS,reference_methods=list(REFERENCES),pairs=PAIRS,max_epochs=30,batch_size=2048,
        init_sigma_target_std=1.,sources={p:fingerprint(ROOT/p) for p in sources},
        inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in inputs})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock,'Changed source/input: use new output'
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    write_json(OUTPUT/'reuse_provenance.json',provenance)
    for name in ['air','hour','pm10','regional']:
        src=INFO/f'preprocessor_{name}.npz';dest=OUTPUT/src.name
        if dest.exists():assert fingerprint(dest)==fingerprint(src)
        else:shutil.copy2(src,dest)


class BalancedStudy(PrecursorStudy):
    def __init__(self):
        super().__init__(OUTPUT);self.active='REGION'

    def fit_bmc(self,method,seed):
        marker=OUTPUT/f'{method}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text())['status']=='complete';return
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(self.raw.shape[1],WIDTH).cuda();init=initial_hash(model)
        assert init==json.loads((INFO/f'REGION_{seed}.json').read_text())['initial_sha256']
        loss_module=BMCLoss().cuda()
        optimizer=torch.optim.AdamW([{'params':model.parameters(),'lr':.001,'weight_decay':.0001},
                                     {'params':loss_module.parameters(),'lr':.001,'weight_decay':0.}])
        kind=method.rsplit('_',1)[0];train=self.positions['train'];n_real=len(train);n_extra=0 if kind=='REGION' else 199248
        anchor=torch.tensor(np.load(CORE/f'anchors_{seed}.npy'),device='cuda') if n_extra else None
        ids_all=torch.cat([train,anchor]) if n_extra else train
        synthetic=CORE/f'GAN_synthetic_y_{seed}.npy' if kind=='GAN' else SCENE/f'NN_LABEL_synthetic_y_{seed}.npy'
        fake=torch.tensor(np.load(synthetic)/self.scale,device='cuda') if kind in ['GAN','NN_LABEL'] else None
        checkpoint=OUTPUT/f'{method}_{seed}.pt';path=OUTPUT/f'{method}_{seed}_history.csv'
        if path.exists():shutil.copy2(path,OUTPUT/f'{method}_{seed}_interrupted_{int(time.time())}.csv')
        history=[];best=float('inf');best_epoch=0;torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(ids_all),device='cuda',generator=rng);loss_sum=torch.zeros((),device='cuda');count=0
            for positions in order.split(2048):
                ids=ids_all[positions];target=self.y[ids].clone()
                if fake is not None:
                    extra=positions>=n_real;target[extra]=fake[positions[extra]-n_real]
                optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids]);loss=loss_module(p,target)
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                loss_sum+=loss.detach()*len(ids);count+=len(ids)
            assert count==n_real+n_extra
            prediction=self.predict(model,'validation');metrics=score(self.labels[self.index.split.eq('validation')],prediction)
            if metrics['selection_score']<best-.001:
                best=metrics['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),loss_state_dict=loss_module.state_dict(),stations=self.raw.shape[1],
                    input_features=WIDTH,method=method,seed=seed,epoch=epoch,initial_sha256=init,
                    no_meteorology=True,information='REGION',n_extra=n_extra),checkpoint)
            history.append(dict(epoch=epoch,train_bmc_loss=float(loss_sum/count),noise_sigma=float(loss_module.noise_sigma),
                sigma_ugm3=abs(float(loss_module.noise_sigma))*self.scale,seconds=time.perf_counter()-tick,**metrics))
            pd.DataFrame(history).to_csv(path,index=False)
            log(f'{method} seed={seed} epoch={epoch} val={metrics["RMSE"]:.3f}/{metrics["RMSE_high"]:.3f} best={best_epoch} sigma={history[-1]["sigma_ugm3"]:.2f} seconds={history[-1]["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
        val=self.save_predictions(method,seed,'validation',self.predict(model,'validation'))
        np.testing.assert_allclose(val['selection_score'],best,rtol=1e-6)
        sigma=abs(float(state['loss_state_dict']['noise_sigma']))*self.scale
        write_json(marker,dict(status='complete',method=method,seed=seed,best_epoch=best_epoch,epochs_run=len(history),
            all_real_rows=n_real,n_extra=n_extra,initial_sha256=init,checkpoint_sha256=fingerprint(checkpoint),
            validation=val,parameter_count=sum(p.numel() for p in model.parameters()),training_loss_extra_parameters=1,
            best_sigma_ugm3=sigma,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model,optimizer,loss_module;torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    prepare()
    if args.prepare_only:return
    if (OUTPUT/'completion.json').exists():log('Training already complete; immutable fits retained');return
    awake=ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001)  # prevent idle system sleep for this worker; display can sleep
    try:
        study=BalancedStudy();log(f'GPU={torch.cuda.get_device_name(0)}; TRAIN={len(study.positions["train"])}; 12 fixed BMC fits')
        for seed in SEEDS:
            for method in METHODS:study.fit_bmc(method,seed)
        choices=[]
        for method in METHODS:
            for seed in SEEDS:
                info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text())
                choices.append(dict(method=method,seed=seed,best_epoch=info['best_epoch'],
                                    checkpoint_sha256=info['checkpoint_sha256'],validation=info['validation']))
        ranks=[]
        for method in METHODS:
            f=ensemble([pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS])
            ranks.append(dict(method=method,**score(f.y,f.prediction)))
        selected=min(ranks,key=lambda r:r['selection_score'])['method']
        frozen=dict(status='frozen_before_new_development_predictions',choices=choices,validation_ensemble=ranks,
                    validation_selected_method=selected,protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'),frozen_at=stamp())
        path=OUTPUT/'selection.json'
        if path.exists():
            old=json.loads(path.read_text());frozen['frozen_at']=old['frozen_at'];assert old==frozen
        else:write_json(path,frozen)
        for c in choices:
            model=MatchedForecast(study.raw.shape[1],WIDTH).cuda()
            model.load_state_dict(torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True)['state_dict'])
            for split in SPLITS[1:]:study.save_predictions(c['method'],c['seed'],split,study.predict(model,split))
            del model;torch.cuda.empty_cache()
        write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=12,new_generators=0,
            validation_selected_method=selected,finished_at=stamp(),no_2025_access=True))
        log('BALANCED LOSS TRAINING COMPLETE')
    finally:awake(0x80000000)


if __name__=='__main__':main()
