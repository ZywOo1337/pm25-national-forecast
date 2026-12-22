"""Literature-derived LDS benchmark; not claimed as an original contribution."""
import argparse
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.ndimage import convolve1d
from national_gan import ROOT,BASE,Study,SEEDS,fingerprint,write_json
from national_matched_train import MatchedForecast
from national_train import score

def fit_weights(labels,bin_width=5.,sigma=2.,radius=2,minimum=.25,maximum=5.):
    labels=np.asarray(labels,dtype='float64')
    assert np.isfinite(labels).all() and (labels>=0).all()
    bins=np.floor(labels/bin_width).astype('int64')
    counts=np.bincount(bins)
    offsets=np.arange(-radius,radius+1,dtype='float64')
    kernel=np.exp(-offsets**2/(2*sigma**2));kernel/=kernel.sum()
    density=convolve1d(counts.astype('float64'),kernel,mode='constant',cval=0)
    inverse=1/np.sqrt(np.maximum(density,1.))
    # Normalize on the training distribution while retaining EXACT weight bounds.
    def average(scale):return float(np.dot(counts,np.clip(scale*inverse,minimum,maximum))/counts.sum())
    low,high=0.,1.
    while average(high)<1.:high*=2
    for _ in range(60):
        mid=(low+high)/2
        if average(mid)<1:low=mid
        else:high=mid
    weights_per_bin=np.clip((low+high)/2*inverse,minimum,maximum)
    weights=weights_per_bin[bins].astype('float32')
    assert abs(float(weights.mean(dtype='float64'))-1)<1e-6
    table=pd.DataFrame({'bin_lower':np.arange(len(counts))*bin_width,'count':counts,'effective_density':density,'weight':weights_per_bin})
    return weights,table,kernel

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_lds_v1');args=parser.parse_args()
    output=ROOT/'results'/args.run_name;output.mkdir(parents=True,exist_ok=False)
    config=dict(status='running',seeds=SEEDS,method='LDS smoothed inverse-square-root label density, bounded training weights',
        provenance='Adapted benchmark based on Yang et al., ICML2021; no FDS, not an exact paper reproduction or our novelty',
        source='https://proceedings.mlr.press/v139/yang21m.html',
        bins='width5, Gaussian sigma2 bins, kernel size5, zero outside label range',
        weights='fit on all 2015-2021 training labels only; sqrt inverse density; bounds[0.25,5]; mean1',
        predictor='identical air+weather shared residual LSTM hidden48, station embedding8, dropout0.1',
        optimization='AdamW lr0.001 wd1e-4 batch2048 clip1 max30 min10 patience8 improvement0.001',
        selection='2022 0.5*(overall RMSE+RMSE_high); 2023 previously viewed development evaluation',
        source_sha256=fingerprint(__file__),cohort_sha256=fingerprint(BASE/'cohort.parquet'))
    write_json(output/'config.json',config);shutil.copy2(__file__,output/'national_lds_snapshot.py')
    shutil.copy2(ROOT/'LITERATURE_EXPERIMENT_PROTOCOL.md',output/'protocol_snapshot.md')
    study=Study(output);start=time.perf_counter();records=[]
    try:
        train_ids=study.positions['train'].cpu().numpy()
        weights,table,kernel=fit_weights(study.labels[train_ids]);table.to_csv(output/'label_density_weights.csv',index=False)
        np.save(output/'training_weights.npy',weights);np.save(output/'smoothing_kernel.npy',kernel)
        w=torch.from_numpy(weights).cuda()
        study.log(f'LDS full train={len(train_ids)}; weights mean={weights.mean():.5f}, range={weights.min():.3f}..{weights.max():.3f}')
        def save(method,seed,split,p):
            metrics=study.save_predictions(method,seed,split,p)
            records.append(dict(method=method,seed=seed,split=split,**metrics));pd.DataFrame(records).to_csv(output/'metrics.csv',index=False)
        for seed in SEEDS:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=MatchedForecast(study.raw.shape[1],38).cuda()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            best=float('inf');best_epoch=0;history=[];checkpoint=output/f'LDS_{seed}.pt'
            torch.cuda.reset_peak_memory_stats();study.log(f'Training LDS seed={seed}')
            for epoch in range(1,31):
                tick=time.perf_counter();model.train()
                generator=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
                order=torch.randperm(len(train_ids),device='cuda',generator=generator)
                numerator_total=torch.zeros((),device='cuda');denominator_total=torch.zeros((),device='cuda')
                for positions in order.split(2048):
                    ids=study.positions['train'][positions];optimizer.zero_grad(set_to_none=True)
                    prediction=model(study.inputs(ids),study.stations[ids],study.season[ids],study.base[ids])
                    numerator=((prediction-study.y[ids]).square()*w[positions]).sum();denominator=w[positions].sum()
                    loss=numerator/denominator
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite LDS loss')
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                    numerator_total+=numerator.detach();denominator_total+=denominator
                prediction=study.predict(model,'validation');metrics=score(study.labels[study.index.split.eq('validation')],prediction)
                if metrics['selection_score']<best-.001:
                    best=metrics['selection_score'];best_epoch=epoch
                    torch.save(dict(state_dict=model.state_dict(),stations=study.raw.shape[1],input_features=38,hidden=48,seed=seed,epoch=epoch,
                                    method='LDS',target_scale=study.scale,validation_score=best),checkpoint)
                row=dict(epoch=epoch,train_normalized_loss=float(numerator_total/denominator_total),seconds=time.perf_counter()-tick,gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
                history.append(row);pd.DataFrame(history).to_csv(output/f'LDS_{seed}_history.csv',index=False)
                study.log(f'LDS seed={seed} epoch={epoch} val_RMSE={metrics["RMSE"]:.3f} high={metrics["RMSE_high"]:.3f} best={best_epoch} seconds={row["seconds"]:.1f}')
                if epoch>=10 and epoch-best_epoch>=8:break
            state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test']:
                prediction=study.predict(model,split);save('LDS',seed,split,prediction)
                if split=='validation':np.testing.assert_allclose(score(study.labels[study.index.split.eq(split)],prediction)['selection_score'],best,rtol=1e-6)
            study.log(f'FINISHED LDS seed={seed}; best_epoch={best_epoch}');del model,optimizer;torch.cuda.empty_cache()
        config.update(status='complete',seconds=time.perf_counter()-start);write_json(output/'config.json',config);study.log('LDS COMPLETE')
    except Exception as error:
        config.update(status='failed',error=repr(error));write_json(output/'config.json',config);raise

if __name__=='__main__':main()
