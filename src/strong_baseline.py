"""Matched pure-monitor MLP/TCN/LightGBM; disk-backed common feature cache."""
import argparse
import ctypes
import gc
import importlib.metadata
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from national_gan import ROOT, DATA, SEEDS, fingerprint, write_json, stamp
from precursor_train import PrecursorStudy, OUTPUT as INFO, FEATURES
from precursor_features import OLD
from national_train import score
from national_evening_train import initial_hash
from night_tcn_transfer import TCNForecast
from report_national_comparison import ensemble

OUTPUT=ROOT/'results/strong_baseline_v1'
CORE=ROOT/'results/regional_generation_v2'
CACHE=OUTPUT/'cache'
NN_METHODS=[a+'_'+b for a in ['MLP','TCN'] for b in ['MSE','W2']]
TREE_METHODS=['LGBM_MSE','LGBM_W2']
METHODS=NN_METHODS+TREE_METHODS
REFERENCES={'LSTM_MSE':(INFO,'REGION'),'LSTM_W2':(CORE,'REGION_W2')}
SPLITS=['train','validation','development_test','development_2024']
ACTIVE=np.array(list(range(12))+[38,42,44,48]+list(range(62,74)),dtype='int64')
FEATURE_NAMES=[f'lag{lag}_col{c}' for lag in range(7,0,-1) for c in ACTIVE]+['season_sin','season_cos','base_scaled','station_index']
CAT_COLUMN=199
BIN_PARAMS=dict(max_bin=255,data_random_seed=2026,feature_pre_filter=False,num_threads=8,verbosity=-1)
TREE_PARAMS=dict(objective='regression',metric='None',boosting='gbdt',learning_rate=.05,num_leaves=31,
    min_data_in_leaf=200,max_bin=255,lambda_l2=1.,feature_fraction=.8,bagging_fraction=1.,bagging_freq=0,
    boost_from_average=False,deterministic=True,force_col_wise=True,histogram_pool_size=128.,num_threads=8,
    feature_pre_filter=False,data_random_seed=2026,verbosity=-1)
PAIRS=[(a+'_'+loss,'LSTM_'+loss) for loss in ['MSE','W2'] for a in ['MLP','TCN','LGBM']]+[
    (a+'_W2',a+'_MSE') for a in ['LSTM','MLP','TCN','LGBM']]+[
    ('LGBM_'+loss,a+'_'+loss) for loss in ['MSE','W2'] for a in ['MLP','TCN']]


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf8') as f:f.write(line+'\n')


def native_path(path):
    """Windows LightGBM native fopen needs ASCII paths; use ROOT-relative paths."""
    from pathlib import Path
    assert Path.cwd().resolve()==ROOT.resolve(),'Native relative paths require project cwd'
    relative=path.relative_to(ROOT).as_posix();assert relative.isascii()
    return relative


def decode_tree(v):
    """Lossless expansion of the known nonzero channels; omit no live signal."""
    out=np.zeros((len(v),7,74),dtype='float32');out[:,:,ACTIVE]=v[:,:196].reshape(-1,7,28)
    return out


def original_weights(labels):
    return np.where(np.asarray(labels)>75,2.,1.).astype('float32')


class MLPForecast(nn.Module):
    def __init__(self,stations,input_features=74):
        super().__init__();self.embedding=nn.Embedding(stations,8)
        self.head=nn.Sequential(nn.Linear(7*input_features+10,64),nn.ReLU(),nn.Dropout(.1),
            nn.Linear(64,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,x,station,season,base):
        return base+self.head(torch.cat([x.flatten(1),self.embedding(station),season],1)).squeeze(-1)


def make_model(family,stations):
    return MLPForecast(stations) if family=='MLP' else TCNForecast(stations,input_features=74)


def prepare():
    OUTPUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    for directory in [INFO,CORE]:assert json.loads((directory/'verification.json').read_text(encoding='utf8'))['status']=='passed'
    sources=['STRONG_BASELINE_PROTOCOL.md','src/strong_baseline.py','src/test_strong_baseline.py','src/verify_strong_cache.py',
        'src/precursor_train.py','src/precursor_features.py','src/night_tcn_transfer.py',
        'src/national_gan.py','src/national_train.py','src/national_evening_train.py','src/national_matched_train.py',
        'src/national_lds.py','src/night_report_common.py','src/report_national_comparison.py']
    inputs=[FEATURES/'cohort.parquet',DATA/'pollutant_daily.npy',OLD/'hour_features.npy',
            FEATURES/'pm10_features.npy',FEATURES/'regional_features.npy']+[INFO/f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]
    provenance=[]
    for method,(directory,original) in REFERENCES.items():
        for seed in SEEDS:
            for suffix in ['.pt','.json','_history.csv']+[f'_{s}.parquet' for s in SPLITS[1:]]:
                p=directory/f'{original}_{seed}{suffix}';inputs.append(p)
                provenance.append(dict(method=method,seed=seed,source=str(p.relative_to(ROOT)),sha256=fingerprint(p)))
    lock=dict(methods=METHODS,seeds=SEEDS,active_columns=ACTIVE.tolist(),feature_names=FEATURE_NAMES,tree_params=TREE_PARAMS,
        bin_params=BIN_PARAMS,nn_max_epochs=30,tree_max_rounds=500,tree_min_rounds=100,tree_patience=75,pairs=PAIRS,
        lightgbm_version=importlib.metadata.version('lightgbm'),
        sources={p:fingerprint(ROOT/p) for p in sources},inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in inputs})
    lock=json.loads(json.dumps(lock))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==lock,'Changed source/input; use new output'
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    write_json(OUTPUT/'reuse_provenance.json',provenance)
    for name in ['air','hour','pm10','regional']:
        src=INFO/f'preprocessor_{name}.npz';dest=OUTPUT/src.name
        if dest.exists():assert fingerprint(dest)==fingerprint(src)
        else:shutil.copy2(src,dest)


class StrongStudy(PrecursorStudy):
    def __init__(self):
        super().__init__(OUTPUT);self.active='REGION'

    def cache_inputs(self):
        path=CACHE/'completion.json'
        if path.exists():
            meta=json.loads(path.read_text(encoding='utf8'))
            for p,digest in meta['sha256'].items():assert fingerprint(CACHE/p)==digest
            return
        files=[]
        for split in SPLITS:
            ids=self.positions[split];n=len(ids)
            x=np.lib.format.open_memmap(CACHE/f'{split}_x.npy',mode='w+',dtype='float32',shape=(n,200))
            for offset in range(0,n,2048):
                pick=ids[offset:offset+2048];v=self.inputs(pick)
                assert torch.count_nonzero(v[:,:,12:38])==0 and torch.count_nonzero(v[:,:,50:62])==0
                active=v[:,:,ACTIVE.tolist()].flatten(1)
                packed=torch.cat([active,self.season[pick],self.base[pick,None],self.stations[pick,None].float()],1).cpu().numpy()
                assert np.isfinite(packed).all();x[offset:offset+len(pick)]=packed
            x.flush();del x
            y=self.labels[ids.cpu().numpy()]
            base=self.base[ids].cpu().numpy();target=(self.y[ids]-self.base[ids]).cpu().numpy()
            for name,value in [('y',y),('residual',target),('base',base)]:np.save(CACHE/f'{split}_{name}.npy',value)
            files += [f'{split}_{name}.npy' for name in ['x','y','residual','base']]
            log(f'Cached {split}: {n}x200; no target values in features')
        write_json(path,dict(status='complete',sha256={n:fingerprint(CACHE/n) for n in files},
            n_features=200,station_categorical_column=CAT_COLUMN,scale=self.scale,stations=self.raw.shape[1],
            compression='7x28 nonzero input channels + season2 + origin_base1 + station_identity1'))

    def fit_nn(self,method,seed):
        marker=OUTPUT/f'{method}_{seed}.json'
        if marker.exists():assert json.loads(marker.read_text(encoding='utf8'))['status']=='complete';return
        family=method.split('_')[0];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=make_model(family,self.raw.shape[1]).cuda();init=initial_hash(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        cp=OUTPUT/f'{method}_{seed}.pt';path=OUTPUT/f'{method}_{seed}_history.csv'
        if path.exists():shutil.copy2(path,OUTPUT/f'{method}_{seed}_interrupted_{int(time.time())}.csv')
        history=[];best=float('inf');best_epoch=0;train=self.positions['train'];run_start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats();peak_rss=psutil.Process().memory_info().rss
        for epoch in range(1,31):
            tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
            order=torch.randperm(len(train),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num);count=0
            for positions in order.split(2048):
                ids=train[positions];optimizer.zero_grad(set_to_none=True)
                p=model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])
                weights=torch.where(self.high[ids],2.,1.) if method.endswith('_W2') else torch.ones(len(ids),device='cuda')
                numerator=((p-self.y[ids]).square()*weights).sum();denominator=weights.sum();loss=numerator/denominator
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                num+=numerator.detach();den+=denominator;count+=len(ids)
            assert count==1992472
            p=self.predict(model,'validation');m=score(self.labels[self.index.split.eq('validation')],p)
            if m['selection_score']<best-.001:
                best=m['selection_score'];best_epoch=epoch
                torch.save(dict(state_dict=model.state_dict(),family=family,stations=self.raw.shape[1],input_features=74,
                    method=method,seed=seed,epoch=epoch,initial_sha256=init,no_meteorology=True,information='REGION',n_extra=0),cp)
            peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
            history.append(dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**m))
            pd.DataFrame(history).to_csv(path,index=False)
            log(f'{method} seed={seed} epoch={epoch} val={m["RMSE"]:.3f}/{m["RMSE_high"]:.3f} best={best_epoch} seconds={history[-1]["seconds"]:.1f}')
            if epoch>=10 and epoch-best_epoch>=8:break
        model.load_state_dict(torch.load(cp,map_location='cuda',weights_only=True)['state_dict'])
        val=self.save_predictions(method,seed,'validation',self.predict(model,'validation'))
        np.testing.assert_allclose(val['selection_score'],best,rtol=1e-6)
        write_json(marker,dict(status='complete',family=family,method=method,seed=seed,best_epoch=best_epoch,epochs_run=len(history),
            all_real_rows=1992472,n_extra=0,initial_sha256=init,checkpoint_sha256=fingerprint(cp),validation=val,
            parameter_count=sum(p.numel() for p in model.parameters()),training_seconds=time.perf_counter()-run_start,
            sampled_peak_rss_bytes=peak_rss,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model,optimizer;torch.cuda.empty_cache()


def save_tree_prediction(method,seed,split,p):
    index=pd.read_parquet(FEATURES/'cohort.parquet');f=index.loc[index.split.eq(split),['station','target_date']].copy()
    y=np.load(CACHE/f'{split}_y.npy',mmap_mode='r');f['y']=y;f['prediction']=p
    f.to_parquet(OUTPUT/f'{method}_{seed}_{split}.parquet',index=False);return score(y,p)


def make_bins():
    import lightgbm as lgb
    marker=CACHE/'bins.json'
    if marker.exists():
        m=json.loads(marker.read_text(encoding='utf8'))
        for p,digest in m['sha256'].items():assert fingerprint(CACHE/p)==digest
        return
    assert json.loads((CACHE/'completion.json').read_text(encoding='utf8'))['status']=='complete'
    start=time.perf_counter()
    train=lgb.Dataset(np.load(CACHE/'train_x.npy',mmap_mode='r'),label=np.load(CACHE/'train_residual.npy'),
        params=BIN_PARAMS,feature_name=FEATURE_NAMES,categorical_feature=[CAT_COLUMN],free_raw_data=True)
    train.construct();train.save_binary(native_path(CACHE/'train.bin'))
    valid=lgb.Dataset(np.load(CACHE/'validation_x.npy',mmap_mode='r'),label=np.load(CACHE/'validation_residual.npy'),
        reference=train,params=BIN_PARAMS,feature_name=FEATURE_NAMES,categorical_feature=[CAT_COLUMN],free_raw_data=True)
    valid.construct();valid.save_binary(native_path(CACHE/'validation.bin'))
    assert train.num_data()==1992472 and valid.num_data()==311881 and train.num_feature()==200
    write_json(marker,dict(status='complete',fit_split='train',validation_bins_reference='train',params=BIN_PARAMS,
        seconds=time.perf_counter()-start,process_rss_bytes=psutil.Process().memory_info().rss,
        sha256={n:fingerprint(CACHE/n) for n in ['train.bin','validation.bin']}))
    log(f'LightGBM TRAIN-only bins complete: seconds={time.perf_counter()-start:.1f}')


def benchmark_tree():
    """Ten full-TRAIN rounds for resources only: no validation, no saved model."""
    import lightgbm as lgb
    path=OUTPUT/'resource_benchmark.json'
    if path.exists():return
    start=time.perf_counter()
    data=lgb.Dataset(native_path(CACHE/'train.bin'),params=BIN_PARAMS,free_raw_data=True)
    model=lgb.train(dict(TREE_PARAMS,seed=2026,feature_fraction_seed=2026),data,num_boost_round=10)
    seconds=time.perf_counter()-start
    write_json(path,dict(status='complete',rows=1992472,rounds=10,validation_used=False,discarded_model=True,
        seconds_including_binary_load=seconds,process_rss_bytes=psutil.Process().memory_info().rss,
        available_ram_bytes=psutil.virtual_memory().available,approx_500_round_seconds=seconds*50))
    log(f'Full-TRAIN resource benchmark 10 rounds={seconds:.1f}s; no accuracy selection or retained model')


def fit_tree(method,seed):
    import lightgbm as lgb
    marker=OUTPUT/f'{method}_{seed}.json'
    if marker.exists():assert json.loads(marker.read_text(encoding='utf8'))['status']=='complete';return
    meta=json.loads((CACHE/'completion.json').read_text(encoding='utf8'));scale=meta['scale'];cp=OUTPUT/f'{method}_{seed}.txt'
    train=lgb.Dataset(native_path(CACHE/'train.bin'),params=BIN_PARAMS,free_raw_data=True)
    train.construct()
    if method.endswith('_W2'):train.set_weight(original_weights(np.load(CACHE/'train_y.npy')))
    valid=lgb.Dataset(native_path(CACHE/'validation.bin'),reference=train,params=BIN_PARAMS,free_raw_data=True)
    truth=np.load(CACHE/'validation_y.npy');base=np.load(CACHE/'validation_base.npy')
    history=[];best=float('inf');best_round=0;latest={};tick=time.perf_counter();start=tick;peak_rss=psutil.Process().memory_info().rss
    params=dict(TREE_PARAMS,seed=seed,feature_fraction_seed=seed)
    def feval(pred,data):
        nonlocal latest
        assert data.num_data()==len(truth)
        latest=score(truth,np.maximum((pred+base)*scale,0))
        return 'selection_score',latest['selection_score'],False
    def callback(env):
        nonlocal best,best_round,tick,peak_rss
        current=env.iteration+1;m=latest.copy()
        if m['selection_score']<best-.001:
            best=m['selection_score'];best_round=current;env.model.save_model(native_path(cp),num_iteration=current)
        peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
        history.append(dict(round=current,seconds=time.perf_counter()-tick,**m));tick=time.perf_counter()
        if current%10==0 or current==1:
            pd.DataFrame(history).to_csv(OUTPUT/f'{method}_{seed}_history.csv',index=False)
            log(f'{method} seed={seed} round={current} val={m["RMSE"]:.3f}/{m["RMSE_high"]:.3f} best={best_round} total_seconds={time.perf_counter()-start:.1f}')
        if current>=100 and current-best_round>=75:
            raise lgb.callback.EarlyStopException(best_round-1,env.evaluation_result_list)
    callback.order=20;callback.before_iteration=False
    booster=lgb.train(params,train,num_boost_round=500,valid_sets=[valid],valid_names=['validation'],feval=feval,callbacks=[callback])
    pd.DataFrame(history).to_csv(OUTPUT/f'{method}_{seed}_history.csv',index=False)
    booster=lgb.Booster(model_file=native_path(cp))
    p=tree_predict(booster,'validation');val=save_tree_prediction(method,seed,'validation',p)
    np.testing.assert_allclose(val['selection_score'],best,rtol=1e-8)
    leaves=sum(t['num_leaves'] for t in booster.dump_model()['tree_info'])
    write_json(marker,dict(status='complete',family='LGBM',method=method,seed=seed,best_round=best_round,
        rounds_run=len(history),all_real_rows=1992472,n_extra=0,checkpoint_sha256=fingerprint(cp),validation=val,
        feature_columns=200,station_categorical_column=CAT_COLUMN,parameters=params,tree_count=booster.num_trees(),leaf_count=leaves,
        training_seconds=time.perf_counter()-start,sampled_peak_rss_bytes=peak_rss,bin_sha256=fingerprint(CACHE/'train.bin')))
    del booster,train,valid;gc.collect()


def tree_predict(booster,split):
    meta=json.loads((CACHE/'completion.json').read_text(encoding='utf8'));scale=meta['scale']
    x=np.load(CACHE/f'{split}_x.npy',mmap_mode='r');result=[]
    for offset in range(0,len(x),16384):
        v=x[offset:offset+16384];result.append(np.maximum((booster.predict(v,num_threads=8)+v[:,198])*scale,0))
    return np.concatenate(result)


def freeze_and_predict():
    choices=[];ranks=[]
    for method in METHODS:
        for seed in SEEDS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf8'))
            choices.append(dict(method=method,seed=seed,checkpoint_sha256=info['checkpoint_sha256'],
                best_step=info.get('best_epoch',info.get('best_round')),validation=info['validation']))
        f=ensemble([pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS])
        ranks.append(dict(method=method,**score(f.y,f.prediction)))
    # Include existing LSTM in validation priority; stronger alternatives are not guaranteed.
    for method,(directory,original) in REFERENCES.items():
        f=ensemble([pd.read_parquet(directory/f'{original}_{s}_validation.parquet') for s in SEEDS])
        ranks.append(dict(method=method,**score(f.y,f.prediction)))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices,validation_ensemble=ranks,
        validation_priority=min(ranks,key=lambda r:r['selection_score'])['method'],protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==frozen
    else:write_json(path,frozen)
    study=StrongStudy()
    for method in NN_METHODS:
        for seed in SEEDS:
            cp=torch.load(OUTPUT/f'{method}_{seed}.pt',map_location='cuda',weights_only=True)
            model=make_model(cp['family'],study.raw.shape[1]).cuda();model.load_state_dict(cp['state_dict'])
            for split in SPLITS[2:]:study.save_predictions(method,seed,split,study.predict(model,split))
            del model;torch.cuda.empty_cache()
    del study;gc.collect();torch.cuda.empty_cache()
    import lightgbm as lgb
    for method in TREE_METHODS:
        for seed in SEEDS:
            model=lgb.Booster(model_file=native_path(OUTPUT/f'{method}_{seed}.txt'))
            for split in SPLITS[2:]:save_tree_prediction(method,seed,split,tree_predict(model,split))
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=18,reused_forecasters=6,new_generators=0,
        finished_at=stamp(),validation_priority=frozen['validation_priority'],no_2025_access=True))
    log('STRONG BASELINE TRAINING COMPLETE')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['cache','nn','bins','bench','tree','predict','prepare'],required=True);args=parser.parse_args()
    prepare()
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:
        if args.stage=='prepare':return
        if args.stage=='cache':
            study=StrongStudy();study.cache_inputs()
        elif args.stage=='nn':
            study=StrongStudy();study.cache_inputs()
            for seed in SEEDS:
                for method in NN_METHODS:study.fit_nn(method,seed)
            write_json(OUTPUT/'nn_completion.json',dict(status='complete',forecasters=12))
        elif args.stage=='bins':make_bins()
        elif args.stage=='bench':benchmark_tree()
        elif args.stage=='tree':
            make_bins()
            for seed in SEEDS:
                for method in TREE_METHODS:fit_tree(method,seed)
            write_json(OUTPUT/'tree_completion.json',dict(status='complete',forecasters=6))
        elif args.stage=='predict':freeze_and_predict()
    finally:awake(0x80000000)


if __name__=='__main__':main()
