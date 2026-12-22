"""Independent cache replay and fixed factorial label-attribution reporting.

No predictor fitting, target selection from development data, or 2025 access.
Run only after the full training stage has frozen every checkpoint and completed
all three historical prediction periods.
"""
import ctypes
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from label_attribution import ROOT, OUTPUT, CACHE, FACTORS, METHODS, REFERENCES, SPLITS, SEEDS, PAIRS, check_lock
from national_gan import fingerprint, write_json, stamp
from national_train import score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from report_national_comparison import aligned, ensemble, paired_blocks
from night_alarm_calibration import calibration_cut, operating
from audit_pollution_events import stages, metric

ACTIVE=np.array(list(range(12))+[38,42,44,48]+list(range(62,74)),dtype='int64')
COHORT=ROOT/'data/precursor_information_v1/cohort.parquet'
CORE=ROOT/'results/regional_generation_v2'
SCENE=ROOT/'results/scene_dependence_v1'
N_REAL=1992472
N_EXTRA=199248


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def decode_independent(packed):
    """CPU reconstruction independent of the GPU trainer's decoding function."""
    history=np.zeros((len(packed),7,74),dtype='float32')
    history[:,:,ACTIVE]=packed[:,:196].reshape(-1,7,len(ACTIVE))
    return history


def replay(model,split,scale):
    packed=np.load(CACHE/f'{split}_x.npy',mmap_mode='r');parts=[];model.eval()
    with torch.inference_mode():
        for offset in range(0,len(packed),2048):
            v=packed[offset:offset+2048]
            x=torch.from_numpy(decode_independent(v)).cuda()
            station=torch.tensor(v[:,199].astype('int64'),device='cuda')
            season=torch.tensor(v[:,196:198],device='cuda')
            base=torch.tensor(v[:,198],device='cuda')
            parts.append((model(x,station,season,base)*scale).clamp_min(0).cpu().numpy())
    return np.concatenate(parts)


def independent_factors(cohort):
    """Construct the exact global squared-error identity with repeated anchors."""
    train_ids=np.flatnonzero(cohort.split.eq('train'))
    real=np.load(CACHE/'train_y.npy').astype('float64')
    assert len(real)==len(train_ids)==N_REAL
    w=np.where(real>75,2.,1.)
    meta=read_json(CACHE/'completion.json')
    scaled_prediction=np.load(CACHE/'train_base.npy').astype('float64')
    prediction=scaled_prediction*meta['scale']
    factors={};checks=[]
    for seed in SEEDS:
        anchor=np.load(CORE/f'anchors_{seed}.npy');local=np.searchsorted(train_ids,anchor)
        np.testing.assert_array_equal(train_ids[local],anchor)
        assert len(anchor)==N_EXTRA and (real[local]>75).all()
        count=np.bincount(local,minlength=N_REAL)
        q=w+2*count
        means={};normalized_means={}
        for kind,directory in [('GAN',CORE),('DONOR',CORE),('NN_LABEL',SCENE)]:
            fake=np.load(directory/f'{kind}_synthetic_y_{seed}.npy').astype('float64')
            assert fake.shape==anchor.shape and np.isfinite(fake).all() and (fake>75).all()
            weighted_sum=w*real+2*np.bincount(local,weights=fake,minlength=N_REAL)
            mu=weighted_sum/q;means[kind]=mu
            scaled_real=(real.astype('float32')/meta['scale']).astype('float64')
            scaled_fake=(fake.astype('float32')/meta['scale']).astype('float64')
            scaled_mu=(w*scaled_real+2*np.bincount(local,weights=scaled_fake,minlength=N_REAL))/q
            rounded_mu=scaled_mu.astype('float32');normalized_means[kind]=rounded_mu
            scaled_explicit=float(np.sum(w*(scaled_prediction-scaled_real)**2)+
                                  np.sum(2*(scaled_prediction[local]-scaled_fake)**2))
            scaled_constant=float(np.sum(w*(scaled_real-scaled_mu)**2)+
                                  np.sum(2*(scaled_fake-scaled_mu[local])**2))
            scaled_collapsed=float(np.sum(q*(scaled_prediction-scaled_mu)**2)+scaled_constant)
            scaled_rounded=float(np.sum(q*(scaled_prediction-rounded_mu.astype('float64'))**2)+scaled_constant)
            np.testing.assert_allclose(scaled_explicit,scaled_collapsed,rtol=1e-12,atol=1e-6)
            explicit=float(np.sum(w*(prediction-real)**2)+np.sum(2*(prediction[local]-fake)**2))
            constant=float(np.sum(w*(real-mu)**2)+np.sum(2*(fake-mu[local])**2))
            collapsed=float(np.sum(q*(prediction-mu)**2)+constant)
            np.testing.assert_allclose(explicit,collapsed,rtol=1e-12,atol=1e-6)
            np.testing.assert_array_equal(mu[count==0],real[count==0])
            checks.append(dict(seed=seed,kind=kind,n_extra=len(anchor),distinct_anchors=int(np.count_nonzero(count)),
                max_anchor_repetitions=int(count.max()),total_effective_weight=float(q.sum()),
                identity_relative_error=abs(explicit-collapsed)/explicit,
                scaled_identity_relative_error=abs(scaled_explicit-scaled_collapsed)/scaled_explicit,
                rounded_normalized_SSE_relative_delta=(scaled_rounded-scaled_explicit)/scaled_explicit,
                normalized_mean_rounding_max_ugm3=float(np.max(abs(scaled_mu-rounded_mu.astype('float64')))*meta['scale']),
                target_shift_MAE=float(np.mean(abs(mu[count>0]-real[count>0])))))
        factors[seed]=dict(real=real,base_weight=w,weight=q,count=count,means=means,
                          normalized_means=normalized_means,local=local)
    return factors,pd.DataFrame(checks)


def check_prepared_factors(factors,scale):
    """Independently compare normalized interventions and anchor multiplicities."""
    manifest_path=FACTORS/'completion.json'
    manifest=read_json(manifest_path)
    assert manifest['train_rows']==N_REAL
    for name,digest in manifest['sha256'].items():assert fingerprint(FACTORS/name)==digest,name
    for seed in SEEDS:
        prepared=np.load(FACTORS/f'factor_{seed}.npz');expected=factors[seed]
        for name,key in [('count','count'),('base_weight','base_weight'),('effective_weight','weight')]:
            np.testing.assert_array_equal(prepared[name],expected[key])
        np.testing.assert_array_equal(prepared['target_real'],expected['real'].astype('float32')/scale)
        for kind,key in [('GAN','mu_GAN'),('DONOR','mu_DONOR'),('NN_LABEL','mu_NN')]:
            np.testing.assert_array_equal(prepared[key],expected['normalized_means'][kind])
        np.testing.assert_array_equal(np.load(FACTORS/f'local_anchors_{seed}.npy'),expected['local'])
    return fingerprint(manifest_path)


def factorial_interaction(frames):
    """Exploratory predictive MSE interaction; no objective-decomposition claim."""
    records=[]
    for split in SPLITS[2:]:
        base=frames[('BASE','ensemble',split)]
        y=base.y.to_numpy(dtype='float64')
        squared={m:(frames[(m,'ensemble',split)].prediction.to_numpy(dtype='float64')-y)**2
                 for m in ['BASE','WEIGHT','MEAN','GAN_BOTH']}
        interaction=squared['GAN_BOTH']-squared['WEIGHT']-squared['MEAN']+squared['BASE']
        for group,valid in [('overall',np.ones(len(y),dtype=bool)),('high',y>75)]:
            f=pd.DataFrame(dict(date=base.target_date,interaction=np.where(valid,interaction,0),n=valid.astype('int64')))
            days=pd.date_range(f.date.min(),f.date.max(),freq='D')
            values=f.groupby('date')[['interaction','n']].sum().reindex(days,fill_value=0).to_numpy()
            total=values.sum(0);estimate=float(total[0]/total[1])
            for length in [7,14,28]:
                rng=np.random.default_rng(2026)
                starts=rng.integers(0,len(days),size=(2000,int(np.ceil(len(days)/length))))
                indices=((starts[:,:,None]+np.arange(length))%len(days)).reshape(2000,-1)[:,:len(days)]
                sums=values[indices].sum(1);keep=sums[:,1]>0;effect=sums[keep,0]/sums[keep,1]
                records.append(dict(split=split,group=group,block_days=length,
                    interaction_MSE=estimate,ci_low=float(np.quantile(effect,.025)),ci_high=float(np.quantile(effect,.975)),
                    valid_bootstrap_repetitions=int(keep.sum()),exploratory=True,units='(ug/m3)^2'))
    return pd.DataFrame(records)


def pair_influence(frames):
    """Retain all observations and expose date sensitivity for key comparisons."""
    records=[]
    for a,b in [('GAN_BOTH','NN_BOTH'),('GAN_BOTH','WEIGHT')]:
        for split in SPLITS[2:]:
            left=frames[(a,'ensemble',split)];right=frames[(b,'ensemble',split)];aligned(left,right)
            y=left.y.to_numpy(dtype='float64');ea=(left.prediction.to_numpy(dtype='float64')-y)**2
            eb=(right.prediction.to_numpy(dtype='float64')-y)**2
            for group,valid in [('overall',np.ones(len(y),dtype=bool)),('high',y>75)]:
                f=pd.DataFrame(dict(date=left.target_date,a=np.where(valid,ea,0),b=np.where(valid,eb,0),n=valid.astype('int64')))
                v=f.groupby('date')[['a','b','n']].sum();total=v.sum();delta=np.sqrt(total.a/total.n)-np.sqrt(total.b/total.n)
                keep=total.n-v.n>0
                remaining=total-v.loc[keep];minus=np.sqrt(remaining.a/remaining.n)-np.sqrt(remaining.b/remaining.n)
                for date,row in v.loc[keep].iterrows():
                    records.append(dict(comparison=a+' - '+b,split=split,group=group,date=str(pd.Timestamp(date).date()),
                        full_delta_RMSE=float(delta),leave_one_date_out_delta_RMSE=float(minus.loc[date]),
                        influence_delta=float(minus.loc[date]-delta),ranking_flip=bool(delta*minus.loc[date]<0),
                        left_date_SSE_share=float(row.a/total.a),right_date_SSE_share=float(row.b/total.b),date_rows=int(row.n)))
    return pd.DataFrame(records)


def group_diagnostics(cohort,frames):
    """Fixed event, station-macro and seasonal summaries without trimming peaks."""
    raw=np.load(ROOT/'data/national_v1/pollutant_daily.npy',mmap_mode='r')
    hour=np.load(ROOT/'data/monitor_confirmation_v1/hour_features.npy',mmap_mode='r')
    jump=read_json(ROOT/'results/national_event_audit_v1/metadata.json')['positive_training_increment_q95']
    train=cohort.loc[cohort.split.eq('train')]
    old_previous=raw[train.target_date_index.to_numpy()-1,train.station_index.to_numpy(),0].astype('float64')
    old_delta=train.label_pm25.to_numpy(dtype='float64')-old_previous
    np.testing.assert_allclose(np.quantile(old_delta[old_delta>0],.95),jump,rtol=0,atol=0)
    del train,old_previous,old_delta
    event_rows=[];macro_rows=[];season_rows=[]
    for split in SPLITS[2:]:
        rows=cohort.loc[cohort.split.eq(split)]
        d=rows.target_date_index.to_numpy();s=rows.station_index.to_numpy()
        y=rows.label_pm25.to_numpy(dtype='float64')
        previous=raw[d-1,s,0];last=hour[d-1,s,0]
        assert np.isfinite(previous).all() and np.isfinite(last).all()
        stage=stages(y,previous)
        masks={name:stage==name for name in ['ordinary','onset','persistent_high','recovery']}
        masks.update(all_above150=y>150,onset_above150=(stage=='onset')&(y>150),
                     rapid_rise_high=(y>75)&(y-previous>jump),
                     onset_above150_origin_last_high=(stage=='onset')&(y>150)&(last>75),
                     onset_above150_origin_last_low=(stage=='onset')&(y>150)&(last<=75))
        month=pd.DatetimeIndex(rows.target_date).month
        for method in list(METHODS)+list(REFERENCES):
            frame=frames[(method,'ensemble',split)];prediction=frame.prediction.to_numpy(dtype='float64')
            for name,mask in masks.items():
                event_rows.append(dict(kind=method,split=split,group=name,**metric(y[mask],prediction[mask])))
            error=prediction-y
            f=pd.DataFrame(dict(station=frame.station,square=error**2,absolute=abs(error),high=y>75))
            all_stations=f.groupby('station')[['square','absolute']].mean()
            high_stations=f.loc[f.high].groupby('station').square.mean()
            macro_rows.append(dict(kind=method,split=split,stations=len(all_stations),stations_with_high=len(high_stations),
                mean_station_RMSE=float(np.sqrt(all_stations.square).mean()),mean_station_MAE=float(all_stations.absolute.mean()),
                mean_high_station_RMSE=float(np.sqrt(high_stations).mean())))
            for season,months in [('winter',[12,1,2]),('spring',[3,4,5]),('summer',[6,7,8]),('autumn',[9,10,11])]:
                mask=month.isin(months)
                season_rows.append(dict(kind=method,split=split,season=season,**metric(y[mask],prediction[mask])))
    tables=dict(stage_metrics=pd.DataFrame(event_rows),station_macro_metrics=pd.DataFrame(macro_rows),season_metrics=pd.DataFrame(season_rows))
    for name,table in tables.items():table.to_csv(OUTPUT/f'{name}.csv',index=False)
    return tables


def export_figure(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(OUTPUT/f'{name}.{ext}',dpi=220)
    plt.close(fig)


def make_figures(metrics,intervals):
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    all_methods=list(METHODS)+list(REFERENCES)
    for ax,split,title in zip(axes,SPLITS[2:],['2023 viewed development','2024 Jan-Oct viewed development']):
        for i,method in enumerate(all_methods):
            row=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq(split)].iloc[0]
            ax.scatter(row.RMSE,row.RMSE_high,s=55 if method in METHODS else 32,
                marker='o' if method in METHODS else 'x',color=plt.get_cmap('tab20')(i),label=method)
        ax.set(xlabel='Overall RMSE (ug/m3)',ylabel='Target >75 RMSE (ug/m3)',title=title);ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('Same-history weight and target-mean attribution');fig.tight_layout(rect=(0,.18,1,.95))
    export_figure(fig,'attribution_tradeoff')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,METHODS):
        for i,seed in enumerate(SEEDS):
            history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');info=read_json(OUTPUT/f'{method}_{seed}.json')
            color=plt.get_cmap('tab10')(i);ax.plot(history.epoch,history.selection_score,color=color,label=str(seed))
            row=history.loc[history.epoch.eq(info['best_epoch'])].iloc[0];ax.scatter(row.epoch,row.selection_score,color=color,s=25)
        ax.set(title=method,xlabel='Epoch',ylabel='2022 selection score');ax.grid(alpha=.2)
    axes[0,0].legend(title='Seed',fontsize=8);fig.suptitle('Validation-only checkpoint selection');fig.tight_layout()
    export_figure(fig,'attribution_validation_curves')
    for split in SPLITS[2:]:
        rows=intervals.loc[intervals.split.eq(split)&intervals.block_days.eq(14)];labels=[a+' - '+b for a,b in PAIRS]
        fig,axes=plt.subplots(1,2,figsize=(12,max(4,.34*len(labels)+1.5)),sharey=True)
        for ax,group in zip(axes,['overall','high']):
            part=rows.loc[rows.group.eq(group)].set_index('comparison').loc[labels];positions=np.arange(len(labels))
            ax.hlines(positions,part.ci_low,part.ci_high,color='#4477aa',linewidth=1.5)
            ax.scatter(part.delta_RMSE,positions,color='#4477aa',s=20);ax.axvline(0,color='black',lw=.8)
            ax.set(yticks=positions,yticklabels=labels,xlabel='RMSE(left) - RMSE(right)',title=group+' / 14-day blocks');ax.grid(axis='x',alpha=.2)
        axes[0].invert_yaxis();fig.suptitle(split+' paired 95% intervals (unadjusted)',fontsize=11);fig.tight_layout()
        export_figure(fig,split+'_paired_intervals')


def run():
    completion=read_json(OUTPUT/'completion.json')
    assert completion['status']=='ready_for_independent_verification' and completion['new_forecasters']==18
    check_lock()
    meta=read_json(CACHE/'completion.json');scale=meta['scale']
    for name,digest in meta['sha256'].items():assert fingerprint(CACHE/name)==digest,name
    sources=['src/verify_report_label_attribution.py','src/national_matched_train.py','src/national_train.py',
             'src/national_evening_train.py','src/report_national_comparison.py','src/night_alarm_calibration.py',
             'src/audit_pollution_events.py']
    report_lock={p:fingerprint(ROOT/p) for p in sources};lock_path=OUTPUT/'report_lock.json'
    if lock_path.exists():assert read_json(lock_path)==report_lock
    else:write_json(lock_path,report_lock)
    if (OUTPUT/'report_completion.json').exists():
        done=read_json(OUTPUT/'report_completion.json')
        assert done['status']=='complete'
        assert done['report_source_sha256']==fingerprint(ROOT/'src/verify_report_label_attribution.py')
        assert fingerprint(ROOT/done['report'])==done['sha256']
        assert fingerprint(OUTPUT/'verification.json')==done['verification_sha256']
        for name,digest in done['generated_sha256'].items():assert fingerprint(OUTPUT/name)==digest,name
        verification=read_json(OUTPUT/'verification.json')
        assert verification['status']=='passed' and verification['report_source_sha256']==report_lock
        for name,digest in {**verification['artifact_sha256'],**verification['diagnostic_inputs_sha256']}.items():
            assert fingerprint(ROOT/name)==digest,name
        assert fingerprint(FACTORS/'completion.json')==verification['source_factors_manifest_sha256']
        for name,digest in read_json(FACTORS/'completion.json')['sha256'].items():
            assert fingerprint(FACTORS/name)==digest,name
        print('READ-ONLY completed label-attribution report integrity passed',flush=True)
        return
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    cohort=pd.read_parquet(COHORT,columns=['split','station','target_date','label_pm25','target_date_index','station_index'])
    # Keep station strings once, then share evaluation identity blocks across
    # every prediction frame. Reading 99 separate object-string columns would
    # waste gigabytes on a 16 GB laptop.
    cohort['split']=cohort['split'].astype('category')
    cohort['station']=cohort['station'].astype('category')
    canonical={}
    for split in SPLITS[1:]:
        rows=cohort.loc[cohort.split.eq(split)]
        canonical[split]=pd.DataFrame(dict(station=rows.station.astype('object').to_numpy(),
            target_date=pd.to_datetime(rows.target_date).to_numpy(),y=rows.label_pm25.to_numpy(dtype='float32')))
    strong_lock=read_json(ROOT/'results/strong_baseline_v1/protocol_lock.json')
    diagnostic_inputs={}
    for path in [ROOT/'data/national_v1/pollutant_daily.npy',ROOT/'data/monitor_confirmation_v1/hour_features.npy']:
        relative=str(path.relative_to(ROOT));expected=strong_lock['inputs'][relative]
        assert fingerprint(path)==expected
        diagnostic_inputs[relative]=expected
    event_meta=ROOT/'results/national_event_audit_v1/metadata.json'
    diagnostic_inputs[str(event_meta.relative_to(ROOT))]=fingerprint(event_meta)
    factors,identities=independent_factors(cohort)
    factor_sha=check_prepared_factors(factors,scale);identities.to_csv(OUTPUT/'factor_identity_checks.csv',index=False)
    del factors
    selection=read_json(OUTPUT/'selection.json')
    assert selection['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
    choices={(x['method'],int(x['seed'])):x for x in selection['choices']}
    assert len(choices)==18
    freeze=(OUTPUT/'selection.json').stat().st_mtime
    prediction_completion=read_json(OUTPUT/'prediction_completion.json')
    assert prediction_completion['selection_sha256']==fingerprint(OUTPUT/'selection.json')
    for name,digest in prediction_completion['sha256'].items():assert fingerprint(OUTPUT/name)==digest,name
    assert len(prediction_completion['sha256'])==36
    frames={};records=[];checks=[];budget=[];artifact_hashes={}
    all_methods=list(METHODS)+list(REFERENCES)
    for method in all_methods:
        directory,original=(OUTPUT,method) if method in METHODS else REFERENCES[method]
        directory=Path(directory)
        for seed in SEEDS:
            marker=directory/f'{original}_{seed}.json';info=read_json(marker)
            cp=directory/f'{original}_{seed}.pt'
            assert info['status']=='complete' and fingerprint(cp)==info['checkpoint_sha256']
            assert info['all_real_rows']==N_REAL
            history_path=directory/f'{original}_{seed}_history.csv';history=pd.read_csv(history_path)
            assert history.epoch.tolist()==list(range(1,len(history)+1)) and np.isfinite(history.selection_score).all()
            best=float('inf');best_epoch=0
            for row in history.to_dict('records'):
                if row['selection_score']<best-.001:best=float(row['selection_score']);best_epoch=int(row['epoch'])
            assert best_epoch==info['best_epoch']
            assert len(history)==30 or (len(history)>=10 and len(history)-best_epoch>=8)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=MatchedForecast(meta['stations'],74).cuda();init=initial_hash(model)
            assert init==info['initial_sha256']
            state=torch.load(cp,map_location='cuda',weights_only=True)
            assert state['initial_sha256']==init and state['epoch']==best_epoch and state['input_features']==74
            assert state['seed']==seed and info['parameter_count']==sum(p.numel() for p in model.parameters())==42017
            assert state['method']==original and state['stations']==meta['stations']
            if method in METHODS:
                choice=choices[(method,seed)]
                assert info['n_extra']==0 and fingerprint(cp)==choice['checkpoint_sha256'] and info['validation']==choice['validation']
                assert marker.stat().st_mtime<=freeze
                assert state['no_meteorology'] and state['information']=='REGION'
                assert fingerprint(history_path)==info['history_sha256']
                assert fingerprint(directory/f'{original}_{seed}_validation.parquet')==info['validation_prediction_sha256']
                assert fingerprint(FACTORS/f'factor_{seed}.npz')==info['factor_sha256']
                expected_weight='base_weight' if method in ['BASE','MEAN'] else 'effective_weight'
                expected_target={'BASE':'target_real','WEIGHT':'target_real','MEAN':'mu_GAN',
                                 'GAN_BOTH':'mu_GAN','DONOR_BOTH':'mu_DONOR','NN_BOTH':'mu_NN'}[method]
                assert state['unique_history'] and info['unique_history']
                assert state['weight_key']==info['weight_key']==expected_weight
                assert state['target_key']==info['target_key']==expected_target
                assert choice['best_epoch']==best_epoch
                assert info['epochs_run']==len(history) and info['optimizer_steps']==973*len(history)
            model.load_state_dict(state['state_dict'])
            budget.append(dict(kind=method,seed=seed,new_fit=method in METHODS,n_real=N_REAL,n_extra=info['n_extra'],
                epochs_run=len(history),best_epoch=best_epoch,batches_per_epoch=int(np.ceil((N_REAL+info['n_extra'])/2048)),
                total_optimizer_steps=int(np.ceil((N_REAL+info['n_extra'])/2048))*len(history),
                inference_parameters=42017,training_seconds=info.get('training_seconds'),peak_gpu_bytes=info.get('peak_gpu_bytes')))
            for split in SPLITS[1:]:
                path=directory/f'{original}_{seed}_{split}.parquet';frame=pd.read_parquet(path).reset_index(drop=True)
                rows=cohort.loc[cohort.split.eq(split)]
                assert frame.station.tolist()==rows.station.tolist()
                np.testing.assert_array_equal(pd.to_datetime(frame.target_date),pd.to_datetime(rows.target_date))
                np.testing.assert_array_equal(frame.y,rows.label_pm25)
                if method in METHODS and split!='validation':assert path.stat().st_mtime>=freeze
                prediction=replay(model,split,scale)
                np.testing.assert_array_equal(prediction,frame.prediction.to_numpy())
                calculated=score(frame.y,frame.prediction)
                if split=='validation':
                    for key,value in calculated.items():np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                # Share station/date/true-label blocks while retaining only the
                # unique prediction vector of each model. Shallow copies never
                # mutate the common identity columns.
                compact=canonical[split].copy(deep=False)
                compact['prediction']=frame.prediction.to_numpy(copy=False)
                frames[(method,seed,split)]=compact;records.append(dict(kind=method,seed=str(seed),split=split,**calculated))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(frame),new_fit=method in METHODS,max_difference=float(np.max(abs(prediction-frame.prediction.to_numpy())))))
                artifact_hashes[str(path.relative_to(ROOT))]=fingerprint(path)
                del frame,compact,prediction
            for path in [cp,marker,history_path]:artifact_hashes[str(path.relative_to(ROOT))]=fingerprint(path)
            print(f'PASS independent full cache replay {method} seed={seed}',flush=True)
            del model;torch.cuda.empty_cache()
    assert len(checks)==3*len(SEEDS)*len(all_methods)
    for method in all_methods:
        for split in SPLITS[1:]:
            members=[frames[(method,s,split)] for s in SEEDS]
            for member in members[1:]:aligned(members[0],member)
            prediction=np.stack([f.prediction.to_numpy(dtype='float64') for f in members]).mean(axis=0)
            frame=canonical[split].copy(deep=False);frame['prediction']=prediction
            frames[(method,'ensemble',split)]=frame
            frame.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(frame.y,frame.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    budget=pd.DataFrame(budget);budget.to_csv(OUTPUT/'training_budget.csv',index=False)
    stats=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    stats.columns=['_'.join(c) for c in stats.columns];stats.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    intervals=[];effects=[];alarms=[]
    for split in SPLITS[2:]:
        for a,b in PAIRS:
            for row in paired_blocks(frames[(a,'ensemble',split)],frames[(b,'ensemble',split)]):intervals.append(dict(split=split,comparison=a+' - '+b,**row))
            for seed in SEEDS:
                am=score(frames[(a,seed,split)].y,frames[(a,seed,split)].prediction)
                bm=score(frames[(b,seed,split)].y,frames[(b,seed,split)].prediction)
                effects.append(dict(split=split,comparison=a+' - '+b,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
    intervals=pd.DataFrame(intervals);effects=pd.DataFrame(effects)
    intervals.to_csv(OUTPUT/'paired_intervals.csv',index=False);effects.to_csv(OUTPUT/'per_seed_effects.csv',index=False)
    decisions=[]
    for a,b in PAIRS:
        comparison=a+' - '+b
        for group,column in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
            p=intervals.loc[intervals.comparison.eq(comparison)&intervals.group.eq(group)]
            e=effects.loc[effects.comparison.eq(comparison)]
            assert len(p)==len(e)==6
            result='decrease' if p.ci_high.lt(0).all() and e[column].lt(0).all() else ('increase' if p.ci_low.gt(0).all() and e[column].gt(0).all() else 'not_established')
            decisions.append(dict(comparison=comparison,group=group,stable_both_development_periods=result))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUTPUT/'cross_period_decisions.csv',index=False)
    for method in all_methods:
        for seed in SEEDS+['ensemble']:
            validation=frames[(method,seed,'validation')]
            for rate in [.01,.02,.05]:
                cut=calibration_cut(validation.y,validation.prediction,rate)
                for split in SPLITS[1:]:
                    f=frames[(method,seed,split)]
                    alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=rate,cut=cut,**operating(f.y,f.prediction,cut)))
    alarms=pd.DataFrame(alarms);alarms.to_csv(OUTPUT/'validation_budget_alarm_metrics.csv',index=False)
    interaction=factorial_interaction(frames);interaction.to_csv(OUTPUT/'exploratory_MSE_interaction.csv',index=False)
    influence=pair_influence(frames);influence.to_csv(OUTPUT/'date_influence.csv',index=False)
    groups=group_diagnostics(cohort,frames)
    make_figures(metrics,intervals)
    text='# 同历史标签增强的权重与目标均值归因实验\n\n'
    text+='本轮新增18个预测器：BASE、WEIGHT、MEAN、GAN_BOTH、DONOR_BOTH、NN_BOTH，各3个种子。每个模型每epoch使用全部1,992,472条真实TRAIN窗口一次；输入、初始化、unique顺序、AdamW、损失归一化、30轮上限和2022早停规则相同。模型不增加新历史信息，无气象数值。旧5类W2参考只读复用，新增54份与旧45份全量预测从独立CPU解码缓存重放，均要求逐值完全相等。\n\n'
    text+='设真实样本权重w，重复增强权重汇总后为q，真实与增强标签的加权均值为mu。BASE=(w,y)，WEIGHT=(q,y)，MEAN=(w,mu_GAN)，GAN_BOTH=(q,mu_GAN)；DONOR_BOTH和NN_BOTH使用相同q与供体方法各自的mu。权重干预与目标均值干预都只来源于2015—2021 TRAIN。199,248个增强槽位含重复anchor，必须累加而不能覆盖；不同anchor数见下表，并不代表统计独立的事件数。实际targets先按旧实现缩放为float32，float64累加，再转float32均值；舍入误差列按物理单位报告，完整恒等式在未舍入均值上成立。\n\n'
    text+=identities.round(6).to_markdown(index=False)
    text+='\n\n完整确定性加权平方误差可折叠为q*(f−mu)^2加与f无关的常数；这不是新的定理。旧expanded训练每epoch有2,191,720行和1,071步，新unique训练有1,992,472行和973步，两者的dropout、随机批次权重分母、AdamW、裁剪和早停路径可能不同。BOTH与旧GAN的差异只能说明训练表示与优化过程不同，不能归因于单一随机噪声。新BASE也重新训练，避免复用实现差异混入本轮因子对照。\n\n'
    text+='## 2022验证期\n\n'
    val=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation')]
    text+=val[['kind','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    text+='\n\n所有checkpoint仅按2022的0.5*(总体RMSE+高值RMSE)选择并完整冻结，之后才计算新的开发期预测。2022优先方法为'+selection['validation_priority']+'，属于开发候选；本轮不按照开发期排名选择确认模型，也不启动2025确认。\n\n![2022选择轨迹](attribution_validation_curves.png)\n\n'
    text+='## 固定比较的跨期方向\n\n'+decisions.to_markdown(index=False)
    text+='\n\n下降/上升要求两期三种子点估计方向一致，且两期集成7、14、28日历日配对块95%区间全部排除0。三种子在两个年份的六个点不是六次独立训练。全部比较与区间未作多重检验校正，属于已查看开发期的归因证据。区间包含共同日期内全国站点依赖，不能替代全新时间段的确认。\n\n![总体与高值折中](attribution_tradeoff.png)\n\n'
    for split in SPLITS[2:]:
        m=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq(split)]
        ci=intervals.loc[intervals.split.eq(split)&intervals.block_days.eq(14)]
        text+='## '+split+'\n\n'+m[['kind','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
        text+='\n\n14日块配对差值（左减右）：\n\n'+ci.round(4).to_markdown(index=False)
        text+='\n\n![固定配对区间]('+split+'_paired_intervals.png)\n\n'
    text+='## 影响诊断与探索性交互\n\n'
    text+='全部峰值保留在主指标中。日期删除仅是敏感性诊断，不能据此剔除难例。以下每组显示对差值影响最大的日期；完整逐日期结果见date_influence.csv。\n\n'
    top=influence.loc[influence.groupby(['comparison','split','group']).influence_delta.apply(lambda x:abs(x).idxmax()).to_numpy()]
    text+=top.round(5).to_markdown(index=False)
    text+='\n\n下表为预测MSE交互：(GAN_BOTH−WEIGHT)−(MEAN−BASE)，使用集成逐行平方误差及同日期配对块；单位为(ug/m3)^2。这是模型性能的探索性交互，不是训练目标恒等式本身，也不能作为新机制或统计确认。\n\n'
    text+=interaction.loc[interaction.block_days.eq(14)].round(5).to_markdown(index=False)
    text+='\n\n## 实际训练预算\n\n'+budget.to_markdown(index=False)
    text+='\n\n## 污染阶段、站点宏平均与季节\n\n全部高峰保留。以下为新方法在严重起涨和恢复阶段的集成诊断；各阶段全部旧新方法见stage_metrics.csv，站点宏平均见station_macro_metrics.csv，季节见season_metrics.csv。组别使用原始上一日均值和最后有效小时，而不是归一化数值回乘，避免阈值舍入误判。\n\n'
    stage_table=groups['stage_metrics']
    text+=stage_table.loc[stage_table.kind.isin(METHODS)&stage_table.group.isin(['onset_above150_origin_last_low','onset_above150_origin_last_high','recovery'])].round(4).to_markdown(index=False)
    text+='\n\n新方法站点宏平均：\n\n'+groups['station_macro_metrics'].loc[lambda x:x.kind.isin(METHODS)].round(4).to_markdown(index=False)
    text+='\n\n## 次要告警诊断\n\n2022负例的higher分位数固定1%、2%、5%阈值；真实事件仍是y>75，决策阈值与真值阈值分开。未来实际误报率允许漂移。以下显示集成2%验证预算。\n\n'
    text+=alarms.loc[alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)].round(4).to_markdown(index=False)
    text+='\n\n## 解释边界\n\n2023和2024均已查看，2024只到10月26日，现cohort保留历史天气资格条件；这些条件与全国全部原始站点覆盖不同。标签生成方法的优势只能与同unique权重、同target聚合规则的DONOR_BOTH/NN_BOTH比较；优于BASE、EP或旧expanded供体单独不能证明GAN必要。本轮没有读取2025浓度或预测误差。旧城市实验已用过2025年1—2月，最终主确认期只能按修正协议使用2025年3—12月，并待完整方案固定后进行。\n\n'
    text+='[训练协议](../../LABEL_ATTRIBUTION_PROTOCOL.md) · [训练源码](../../src/label_attribution.py) · [独立核验](verification.json) · [完整指标](metrics.csv) · [配对区间](paired_intervals.csv) · [单日影响](date_influence.csv) · [训练预算](training_budget.csv)。\n'
    report=OUTPUT/'同历史标签增强归因报告.md';report.write_text(text,encoding='utf8')
    write_json(OUTPUT/'verification.json',dict(status='passed',finished_at=stamp(),new_forecasters=18,
        full_prediction_replays=checks,replay_count=len(checks),independent_cpu_cache_decode=True,
        source_inputs_and_actual_checkpoints_verified=True,source_factors_manifest_sha256=factor_sha,
        train_only_identity_checks=identities.to_dict('records'),same_initialization=True,new_unique_rows_per_epoch=N_REAL,
        new_extra_rows=0,selection_before_new_development=True,no_2025_access=True,
        artifact_sha256=artifact_hashes,diagnostic_inputs_sha256=diagnostic_inputs,report_source_sha256=report_lock))
    generated=[p for p in OUTPUT.iterdir() if p.is_file() and (p.suffix in ['.csv','.png','.pdf','.svg'] or '_ensemble_' in p.name or p==report)]
    write_json(OUTPUT/'report_completion.json',dict(status='complete',finished_at=stamp(),
        report=str(report.relative_to(ROOT)),sha256=fingerprint(report),verification_sha256=fingerprint(OUTPUT/'verification.json'),
        report_source_sha256=fingerprint(ROOT/'src/verify_report_label_attribution.py'),
        generated_sha256={p.name:fingerprint(p) for p in generated}))
    print('LABEL ATTRIBUTION VERIFICATION AND REPORT COMPLETE',flush=True)


def main():
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:run()
    finally:awake(0x80000000)


if __name__=='__main__':main()
