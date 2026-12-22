"""Independent hourly weighted controls and fixed paired interaction reporting.

This module never fits a predictor or accesses new 2025 concentrations.  Hourly
values are reconstructed on CPU from residuals and truth masks; the trainer's
hour transform and model factory are deliberately not used for prediction.
"""
import ctypes
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from national_gan import ROOT, DATA, SEEDS, fingerprint, write_json, stamp
from national_train import score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from report_national_comparison import aligned, ensemble
from night_report_common import analyse, report_tables
from night_alarm_calibration import calibration_cut, operating

OUTPUT=ROOT/'results/hourly_weighted_v1'
FEATURES=ROOT/'data/hourly_process_v1'
CACHE=ROOT/'results/strong_baseline_v1/cache'
COHORT=ROOT/'data/precursor_information_v1/cohort.parquet'
MSE_REFERENCE=ROOT/'results/hourly_process_v1'
REFERENCES={method+'_MSE':(MSE_REFERENCE,method) for method in ['PAD','ORDERLESS','ORDERED']}
REFERENCES['LSTM_W2_OLD']=(ROOT/'results/regional_generation_v2','REGION_W2')
METHODS=['PAD_W2','ORDERLESS_W2','ORDERED_W2']
ALL_METHODS=METHODS+list(REFERENCES)
SPLITS=['train','validation','development_test','development_2024']
PAIRS=([('ORDERLESS_W2','PAD_W2'),('ORDERED_W2','PAD_W2'),('ORDERED_W2','ORDERLESS_W2')]+
    [(method+'_W2',method+'_MSE') for method in ['PAD','ORDERLESS','ORDERED']]+[('PAD_W2','LSTM_W2_OLD')])
INTERACTION=('ORDERED_W2','ORDERLESS_W2','ORDERED_MSE','ORDERLESS_MSE')
ACTIVE=np.array(list(range(12))+[38,42,44,48]+list(range(62,74)),dtype='int64')
N_REAL=1992472


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


class IndependentHourForecast(nn.Module):
    """Same frozen graph, independent of the trainer's class and factory."""
    def __init__(self,stations):
        super().__init__()
        self.hour_encoder=nn.Sequential(nn.Linear(48,16),nn.ReLU(),nn.Linear(16,8),nn.ReLU())
        self.forecast=MatchedForecast(stations,82)

    def forward(self,daily,hours,station,season,base):
        return self.forecast(torch.cat([daily,self.hour_encoder(hours)],dim=2),station,season,base)


def decode_daily(packed):
    history=np.zeros((len(packed),7,74),dtype='float32')
    history[:,:,ACTIVE]=packed[:,:196].reshape(-1,7,28)
    return history


def independent_hour_transform(values,mask,method):
    """CPU value sort followed by placement at existing valid clock slots."""
    assert values.shape==mask.shape and values.shape[-1]==24
    valid=np.asarray(mask,dtype=bool)
    if method=='PAD':out=np.zeros_like(values,dtype='float32')
    elif method=='ORDERED':out=np.where(valid,values,np.float32(0)).astype('float32')
    elif method=='ORDERLESS':
        ranked=np.sort(np.where(valid,values,np.float32(np.inf)),axis=-1)
        ranks=np.cumsum(valid,axis=-1,dtype='int64')-1
        out=np.take_along_axis(ranked,np.maximum(ranks,0),axis=-1)
        out=np.where(valid,out,np.float32(0)).astype('float32')
    else:raise ValueError(method)
    return np.concatenate([out,valid.astype('float32')],axis=-1)


def replay(model,method,split,rows,hour_data,scale):
    packed=np.load(CACHE/f'{split}_x.npy',mmap_mode='r')
    assert len(packed)==len(rows)
    residual,valid,normalized,stats=hour_data
    days=rows.target_date_index.to_numpy();stations=rows.station_index.to_numpy()
    mean=np.float32(stats['mean']);std=np.float32(stats['std'])
    parts=[];model.eval()
    with torch.inference_mode():
        for offset in range(0,len(packed),2048):
            end=min(offset+2048,len(packed));v=packed[offset:end]
            daily=torch.from_numpy(decode_daily(v)).cuda()
            s=torch.tensor(v[:,199].astype('int64'),device='cuda')
            season=torch.tensor(v[:,196:198],device='cuda')
            base=torch.tensor(v[:,198],device='cuda')
            if method=='LSTM_W2_OLD':p=model(daily,s,season,base)
            else:
                d=days[offset:end,None]-np.arange(7,0,-1)[None,:]
                si=stations[offset:end,None]
                mask=valid[d,si]
                values=(residual[d,si]-mean)/std
                values=np.where(mask.astype(bool),values,np.float32(0)).astype('float32')
                np.testing.assert_array_equal(values,normalized[d,si])
                mode=method.removesuffix('_W2').removesuffix('_MSE')
                hours=torch.from_numpy(independent_hour_transform(values,mask,mode)).cuda()
                p=model(daily,hours,s,season,base)
            parts.append((p*scale).clamp_min(0).cpu().numpy())
    return np.concatenate(parts)


def shared_frame(common,prediction):
    frame=common.copy(deep=False)
    frame['prediction']=np.asarray(prediction)
    return frame


def date_influence(frames):
    """Sensitivity only: leave-one-date-out never changes the primary cohort."""
    dates=[];pairs=[]
    for split in SPLITS[2:]:
        for method in ALL_METHODS:
            f=frames[(method,'ensemble',split)]
            y=f.y.to_numpy(dtype='float64');p=f.prediction.to_numpy(dtype='float64')
            for group,mask in [('overall',np.ones(len(f),dtype=bool)),('high',y>75)]:
                a=pd.DataFrame(dict(date=f.target_date.to_numpy()[mask],square=(p[mask]-y[mask])**2))
                a=a.groupby('date').square.agg(['sum','count'])
                total=a['sum'].sum();count=int(a['count'].sum());primary=np.sqrt(total/count)
                remaining=(count-a['count']).to_numpy()
                leave=np.sqrt(np.divide(total-a['sum'].to_numpy(),remaining,
                    out=np.full(len(a),np.nan),where=remaining>0))
                for date,sse,n,loo in zip(a.index,a['sum'],a['count'],leave):
                    dates.append(dict(split=split,kind=method,group=group,date=str(pd.Timestamp(date).date()),
                        n=int(n),date_SSE=float(sse),SSE_share=float(sse/total),primary_RMSE=float(primary),
                        leave_one_date_out_RMSE=float(loo),leave_one_date_out_change=float(loo-primary)))
        table=pd.DataFrame(dates);table=table.loc[table.split.eq(split)]
        for left,right in PAIRS:
            for group in ['overall','high']:
                a=table.loc[table.kind.eq(left)&table.group.eq(group)].set_index('date')
                b=table.loc[table.kind.eq(right)&table.group.eq(group)].set_index('date')
                assert a.index.equals(b.index)
                original=float(a.primary_RMSE.iloc[0]-b.primary_RMSE.iloc[0])
                changes=a.leave_one_date_out_RMSE-b.leave_one_date_out_RMSE
                for date,value in changes.items():
                    pairs.append(dict(split=split,comparison=left+' - '+right,group=group,date=date,
                        primary_delta_RMSE=original,leave_one_date_out_delta_RMSE=float(value),
                        change_from_primary=float(value-original),ranking_flip=bool(value*original<0)))
    table=pd.DataFrame(dates);paired=pd.DataFrame(pairs)
    table.to_csv(OUTPUT/'date_error_contributions.csv',index=False)
    paired.to_csv(OUTPUT/'leave_one_date_out_pairs.csv',index=False)
    summary=paired.groupby(['split','comparison','group']).agg(
        dates=('date','size'),ranking_flip_dates=('ranking_flip','sum'),primary_delta=('primary_delta_RMSE','first'),
        min_leave_one_date_out_delta=('leave_one_date_out_delta_RMSE','min'),
        max_leave_one_date_out_delta=('leave_one_date_out_delta_RMSE','max')).reset_index()
    summary.to_csv(OUTPUT/'influence_summary.csv',index=False)
    return summary


def interaction_evidence(frames):
    """One predeclared four-predictor contrast on shared calendar blocks.

    The estimand is (ORDERED_W2-ORDERLESS_W2) -
    (ORDERED_MSE-ORDERLESS_MSE), each subtraction in physical-unit RMSE.
    It is not a contrast of pooled training losses or unpaired intervals.
    """
    rows=[];seed_rows=[]
    for split in SPLITS[2:]:
        f=[frames[(method,'ensemble',split)] for method in INTERACTION]
        for frame in f[1:]:aligned(f[0],frame)
        y=f[0].y.to_numpy(dtype='float64')
        squared=[(frame.prediction.to_numpy(dtype='float64')-y)**2 for frame in f]
        for group,mask in [('overall',np.ones(len(y),dtype=bool)),('high',y>75)]:
            data=pd.DataFrame(dict(date=f[0].target_date,n=mask.astype('int64'),
                **{f'sse{i}':np.where(mask,values,0) for i,values in enumerate(squared)}))
            calendar=pd.date_range(data.date.min(),data.date.max(),freq='D')
            columns=[f'sse{i}' for i in range(4)]+['n']
            values=data.groupby('date')[columns].sum().reindex(calendar,fill_value=0).to_numpy(dtype='float64')
            total=values.sum(axis=0);rmse=np.sqrt(total[:4]/total[4])
            point=float(rmse[0]-rmse[1]-rmse[2]+rmse[3])
            for length in [7,14,28]:
                rng=np.random.default_rng(2026)
                starts=rng.integers(0,len(calendar),size=(2000,int(np.ceil(len(calendar)/length))))
                indices=((starts[:,:,None]+np.arange(length))%len(calendar)).reshape(2000,-1)[:,:len(calendar)]
                sums=values[indices].sum(axis=1);keep=sums[:,4]>0
                sampled=np.sqrt(sums[keep,:4]/sums[keep,4,None])
                contrast=sampled[:,0]-sampled[:,1]-sampled[:,2]+sampled[:,3]
                rows.append(dict(split=split,group=group,block_days=length,
                    delta_RMSE_interaction=point,ci_low=float(np.quantile(contrast,.025)),
                    ci_high=float(np.quantile(contrast,.975)),valid_bootstrap_repetitions=int(keep.sum()),
                    bootstrap_seed=2026,shared_four_predictor_blocks=True))
            for seed in SEEDS:
                predictions=[frames[(method,seed,split)].prediction.to_numpy(dtype='float64') for method in INTERACTION]
                r=[np.sqrt(np.mean((p[mask]-y[mask])**2)) for p in predictions]
                seed_rows.append(dict(split=split,group=group,seed=seed,
                    delta_RMSE_interaction=float(r[0]-r[1]-r[2]+r[3])))
    intervals=pd.DataFrame(rows);effects=pd.DataFrame(seed_rows)
    intervals.to_csv(OUTPUT/'clock_order_weight_interaction_intervals.csv',index=False)
    effects.to_csv(OUTPUT/'clock_order_weight_interaction_per_seed.csv',index=False)
    decisions=[]
    for group in ['overall','high']:
        c=intervals.loc[intervals.group.eq(group)];e=effects.loc[effects.group.eq(group)]
        assert len(c)==len(e)==6
        direction=('decrease' if c.ci_high.lt(0).all() and e.delta_RMSE_interaction.lt(0).all() else
            ('increase' if c.ci_low.gt(0).all() and e.delta_RMSE_interaction.gt(0).all() else 'not_established'))
        decisions.append(dict(group=group,stable_both_development_periods=direction,
            negative_meaning='W2 strengthens ORDERED versus ORDERLESS RMSE benefit'))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUTPUT/'clock_order_weight_interaction_decisions.csv',index=False)
    return intervals,effects,decisions


def verify_observed_station_macros(frames,macro):
    """Independent observed=True grouping checks every reported macro field."""
    checks=[]
    for split in SPLITS[2:]:
        for method in ALL_METHODS:
            f=frames[(method,'ensemble',split)]
            y=f.y.to_numpy(dtype='float64');error=f.prediction.to_numpy(dtype='float64')-y
            data=pd.DataFrame(dict(station=f.station,square=error**2,absolute=abs(error),high=y>75))
            a=data.groupby('station',observed=True)[['square','absolute']].mean()
            h=data.loc[data.high].groupby('station',observed=True).square.mean()
            reported=macro.loc[macro.kind.eq(method)&macro.split.eq(split)].iloc[0]
            assert int(reported.stations)==len(a)==f.station.nunique()
            assert int(reported.stations_with_high)==len(h)==f.loc[f.y.gt(75),'station'].nunique()
            expected_stations,expected_high=(1088,960) if split=='development_test' else (1069,931)
            assert len(a)==expected_stations and len(h)==expected_high
            for key,value in dict(mean_station_RMSE=float(np.sqrt(a.square).mean()),
                mean_station_MAE=float(a.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(h).mean())).items():
                np.testing.assert_allclose(reported[key],value,rtol=0,atol=1e-12)
            checks.append(dict(split=split,kind=method,stations=len(a),stations_with_high=len(h),
                all_three_macro_values_independently_verified=True))
    pd.DataFrame(checks).to_csv(OUTPUT/'observed_station_macro_verification.csv',index=False)
    return checks


def run():
    complete=read_json(OUTPUT/'completion.json')
    assert complete['status']=='ready_for_independent_verification' and complete['new_forecasters']==9
    assert complete['new_development_prediction_files']==18 and complete['new_generators']==0
    lock=read_json(OUTPUT/'protocol_lock.json')
    assert lock['pairs']==[list(pair) for pair in PAIRS]
    assert lock['interaction']==list(INTERACTION)
    assert lock['methods']==METHODS and lock['seeds']==SEEDS
    for section in ['sources','inputs']:
        for path,digest in lock.get(section,{}).items():
            assert fingerprint(ROOT/path)==digest,path
    feature_complete=read_json(FEATURES/'completion.json')
    assert feature_complete['status']=='complete'
    for path,digest in feature_complete['sha256'].items():assert fingerprint(FEATURES/path)==digest,path
    feature_verification=read_json(FEATURES/'verification.json')
    assert feature_verification['status']=='passed'
    assert feature_verification['raw_source_days_verified']==3401
    assert feature_verification['independent_csv_days']==50
    assert feature_verification['past_only_windows_checked']==100
    assert feature_verification['all_array_normalization_exact']
    assert feature_verification['all_observed_counts_equal_canonical']
    assert feature_verification['completion_sha256']==fingerprint(FEATURES/'completion.json')
    assert feature_verification['cohort_sha256']==fingerprint(COHORT)
    meta=read_json(CACHE/'completion.json');scale=meta['scale'];stations=meta['stations']
    for path,digest in meta['sha256'].items():assert fingerprint(CACHE/path)==digest,path
    report_sources=['src/verify_report_hourly_weighted.py','src/night_report_common.py',
        'src/night_alarm_calibration.py','src/report_national_comparison.py','src/national_matched_train.py']
    report_lock={p:fingerprint(ROOT/p) for p in report_sources}
    if (OUTPUT/'report_lock.json').exists():assert read_json(OUTPUT/'report_lock.json')==report_lock
    else:write_json(OUTPUT/'report_lock.json',report_lock)
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    class Context:pass
    study=Context();study.index=pd.read_parquet(COHORT)
    study.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    hour_data=(np.load(FEATURES/'residuals.npy',mmap_mode='r'),
        np.load(FEATURES/'valid.npy',mmap_mode='r'),np.load(FEATURES/'normalized.npy',mmap_mode='r'),
        read_json(FEATURES/'normalizer.json'))
    assert hour_data[0].shape==hour_data[1].shape==hour_data[2].shape==(study.raw.shape[0],stations,24)
    assert hour_data[1].dtype==np.dtype('uint8')
    processed=np.load(FEATURES/'processed_days.npy')
    common={};rows={}
    for split in SPLITS[1:]:
        rows[split]=study.index.loc[study.index.split.eq(split)]
        c=rows[split][['station','target_date']].reset_index(drop=True)
        # The locked common helper defaults to observed=False.  Object labels
        # contain only actual rows, preventing unused categorical-group counts.
        c['station']=c.station.astype('object');c['y']=rows[split].label_pm25.to_numpy(dtype='float32')
        common[split]=c
        for lag in range(1,8):assert processed[rows[split].target_date_index.to_numpy()-lag].all()
    selection=read_json(OUTPUT/'selection.json');choices={(r['method'],r['seed']):r for r in selection['choices']}
    assert len(choices)==9
    assert selection['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
    frozen_cuts={(r['method'],str(r['seed']),float(r['nominal_validation_FPR'])):float(r['prediction_cut'])
        for r in selection['validation_alarm_cuts']}
    assert len(frozen_cuts)==36
    prediction_complete=read_json(OUTPUT/'prediction_completion.json')
    assert prediction_complete['selection_sha256']==fingerprint(OUTPUT/'selection.json')
    assert len(prediction_complete['sha256'])==18
    for path,digest in prediction_complete['sha256'].items():assert fingerprint(OUTPUT/path)==digest,path
    freeze=(OUTPUT/'selection.json').stat().st_mtime
    frames={};records=[];checks=[];budgets=[];initials={};provenance=[]
    for method in ALL_METHODS:
        is_new=method in METHODS
        directory,original=(OUTPUT,method) if is_new else REFERENCES[method]
        for seed in SEEDS:
            info=read_json(directory/f'{original}_{seed}.json')
            assert info['status']=='complete' and info['all_real_rows']==N_REAL and info['n_extra']==0
            cp=directory/f'{original}_{seed}.pt'
            assert fingerprint(cp)==info['checkpoint_sha256']
            history_path=directory/f'{original}_{seed}_history.csv';history=pd.read_csv(history_path)
            assert history.epoch.tolist()==list(range(1,len(history)+1))
            best=float('inf');best_epoch=0
            for r in history.to_dict('records'):
                if r['selection_score']<best-.001:best=float(r['selection_score']);best_epoch=int(r['epoch'])
            assert best_epoch==info['best_epoch'] and len(history)==info['epochs_run']
            assert len(history)==30 or (len(history)>=10 and len(history)-best_epoch>=8)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=(MatchedForecast(stations,74) if method=='LSTM_W2_OLD' else IndependentHourForecast(stations)).cuda()
            init=initial_hash(model);assert init==info['initial_sha256']
            state=torch.load(cp,map_location='cuda',weights_only=True)
            assert state['epoch']==best_epoch and state['seed']==seed and state['initial_sha256']==init
            expected=42017 if method=='LSTM_W2_OLD' else 44473
            assert sum(p.numel() for p in model.parameters())==info['parameter_count']==expected
            if is_new:
                assert info['method']==method and state['method']==method
                assert fingerprint(cp)==choices[(method,seed)]['checkpoint_sha256']
                assert info['validation']==choices[(method,seed)]['validation']
                assert best_epoch==choices[(method,seed)]['best_epoch']
                assert (directory/f'{original}_{seed}.json').stat().st_mtime<=freeze
                assert state['input_features']==82
                assert state['information']=='REGION_PLUS_PAST_PM25_HOURLY'
                assert state['no_meteorology'] and state['no_augmentation'] and state['parameter_count']==44473
                initials[(method,seed)]=init
                for key,path in [('history_sha256',history_path),
                    ('validation_prediction_sha256',directory/f'{original}_{seed}_validation.parquet')]:
                    assert fingerprint(path)==info[key]
                assert fingerprint(FEATURES/'completion.json')==info['feature_completion_sha256']
                assert fingerprint(FEATURES/'verification.json')==info['feature_verification_sha256']
                assert info['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
            elif method=='LSTM_W2_OLD':assert state['input_features']==74
            else:
                assert state['input_features']==82 and state['method']==original
                initials[(method,seed)]=init
            model.load_state_dict(state['state_dict'])
            budgets.append(dict(kind=method,seed=seed,n_real=N_REAL,n_extra=0,
                epochs_run=len(history),best_epoch=best_epoch,parameters=expected,
                batches_per_epoch=int(np.ceil(N_REAL/2048)),
                optimizer_steps=int(np.ceil(N_REAL/2048))*len(history),
                measured_epoch_seconds=float(history.seconds.sum()),
                use='context only' if method=='LSTM_W2_OLD' else 'capacity-matched hour/loss controls'))
            for split in SPLITS[1:]:
                path=directory/f'{original}_{seed}_{split}.parquet'
                if is_new and split!='validation':assert path.stat().st_mtime>=freeze
                source=pd.read_parquet(path).reset_index(drop=True)
                assert source.station.tolist()==rows[split].station.tolist()
                np.testing.assert_array_equal(pd.to_datetime(source.target_date),pd.to_datetime(rows[split].target_date))
                np.testing.assert_array_equal(source.y.to_numpy(),rows[split].label_pm25.to_numpy())
                prediction=replay(model,method,split,rows[split],hour_data,scale)
                np.testing.assert_array_equal(prediction,source.prediction.to_numpy())
                f=shared_frame(common[split],source.prediction.to_numpy());calculated=score(f.y,f.prediction)
                if split=='validation':
                    for key,value in calculated.items():np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f
                records.append(dict(kind=method,seed=str(seed),split=split,**calculated))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(f),
                    max_difference=float(np.max(abs(prediction-source.prediction.to_numpy())))))
                provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
                del source,prediction
            print(f'PASS independent CPU hourly transform and full replay {method} seed={seed}',flush=True)
            del model;torch.cuda.empty_cache()
    assert len(checks)==63
    for seed in SEEDS:
        assert len({initials[(method,seed)] for method in METHODS+['PAD_MSE','ORDERLESS_MSE','ORDERED_MSE']})==1
    for method in ALL_METHODS:
        for split in SPLITS[1:]:
            f=ensemble([frames[(method,s,split)] for s in SEEDS])
            frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);assert len(metrics)==84
    metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    budget=pd.DataFrame(budgets);budget.to_csv(OUTPUT/'training_budget.csv',index=False)
    stats=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    stats.columns=['_'.join(c) for c in stats.columns];stats.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    tables=analyse(OUTPUT,study,frames,ALL_METHODS,SPLITS[2:],PAIRS,
        np.load(ROOT/'data/monitor_confirmation_v1/hour_features.npy',mmap_mode='r'))
    macro_checks=verify_observed_station_macros(frames,tables['station_macro_metrics'])
    interaction_intervals,interaction_effects,interaction_decisions=interaction_evidence(frames)
    decisions=[]
    for left,right in PAIRS:
        comparison=left+' - '+right
        for group,column in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
            c=tables['paired_intervals'].loc[lambda x:x.comparison.eq(comparison)&x.group.eq(group)]
            e=tables['per_seed_effects'].loc[lambda x:x.comparison.eq(comparison)]
            assert len(c)==len(e)==6
            result=('decrease' if c.ci_high.lt(0).all() and e[column].lt(0).all() else
                ('increase' if c.ci_low.gt(0).all() and e[column].gt(0).all() else 'not_established'))
            decisions.append(dict(comparison=comparison,group=group,stable_both_development_periods=result,
                interpretation='context; capacity and mask differ' if right=='LSTM_W2_OLD' else 'fixed equal nominal parameter count'))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUTPUT/'cross_period_decisions.csv',index=False)
    alarms=[]
    for method in ALL_METHODS:
        for seed in SEEDS+['ensemble']:
            validation=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:
                cut=calibration_cut(validation.y,validation.prediction,q)
                if method in METHODS:assert cut==frozen_cuts[(method,str(seed),q)]
                for split in SPLITS[1:]:
                    f=frames[(method,seed,split)]
                    alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,cut=cut,
                        **operating(f.y,f.prediction,cut)))
    alarms=pd.DataFrame(alarms);alarms.to_csv(OUTPUT/'validation_budget_alarm_metrics.csv',index=False)
    influence=date_influence(frames)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharex=True,sharey=True)
    for ax,method in zip(axes,METHODS):
        for i,seed in enumerate(SEEDS):
            h=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv')
            info=read_json(OUTPUT/f'{method}_{seed}.json')
            color=plt.get_cmap('tab10')(i);ax.plot(h.epoch,h.selection_score,color=color,label=str(seed))
            selected=h.loc[h.epoch.eq(info['best_epoch'])].iloc[0]
            ax.scatter(selected.epoch,selected.selection_score,color=color,s=22)
        ax.set(title=method,xlabel='Epoch',ylabel='2022 selection score');ax.grid(alpha=.2)
    axes[0].legend(title='Seed',fontsize=8)
    fig.suptitle('Same hourly capacity and W2: 2022 checkpoint selection only')
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(OUTPUT/f'hourly_weighted_validation_curves.{ext}',dpi=220)
    plt.close(fig)
    validation=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation')]
    current_validation=validation.loc[validation.kind.isin(METHODS)]
    assert current_validation.sort_values('selection_score').iloc[0]['kind']==selection['validation_priority']
    text='# 全国小时过程加权对照：完整实验报告\n\n'
    text+='完成 9 个新增预测器、27 份新增全量预测，以及 36 份只读参考预测的独立重放。全部 63 份预测逐元素一致。84 行指标完整保留；没有按开发期结果删方法或峰值。\n\n'
    text+='新增 PAD_W2、ORDERLESS_W2、ORDERED_W2 使用相同 48→16→8 小时编码器和 82 列残差 LSTM，共 44,473 参数。W2 只由原始目标 y>75 决定权重 2，其余权重 1；每批损失为加权平方误差和除以该批权重和。每轮全部 1,992,472 个真实 TRAIN 窗口一次，无增强、无新 GAN。三个 MSE 参考来自上一阶段的冻结模型，输入、容量和初始化相同。\n\n'
    text+='PAD 新增残差值为零，三模式保留相同的真实小时有效性标记。ORDERLESS 将有效残差升序放回原有效时钟槽，ORDERED 保留真实时钟次序。LAST、跨日顺序和小时缺失模式继续保留，ORDERLESS 不代表整个输入去时序。PAD 残差输入权重缺少来自数据的梯度，名义容量相同不等于实际活跃容量完全相同。\n\n'
    text+='前三个主比较检验 W2 下的分布和时钟增量，接下来三个主比较分别检验各模式 W2−MSE。PAD_W2−LSTM_W2_OLD 仅为背景：旧模型为 74 列、42,017 参数并缺少新增完整小时缺失模式，不能把差异纯归因于容量或信息。所有小时属于目标日之前七个日历日。\n\n'
    text+='小时预处理完全复用不可变数据，日内残差按历史 canonical 日均中心化，全局均值和标准差只拟合唯一 TRAIN 历史站点日的有效小时。归一化与有效值排序由独立 CPU 代码重建，未调用训练器转换函数。见[来源和统计核验](../../data/hourly_process_v1/verification.json)。\n\n'
    text+='## 2022 冻结选择\n\n'+validation[['kind','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    text+='\n\n9 个新增 checkpoint、新增三个 W2 候选中的集成优先方法和 36 个告警阈值先按 2022 冻结，再生成两期开发预测。所有小时模式在同一种子下的初始化 SHA 相同，MSE 和 W2 也相同。最大 30、最少 10 轮，8 轮无超过 0.001 的进步停止；选择分数为整体与高值 RMSE 的平均。\n\n![加权选择轨迹](hourly_weighted_validation_curves.png)\n\n'
    text+='## 固定比较跨期方向\n\n'+decisions.to_markdown(index=False)
    text+='\n\n稳定方向要求两期集成的 7/14/28 日日期块区间均排除 0，且同三种子在两期的六个点估计同向。两期来自同三次拟合，不算六次独立训练。所有 95% 区间未作多重比较校正，属于已查看开发期的探索证据，不能替代独立确认。\n\n'
    text+='## 预定义时钟与权重交互\n\n'
    text+='交互为 (ORDERED_W2−ORDERLESS_W2)−(ORDERED_MSE−ORDERLESS_MSE)，每项为 RMSE。负值表示 W2 增强了真实时钟相对排序残差的收益，正值表示该收益减弱。四组预测共享完全相同的日期块，保留整个日期内的站点记录；不是把两条区间相减，也不是训练损失的交互。\n\n'
    text+='这是性能差值的描述性扩展。该交互在 MSE 开发结果已经查看后、新增 W2 拟合之前固定，不属于整个因子实验预先未见的确认，也不自动给出因果或新算法结论。\n\n'
    text+=interaction_decisions.to_markdown(index=False)
    text+='\n\n'+interaction_intervals.loc[interaction_intervals.block_days.eq(14)].round(5).to_markdown(index=False)
    text+='\n\n'+interaction_effects.round(5).to_markdown(index=False)
    text+='\n\n[全部 7/14/28 日交互区间](clock_order_weight_interaction_intervals.csv)。这项机制诊断也只是开发期证据，不意味着已经验证新算法或 GAN 必要性。\n\n'
    text+='## 实际站点宏平均\n\n'
    text+='本轮在通用分析前使用实际 object 站点标签，并以 observed=True 独立复核。2023 实际站点数 1088、有高值观测站点 960；2024 为 1069、931。全部七个方法共 14 组计数和三项宏平均一致，避免上一阶段未观测 categorical 类别的计数问题。\n\n'
    text+=tables['station_macro_metrics'].round(4).to_markdown(index=False)
    text+='\n\n[宏平均独立核验](observed_station_macro_verification.csv)、[上一阶段追加更正](../hourly_process_v1/macro_correction/高值站点计数更正.md)。原阶段文件没有修改。\n\n'
    text+='## 单日影响诊断\n\n'+influence.round(4).to_markdown(index=False)
    text+='\n\n逐日去除仅用于敏感性诊断，全部日期和高峰保留在主指标。相邻站点同一事件没有被当成独立重复。\n\n'
    text+='## 实际预算\n\n'+budget.round(3).to_markdown(index=False)
    text+='\n\nMSE 参考来自既往已完成拟合；新三模式只新增 9 次训练。不同损失的提前停止轮次可不同，实际优化步骤在表中完整保留，没有宣称计算量完全相同。\n\n'
    text+='## 2022 负例误报预算 2% 的告警诊断\n\n'
    text+='事件真值仍为 y>75；决策阈值只按 2022 负例校准，新方法均与预先冻结阈值精确一致。未来实际误报率可以漂移。\n\n'
    text+=alarms.loc[alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)].round(4).to_markdown(index=False)
    for split in SPLITS[2:]:text+=report_tables(metrics,tables,split)
    text+='\n\n## 解释边界\n\n'
    text+='2023 和 2024 年 1—10 月均已查看。cohort、标签、TRAIN 统计和日级信息一致；历史天气资格筛选仍限制全国覆盖范围，两期可用行规则也有差异。2024 只到 10 月 26 日，不等于全年。\n\n'
    text+='完整日源文件通常次日发布，当前是回溯性研究，不能直接宣称提前 24 小时的业务预报。小型小时编码器、两档损失与一次加权配方只验证具体机制；标准编码器和 W2 不算算法创新，本轮没有加入 GAN，因此不能证明 GAN 在新小时条件下必要。\n\n'
    text+='2025 年 1—2 月曾用于旧城市汇总实验；2025 年 3—12 月主确认范围单独固定。本轮没有读取新 2025 浓度或误差，也没有根据开发排名回写确认协议。\n\n'
    text+='[协议](../../HOURLY_WEIGHTED_PROTOCOL.md)、[训练源码](../../src/hourly_weighted.py)、[独立重放源码](../../src/verify_report_hourly_weighted.py)、[全部指标](metrics.csv)、[预算](training_budget.csv)、[核验](verification.json)、[单日贡献](date_error_contributions.csv)、[单日差值敏感性](leave_one_date_out_pairs.csv)。\n'
    report=OUTPUT/'全国小时过程加权对照报告.md';report.write_text(text,encoding='utf8')
    artifact_names=['metrics.csv','training_budget.csv','seed_mean_std.csv','cross_period_decisions.csv',
        'validation_budget_alarm_metrics.csv','date_error_contributions.csv','leave_one_date_out_pairs.csv',
        'influence_summary.csv','clock_order_weight_interaction_intervals.csv',
        'clock_order_weight_interaction_per_seed.csv','clock_order_weight_interaction_decisions.csv',
        'observed_station_macro_verification.csv',report.name]+[name+'.csv' for name in tables]
    artifact_names += [f'{method}_ensemble_{split}.parquet' for method in ALL_METHODS for split in SPLITS[1:]]
    artifact_names += [f'{split}_{plot}.{ext}' for split in SPLITS[2:]
        for plot in ['tradeoff','paired_intervals','alarm_tradeoff'] for ext in ['png','pdf','svg']]
    artifact_names += [f'hourly_weighted_validation_curves.{ext}' for ext in ['png','pdf','svg']]
    derived_sha256={name:fingerprint(OUTPUT/name) for name in artifact_names}
    write_json(OUTPUT/'verification.json',dict(status='passed',finished_at=stamp(),new_forecasters=9,
        full_prediction_replays=checks,full_prediction_files=63,new_prediction_files=27,reference_prediction_files=36,
        old_hourly_MSE_prediction_files=27,old_context_prediction_files=9,
        independent_cpu_hour_transform=True,all_prediction_replays_bitwise_equal=True,
        same_seed_initial_sha256=initials_to_json(initials),no_cohort_changes=True,no_new_2025_concentration_access=True,
        feature_verification_sha256=fingerprint(FEATURES/'verification.json'),
        feature_completion_sha256=fingerprint(FEATURES/'completion.json'),
        feature_normalizer_sha256=fingerprint(FEATURES/'normalizer.json'),
        protocol_lock_sha256=fingerprint(OUTPUT/'protocol_lock.json'),report_sources=report_lock,
        observed_station_macro_checks=macro_checks,station_macro_counts_observed_only=True,
        fixed_clock_order_weight_interaction=list(INTERACTION),interaction_shared_four_predictor_blocks=True,
        derived_report_output_sha256=derived_sha256,
        prediction_provenance=provenance))
    write_json(OUTPUT/'report_completion.json',dict(status='complete',finished_at=stamp(),report=str(report.relative_to(ROOT)),
        report_sha256=fingerprint(report),metrics_sha256=fingerprint(OUTPUT/'metrics.csv'),
        verification_sha256=fingerprint(OUTPUT/'verification.json'),source_sha256=fingerprint(Path(__file__))))
    print('HOURLY WEIGHTED INDEPENDENT VERIFICATION AND COMPLETE REPORT PASSED',flush=True)


def initials_to_json(initials):
    return [dict(method=method,seed=seed,initial_sha256=digest) for (method,seed),digest in initials.items()]


def main():
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:run()
    finally:awake(0x80000000)


if __name__=='__main__':main()
