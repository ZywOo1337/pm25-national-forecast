"""Independent checkpoint replay and complete reporting for fixed overnight studies."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_gan import ROOT, SEEDS, fingerprint, write_json
from national_train import score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from report_national_comparison import aligned, ensemble, paired_blocks
from audit_pollution_events import stages, metric
from verify_report_last_balancing import alarm_metrics


def replay_models(output, study, methods, splits, model_class=MatchedForecast):
    frames={}; records=[]; checks=[]; budgets=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=model_class(study.raw.shape[1],50).cuda(); init=initial_hash(model)
        for method in methods:
            info=json.loads((output/f'{method}_{seed}.json').read_text(encoding='utf-8'))
            path=output/f'{method}_{seed}.pt'
            assert info['status']=='complete' and fingerprint(path)==info['checkpoint_sha256']
            state=torch.load(path,map_location='cuda',weights_only=True)
            assert state['input_features']==50 and state['initial_sha256']==init==info['initial_sha256']
            assert state['seed']==seed and state['epoch']==info['best_epoch']
            history=pd.read_csv(output/f'{method}_{seed}_history.csv'); best=float('inf'); epoch=0
            for row in history.itertuples(index=False):
                if row.selection_score<best-.001: best=float(row.selection_score);epoch=int(row.epoch)
            assert epoch==info['best_epoch']
            n=len(study.positions['train']);extra=int(info.get('n_extra',0));batches=int(np.ceil((n+extra)/2048))
            budgets.append(dict(kind=method,seed=seed,n_real=n,n_extra=extra,epochs_run=len(history),best_epoch=epoch,
                                batches_per_epoch=batches,total_optimizer_steps=batches*len(history)))
            if hasattr(study,'active'):study.active=method
            model.load_state_dict(state['state_dict'])
            for split in splits:
                f=pd.read_parquet(output/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)
                cohort=study.index.loc[study.index.split.eq(split)]
                assert f.station.tolist()==cohort.station.tolist()
                np.testing.assert_array_equal(pd.to_datetime(f.target_date),pd.to_datetime(cohort.target_date))
                np.testing.assert_array_equal(f.y,cohort.label_pm25)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                calculated=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in calculated.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f
                records.append(dict(kind=method,seed=str(seed),split=split,**calculated))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS replay {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    for method in methods:
        for split in splits:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(output/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(output/'metrics.csv',index=False)
    pd.DataFrame(budgets).to_csv(output/'training_budget.csv',index=False)
    m=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    m.columns=['_'.join(c) for c in m.columns];m.reset_index().to_csv(output/'seed_mean_std.csv',index=False)
    return frames,metrics,checks


def analyse(output,study,frames,methods,splits,pairs,hour):
    intervals=[]; effects=[]; alarms=[]; stage_rows=[]; macro=[]; seasonal=[]
    jump=json.loads((ROOT/'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    for split in splits:
        cohort=study.index.loc[study.index.split.eq(split)]
        y=cohort.label_pm25.to_numpy();days=cohort.target_date_index.to_numpy();station=cohort.station_index.to_numpy()
        previous=study.raw[days-1,station,0];last=hour[days-1,station,0];assert np.isfinite(last).all()
        stage=stages(y,previous)
        masks={g:stage==g for g in ['ordinary','onset','persistent_high','recovery']}
        masks.update(onset_above150=(stage=='onset')&(y>150),all_above150=y>150,
                     rapid_rise_high=(y>75)&(y-previous>jump),
                     onset_above150_origin_last_high=(stage=='onset')&(y>150)&(last>75),
                     onset_above150_origin_last_low=(stage=='onset')&(y>150)&(last<=75))
        for method in methods:
            f=frames[(method,'ensemble',split)]
            for group,mask in masks.items():stage_rows.append(dict(kind=method,split=split,group=group,**metric(y[mask],f.prediction.to_numpy()[mask])))
            for seed in SEEDS+['ensemble']:
                s=frames[(method,seed,split)]
                for threshold in [75,150]:alarms.append(dict(kind=method,split=split,seed=str(seed),**alarm_metrics(y,s.prediction,threshold)))
            e=f.prediction.to_numpy(dtype='float64')-y
            df=pd.DataFrame(dict(station=f.station,square=e**2,absolute=abs(e),high=y>75))
            a=df.groupby('station')[['square','absolute']].mean();h=df.loc[df.high].groupby('station').square.mean()
            macro.append(dict(kind=method,split=split,stations=len(a),stations_with_high=len(h),mean_station_RMSE=float(np.sqrt(a.square).mean()),
                              mean_station_MAE=float(a.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(h).mean())))
            month=pd.DatetimeIndex(f.target_date).month
            for label,mask in [('winter',month.isin([12,1,2])),('spring',month.isin([3,4,5])),('summer',month.isin([6,7,8])),('autumn',month.isin([9,10,11]))]:
                seasonal.append(dict(kind=method,split=split,season=label,**metric(y[mask],f.prediction.to_numpy()[mask])))
        for a,b in pairs:
            for row in paired_blocks(frames[(a,'ensemble',split)],frames[(b,'ensemble',split)]):intervals.append(dict(split=split,comparison=a+' - '+b,**row))
            for seed in SEEDS:
                am=score(y,frames[(a,seed,split)].prediction);bm=score(y,frames[(b,seed,split)].prediction)
                effects.append(dict(split=split,comparison=a+' - '+b,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
        fig,ax=plt.subplots(figsize=(9,5))
        for method in methods:
            m=score(y,frames[(method,'ensemble',split)].prediction);ax.scatter(m['RMSE'],m['RMSE_high'],label=method)
        ax.set(xlabel='Overall RMSE',ylabel='Target >75 RMSE',title=split+' fixed comparisons');ax.grid(alpha=.2)
        ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8);fig.tight_layout()
        for extension in ['png','pdf','svg']:fig.savefig(output/f'{split}_tradeoff.{extension}',dpi=220)
        plt.close(fig)
    tables=dict(paired_intervals=pd.DataFrame(intervals),per_seed_effects=pd.DataFrame(effects),alarm_metrics=pd.DataFrame(alarms),
                stage_metrics=pd.DataFrame(stage_rows),station_macro_metrics=pd.DataFrame(macro),season_metrics=pd.DataFrame(seasonal))
    for name,table in tables.items():table.to_csv(output/f'{name}.csv',index=False)
    for split in splits:
        ci=tables['paired_intervals'].loc[lambda f:f.split.eq(split)&f.block_days.eq(14)]
        labels=[a+' - '+b for a,b in pairs]
        fig,axes=plt.subplots(1,2,figsize=(12,max(4,.38*len(labels)+1.5)),sharey=True)
        for ax,group in zip(axes,['overall','high']):
            part=ci.loc[ci.group.eq(group)].set_index('comparison').loc[labels]
            positions=np.arange(len(labels));center=part.delta_RMSE.to_numpy()
            # Draw endpoints directly; percentile intervals need not enclose a point estimate.
            ax.hlines(positions,part.ci_low,part.ci_high,color='#4477aa',linewidth=1.5)
            ax.scatter(center,positions,color='#4477aa',s=20);ax.axvline(0,color='black',linewidth=.8)
            ax.set(yticks=positions,yticklabels=labels,xlabel='RMSE(left) - RMSE(right)',title=group+' / 14-day blocks')
            ax.grid(axis='x',alpha=.2)
        axes[0].invert_yaxis();fig.suptitle(split+' paired 95% intervals (unadjusted)',fontsize=11)
        fig.tight_layout()
        for extension in ['png','pdf','svg']:fig.savefig(output/f'{split}_paired_intervals.{extension}',dpi=220)
        plt.close(fig)
        a=tables['alarm_metrics'].loc[lambda f:f.split.eq(split)&f.seed.eq('ensemble')&f.threshold.eq(75)]
        fig,ax=plt.subplots(figsize=(9,5))
        for row in a.itertuples(index=False):ax.scatter(row.false_positive_rate,row.recall,s=45,label=row.kind)
        ax.set(xlabel='False-positive rate: FP / (FP + TN)',ylabel='Recall: TP / (TP + FN)',title=split+' / fixed research threshold 75')
        ax.grid(alpha=.2);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8);fig.tight_layout()
        for extension in ['png','pdf','svg']:fig.savefig(output/f'{split}_alarm_tradeoff.{extension}',dpi=220)
        plt.close(fig)
    return tables


def report_tables(metrics,tables,split):
    s=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq(split)]
    text='\n\n'+split+' 三种子集成：\n\n'+s[['kind','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
    ci=tables['paired_intervals'];ci=ci.loc[ci.split.eq(split)&ci.block_days.eq(14)]
    text+='\n\n配对日期块 14 日差值（左减右；负值为误差下降）：\n\n'+ci.round(4).to_markdown(index=False)
    for name,label in [('per_seed_effects','各随机种子差值'),('alarm_metrics','阈值告警'),('stage_metrics','污染阶段')]:
        t=tables[name];t=t.loc[t.split.eq(split)]
        if name=='alarm_metrics':t=t.loc[t.seed.eq('ensemble')]
        if name=='stage_metrics':t=t.loc[t.group.isin(['recovery','onset_above150','onset_above150_origin_last_high','onset_above150_origin_last_low'])]
        text+='\n\n'+label+'：\n\n'+t.round(4).to_markdown(index=False)
    text+='\n\n![误差权衡]('+split+'_tradeoff.png)\n'
    text+='\n\n![日期块区间]('+split+'_paired_intervals.png)\n\n![召回与误报]('+split+'_alarm_tradeoff.png)\n'
    return text
