"""Replay fair LAST-input controls, audit compute budgets and regression/alarm tradeoffs."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_last_balancing import OUTPUT, OLD, COMPOSITION, KINDS, BalancingStudy
from national_evening_train import initial_hash
from national_gan import ROOT, DATA, BASE, SEEDS, fingerprint, write_json
from national_lds import fit_weights
from national_train import score
from national_matched_train import MatchedForecast
from national_event_composition import classify, CLASSES
from audit_pollution_events import stages, metric
from report_national_comparison import aligned, ensemble, paired_blocks

PAIRS=[('WEIGHT2','PLAIN'),('LDS','WEIGHT2'),('ALL_ROS','PLAIN'),
       ('ROW_ROS','ALL_ROS'),('EPISODE_ROS','ROW_ROS'),('EPISODE_ROS','ALL_ROS')]


def alarm_metrics(y,p,threshold):
    y=np.asarray(y)>threshold;p=np.asarray(p)>threshold
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    def ratio(a,b):return float(a/b) if b else np.nan
    return dict(threshold=threshold,n=len(y),TP=tp,FP=fp,FN=fn,TN=tn,precision=ratio(tp,tp+fp),
        recall=ratio(tp,tp+fn),F1=ratio(2*tp,2*tp+fp+fn),false_positive_rate=ratio(fp,fp+tn),
        false_alarm_fraction_among_predictions=ratio(fp,tp+fp))


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['source_hashes'].items():assert fingerprint(ROOT/p)==digest
    assert fingerprint(BASE/'cohort.parquet')==lock['cohort_sha256']
    assert fingerprint(OLD/'protocol_lock.json')==lock['old_protocol_sha256']
    assert fingerprint(OUTPUT/'preprocessor_hour.npz')==lock['hour_stats_sha256']
    assert fingerprint(ROOT/'data/national_evening_v1/hour_features.npy')==lock['feature_sha256']
    assert fingerprint(COMPOSITION/'protocol_lock.json')==lock['composition_protocol_sha256']
    inv_path=ROOT/'results/national_event_sampling_v1/high_candidate_inventory.parquet'
    assert fingerprint(inv_path)==lock['inventory_sha256']
    oldlock=json.loads((OLD/'protocol_lock.json').read_text(encoding='utf-8'))
    for name,key in [('preprocessor_air.npz','air_stats_sha256'),('preprocessor_weather.npz','met_stats_sha256')]:
        assert fingerprint(BASE/name)==oldlock[key]
    base_config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    for name in ['pollutant_daily.npy','weather_daily_provisional.npy','tensor_dates.parquet','tensor_stations.csv','station_to_weather_grid.npy']:
        assert fingerprint(DATA/name)==base_config['data_sha256'][name]
    provenance=json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf-8'))
    for r in provenance:
        assert fingerprint(ROOT/r['source'])==r['sha256'] and fingerprint(OUTPUT/r['filename'])==r['sha256']
    study=BalancingStudy(OUTPUT)
    train=study.positions['train'].cpu().numpy();weights,table,kernel=fit_weights(study.labels[train])
    np.testing.assert_array_equal(weights,np.load(OUTPUT/'training_lds_weights.npy'))
    np.testing.assert_array_equal(kernel,np.load(OUTPUT/'lds_kernel.npy'))
    assert np.isclose(weights.mean(dtype='float64'),1) and weights.min()>=.25 and weights.max()<=5
    summary=pd.read_csv(OUTPUT/'anchor_summary.csv')
    inv=pd.read_parquet(inv_path);inv['stratum']=classify(inv);lookup=inv.set_index('cohort_index')
    anchor_checks=[]
    for seed in SEEDS:
        quotas={}
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            anchor=np.load(OUTPUT/f'{kind}_anchors_{seed}.npy')
            assert study.index.iloc[anchor].split.eq('train').all()
            expected=np.random.default_rng(seed).choice(train,int(np.ceil(.10*len(train))),replace=True) if kind=='ALL_ROS' else np.load(
                COMPOSITION/('ROW_CEPISODE' if kind=='ROW_ROS' else 'EPISODE_CEPISODE')/f'anchors_{seed}.npy')
            np.testing.assert_array_equal(anchor,expected)
            row=summary.loc[summary.kind.eq(kind)&summary.seed.eq(seed)].iloc[0]
            assert row.anchors_sha256==fingerprint(OUTPUT/f'{kind}_anchors_{seed}.npy')
            assert len(anchor)==row.n_extra==199248
            if kind!='ALL_ROS':
                counts=lookup.loc[anchor].stratum.value_counts().reindex(CLASSES,fill_value=0)
                for c in CLASSES:assert int(counts[c])==int(row[c])
                quotas[kind]=counts.to_numpy()
            anchor_checks.append(dict(kind=kind,seed=seed,n=len(anchor),high_rows=int(study.labels[anchor].__gt__(75).sum())))
        np.testing.assert_array_equal(quotas['ROW_ROS'],quotas['EPISODE_ROS'])
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert selection['status']=='frozen_before_new_development_predictions'
    choices={(x['kind'],x['seed']):x for x in selection['choices']}
    methods=['PLAIN']+KINDS;records=[];checks=[];budgets=[];frames={};init_checks=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(study.raw.shape[1],50).cuda();expected_init=initial_hash(model)
        for kind in methods:
            info=json.loads((OUTPUT/f'{kind}_{seed}.json').read_text(encoding='utf-8'))
            assert info['status']=='complete' and info['initial_sha256']==expected_init
            assert fingerprint(OUTPUT/f'{kind}_{seed}.pt')==info['checkpoint_sha256']
            state=torch.load(OUTPUT/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True)
            assert state['input_features']==50 and state['seed']==seed and state['initial_sha256']==expected_init
            assert state['epoch']==info['best_epoch']
            if kind=='PLAIN':assert state['arm']=='LAST'
            else:assert state['kind']==kind and choices[(kind,seed)]['best_epoch']==info['best_epoch']
            history=pd.read_csv(OUTPUT/f'{kind}_{seed}_history.csv');best=float('inf');best_epoch=0
            for h in history.itertuples(index=False):
                if h.selection_score<best-.001:best=float(h.selection_score);best_epoch=int(h.epoch)
            assert best_epoch==info['best_epoch']
            extra=int(info.get('n_extra',0));n_real=int(info.get('all_real_rows',len(train)))
            batches=int(np.ceil((n_real+extra)/2048))
            budgets.append(dict(kind=kind,seed=seed,all_real_rows=n_real,n_extra=extra,batches_per_epoch=batches,
                epochs_run=len(history),best_epoch=best_epoch,total_optimizer_steps=batches*len(history),
                retained_optimizer_steps=batches*best_epoch,reused=kind=='PLAIN'))
            model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test']:
                f=pd.read_parquet(OUTPUT/f'{kind}_{seed}_{split}.parquet').reset_index(drop=True)
                reference=pd.read_parquet(OLD/f'LAST_{seed}_{split}.parquet').reset_index(drop=True);aligned(reference,f)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                calculated=score(f.y,f.prediction)
                if split=='validation':
                    for key,value in calculated.items():np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                frames[(kind,seed,split)]=f;records.append(dict(kind=kind,seed=str(seed),split=split,**calculated))
                checks.append(dict(kind=kind,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS {kind} seed={seed}',flush=True)
        init_checks.append(dict(seed=seed,initial_sha256=expected_init,methods=methods))
        del model;torch.cuda.empty_cache()
    for kind in methods:
        for split in ['validation','development_test']:
            f=ensemble([frames[(kind,s,split)] for s in SEEDS]);frames[(kind,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{kind}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=kind,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    budgets=pd.DataFrame(budgets);budgets.to_csv(OUTPUT/'training_budget.csv',index=False)
    means=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    intervals=[];seed_effects=[]
    for a,b in PAIRS:
        for row in paired_blocks(frames[(a,'ensemble','development_test')],frames[(b,'ensemble','development_test')]):
            intervals.append(dict(comparison=a+' - '+b,**row))
        for seed in SEEDS:
            af,bf=frames[(a,seed,'development_test')],frames[(b,seed,'development_test')]
            am,bm=score(af.y,af.prediction),score(bf.y,bf.prediction)
            seed_effects.append(dict(comparison=a+' - '+b,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
    intervals=pd.DataFrame(intervals);intervals.to_csv(OUTPUT/'paired_intervals.csv',index=False)
    pd.DataFrame(seed_effects).to_csv(OUTPUT/'per_seed_effects.csv',index=False)
    dev=study.index.loc[study.index.split.eq('development_test')].reset_index(drop=True)
    y=dev.label_pm25.to_numpy();previous=study.raw[dev.target_date_index.to_numpy()-1,dev.station_index.to_numpy(),0]
    hours=np.load(ROOT/'data/national_evening_v1/hour_features.npy',mmap_mode='r')
    last=hours[dev.target_date_index.to_numpy()-1,dev.station_index.to_numpy(),0];assert np.isfinite(last).all()
    stage=stages(y,previous);jump=json.loads((ROOT/'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    masks={g:stage==g for g in ['onset','persistent_high','ordinary','recovery']}
    masks.update(onset_above150=(stage=='onset')&(y>150),all_above150=y>150,
        rapid_rise_high=(y>75)&(y-previous>jump),
        onset_above150_origin_last_high=(stage=='onset')&(y>150)&(last>75),
        onset_above150_origin_last_low=(stage=='onset')&(y>150)&(last<=75))
    stage_rows=[];alarms=[];macro=[]
    for kind in methods:
        f=frames[(kind,'ensemble','development_test')]
        for group,mask in masks.items():stage_rows.append(dict(kind=kind,group=group,**metric(y[mask],f.prediction.to_numpy()[mask])))
        for threshold in [75,150]:
            alarms.append(dict(kind=kind,seed='ensemble',**alarm_metrics(y,f.prediction,threshold)))
            for seed in SEEDS:
                single=frames[(kind,seed,'development_test')]
                alarms.append(dict(kind=kind,seed=str(seed),**alarm_metrics(single.y,single.prediction,threshold)))
        e=f.prediction.to_numpy(dtype='float64')-y
        df=pd.DataFrame(dict(station=f.station,square=e**2,absolute=abs(e),high=y>75))
        allstations=df.groupby('station')[['square','absolute']].mean();high=df.loc[df.high].groupby('station').square.mean()
        macro.append(dict(kind=kind,stations=len(allstations),stations_with_high=len(high),mean_station_RMSE=float(np.sqrt(allstations.square).mean()),
            mean_station_MAE=float(allstations.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(high).mean())))
    stage_table=pd.DataFrame(stage_rows);stage_table.to_csv(OUTPUT/'stage_metrics.csv',index=False)
    alarms=pd.DataFrame(alarms);alarms.to_csv(OUTPUT/'alarm_metrics.csv',index=False)
    macro=pd.DataFrame(macro);macro.to_csv(OUTPUT/'station_macro_metrics.csv',index=False)
    summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('development_test')]
    fig,ax=plt.subplots(figsize=(8,5))
    for r in summary.itertuples(index=False):ax.scatter(r.RMSE,r.RMSE_high,s=60,label=r.kind)
    ax.set(xlabel='Overall RMSE',ylabel='Target >75 RMSE',title='2023 development: LAST-input balancing controls')
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT/'same_information_tradeoff.png',dpi=180);plt.close(fig)
    interpretations=[]
    for r in intervals.loc[intervals.block_days.eq(14)].itertuples(index=False):
        group='整体' if r.group=='overall' else '>75子集'
        label='区间支持下降' if r.ci_high<0 else ('区间支持上升' if r.ci_low>0 else '区间跨零')
        interpretations.append(f'{r.comparison}，{group}差{r.delta_RMSE:+.4f}，95%区间[{r.ci_low:+.4f}, {r.ci_high:+.4f}]，{label}。')
    report='# 全国末次小时信息下的公平平衡对照\n\n'
    report+='新增十五次预测器拟合，逐字节复用三个PLAIN模型。所有方法同LAST信息、50列模型尺寸、初始化、原日均残差基准、全部真实训练行和检查点选择规则。WEIGHT2/LDS只改训练损失；ALL/ROW/EPISODE三组都额外199,248行且每epoch同更新次数，ROW/EPISODE四类组成精确一致。无新GAN，本轮收益不作为原创算法结论。\n\n'
    report+='\n\n'.join(interpretations)+'\n\n三种子开发集集成：\n\n'+summary[['kind','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
    report+='\n\n![同信息误差权衡](same_information_tradeoff.png)\n\n三个种子的差值：\n\n'+pd.DataFrame(seed_effects).round(4).to_markdown(index=False)
    report+='\n\n高值阈值告警诊断（集成点估计；单种子详见CSV，研究阈值不是业务或法定重污染分类）：\n\n'+alarms.loc[alarms.seed.eq('ensemble')].round(4).to_markdown(index=False)
    report+='\n\n恢复与极端起涨（子组点估计；原点末次高/低仅用于事后诊断）：\n\n'+stage_table.loc[stage_table.group.isin(['recovery','onset_above150','onset_above150_origin_last_high','onset_above150_origin_last_low'])].round(4).to_markdown(index=False)
    report+='\n\n每站点等权：\n\n'+macro.round(4).to_markdown(index=False)
    report+='\n\n实际训练预算：\n\n'+budgets.to_markdown(index=False)
    report+='\n\n同长度的组在每epoch使用相同排列；三种重复组每epoch更新次数相同，但早停和验证保留轮次可能不同，不能称为全程严格相同算力。PLAIN/WEIGHT2/LDS的每epoch预算相同；重复与加权跨组还包含新增更新效应。ALL_ROS是检验这一效应的控制，ROW/EPISODE是同类别组成的单位策略控制。每种子初始化指纹与既有PLAIN完全相同。\n\n'
    report+='全部新增2023预测在十五次拟合及2022检查点选择写盘后计算；PLAIN及2023已用于开发，本轮不是盲测。日期块7/14/28日保留同日所有站点，逐项95%未作多重比较校正。高值误差下降可能同时增加误报和恢复误差，所以回归与告警指标并列保留，不只挑最佳高值数字。原点可得时间与ERA5再分析限制沿用[来源说明](../../reports/空气数据来源与可得时间核对.md)，不宣称提前完整24小时业务预测。\n\n'
    report+='LDS为引用方法的本地适配，[Yang等ICML2021](https://proceedings.mlr.press/v139/yang21m.html)；参数沿用原基线，无FDS。标签密度权重只从训练拟合，真实采样锚点也只来自训练。后续若做GAN/OOF，须统一LAST输入与当前强对照，并重新按过去拟合小时信息的OOF残差。\n\n'
    report+='权重/锚点复算、22个来源文件指纹（含6组复用锚点）、三个种子初始化和18个模型36组完整预测重载通过，细节见verification.json。\n'
    (OUTPUT/'末次信息平衡对照报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,reuse_files_checked=len(provenance),
        lds_weights_recomputed=True,anchor_checks=anchor_checks,initialization_checks=init_checks,
        full_prediction_reload=checks,metric_rows=len(metrics),verifier_sha256=fingerprint(__file__)))
    print(summary[['kind','RMSE','RMSE_high','bias_high']].to_string(index=False))
    print(intervals.loc[intervals.block_days.eq(14)].to_string(index=False))


if __name__=='__main__':main()
