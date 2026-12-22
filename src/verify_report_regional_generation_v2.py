"""Rebuild pure-monitor clustering, label controls and every forecast prediction."""
import gc
import json
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AffinityPropagation
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
from regional_generation_v2 import OUTPUT,PRECURSOR,PRIMARY,OOF,BALANCE,FEATURES,METHODS,NEW_METHODS,SEEDS,WIDTH,RegionalStudy,support_bounds,gate_labels
from national_gan import ROOT,fingerprint,write_json
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_train import score
from night_label_donor import donor_ids
from night_alarm_calibration import calibration_cut,operating
from report_national_comparison import ensemble
from night_report_common import analyse,report_tables

PAIRS=[('REGION_W2','REGION'),('REGION_LDS','REGION_W2')]+[
    (a+'_'+loss,b+'_'+loss) for loss in ['MSE','W2'] for a,b in [('GAN','EP'),('GAN','DONOR'),('DONOR','EP')]]+[
    ('EP_MSE','REGION'),('EP_W2','REGION_W2'),('GAN_GATE_MSE','GAN_MSE'),('DONOR_GATE_MSE','DONOR_MSE'),
    ('GAN_GATE_MSE','DONOR_GATE_MSE'),('GAN_GATE_MSE','EP_MSE')]


def main():
    done=json.loads((OUTPUT/'completion.json').read_text());assert done['new_forecasters']==30 and done['new_generators']==3
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text())
    for path,digest in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/path)==digest
    reused=json.loads((OUTPUT/'reuse_provenance.json').read_text())
    for row in reused:assert fingerprint(ROOT/row['source'])==fingerprint(OUTPUT/row['destination'])==row['sha256']
    study=RegionalStudy();study.prepare_pool();pool=study.pool;raw_ids=pool.cohort_index.to_numpy();rows=study.index.iloc[raw_ids]
    previous=study.raw[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]
    np.testing.assert_array_equal(pool.category.to_numpy()<2,previous<=75)
    np.testing.assert_array_equal(pool.category.to_numpy()%2==1,study.labels[raw_ids]>150)
    old=pd.read_parquet(PRIMARY/'cache/high_context.parquet').drop(columns='cluster')
    pd.testing.assert_frame_equal(pool.drop(columns='cluster'),old)
    assert pool.diagnostic.sum()==2048 and study.index.iloc[raw_ids].split.eq('train').all()
    # Refit AP on the independently replayed representative inputs. The old weather AP is never loaded.
    ap=np.load(study.cache/'cluster_parameters.npz');meta=json.loads((study.cache/'cluster_metadata.json').read_text())
    desc=study.descriptors(torch.tensor(ap['representative'],device='cuda')).cpu().numpy().astype('float64')
    scaler=StandardScaler().fit(desc)
    np.testing.assert_array_equal(scaler.mean_,ap['mean']);np.testing.assert_array_equal(scaler.scale_,ap['std'])
    fitted=AffinityPropagation(damping=meta['damping'],max_iter=500 if meta['damping']==.9 else 1000,convergence_iter=30,random_state=42).fit(scaler.transform(desc))
    np.testing.assert_array_equal(fitted.cluster_centers_,ap['centers'])
    np.testing.assert_array_equal(ap['representative'][fitted.cluster_centers_indices_],ap['exemplars'])
    assert meta['no_meteorology'] and meta['clusters']==len(ap['centers'])
    checked=torch.cat([study.positions[s][:256] for s in study.positions]);x=study.inputs(checked)
    assert x.shape[2]==74 and torch.count_nonzero(x[:,:,12:38])==0 and torch.count_nonzero(x[:,:,50:62])==0
    assert torch.count_nonzero(x[:,:,[38+i for i in range(12) if i not in [0,4,6,10]]])==0
    torch.testing.assert_close(study.high_x[:512],study.inputs(study.high_ids[:512]),rtol=0,atol=0)
    assert json.loads((OOF/'verification.json').read_text())['no_numeric_meteorology']
    support=pd.read_parquet(OOF/'MSE_main_train_support.parquet');available=support.prediction.notna()
    assert (support.loc[available,'fold_year'].to_numpy()==pd.DatetimeIndex(support.loc[available,'target_date']).year).all()
    for r in json.loads((OOF/'verification.json').read_text())['past_only_fold_checks']:
        assert pd.Timestamp(r['fit_last_date'])<pd.Timestamp(r['outer_first_date'])-pd.Timedelta(days=7)
    b=support_bounds(pool,study.index,study.raw_hour,study.teacher)
    pd.testing.assert_frame_equal(b,pd.read_csv(study.cache/'oof_support_bounds.csv'),check_exact=False,rtol=1e-12,atol=1e-12)
    label_checks=[];coverage=[];diagnostics=[]
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'anchors_{seed}.npy');np.testing.assert_array_equal(anchor,np.load(BALANCE/f'EPISODE_ROS_anchors_{seed}.npy'))
        assert len(anchor)==199248 and study.index.iloc[anchor].split.eq('train').all()
        donors,table=donor_ids(seed,pool,study.index,study.raw,study.raw_hour,anchor)
        np.testing.assert_array_equal(donors['GROUP_DONOR'],np.load(OUTPUT/f'DONOR_donor_ids_{seed}.npy'))
        np.testing.assert_array_equal(study.labels[donors['GROUP_DONOR']],np.load(OUTPUT/f'DONOR_synthetic_y_{seed}.npy'))
        pd.testing.assert_frame_equal(table,pd.read_csv(OUTPUT/f'donor_group_support_{seed}.csv'),check_exact=False,rtol=1e-12,atol=1e-12)
        ginfo=json.loads((OUTPUT/f'GAN_generator_{seed}.json').read_text());assert ginfo['epochs']==60
        assert fingerprint(OUTPUT/f'GAN_generator_{seed}.pt')==ginfo['checkpoint_sha256']
        state=torch.load(OUTPUT/f'GAN_generator_{seed}.pt',map_location='cpu',weights_only=True)
        assert state['config']==study.config and state['input_features']==WIDTH
        hist=pd.read_csv(OUTPUT/f'GAN_history_{seed}.csv');np.testing.assert_array_equal(hist.epoch,range(1,61));assert np.isfinite(hist[['D','G','day']]).all().all()
        replay_anchor,label=study.generation(seed);np.testing.assert_array_equal(replay_anchor,anchor)
        np.testing.assert_array_equal(label,np.load(OUTPUT/f'GAN_synthetic_y_{seed}.npy'))
        diag_ids,diag=study.generation(seed,True);np.testing.assert_array_equal(diag,np.load(OUTPUT/f'GAN_diagnostic_y_{seed}.npy'))
        rec=study.index.iloc[anchor];category=pool.set_index('cohort_index').loc[anchor].category.to_numpy()
        last_high=study.raw_hour[rec.target_date_index.to_numpy()-1,rec.station_index.to_numpy(),0]>75
        for kind in ['DONOR','GAN']:
            candidate=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy');assert np.isfinite(candidate).all() and (candidate>75).all()
            np.testing.assert_array_equal(candidate>150,category%2==1)
            gated,reason=gate_labels(candidate,study.labels[anchor],study.teacher[anchor],category,last_high,b)
            np.testing.assert_array_equal(gated,np.load(OUTPUT/f'{kind}_GATE_synthetic_y_{seed}.npy'))
            np.testing.assert_array_equal(reason,np.load(OUTPUT/f'{kind}_GATE_reason_{seed}.npy'))
            np.testing.assert_array_equal(gated[reason!=2],study.labels[anchor][reason!=2])
            np.testing.assert_array_equal(gated[reason==2],candidate[reason==2])
            np.testing.assert_array_equal(gated>150,category%2==1)
            label_checks.append(dict(seed=seed,kind=kind,n=len(anchor),exact_replay=True,train_only=True,category_support=True))
            for c in range(4):
                m=category==c;coverage.append(dict(seed=seed,kind=kind,category=c,n=int(m.sum()),missing=int((m&(reason==0)).sum()),
                    rejected=int((m&(reason==1)).sum()),accepted=int((m&(reason==2)).sum())))
        truth=study.labels[diag_ids]
        for c in range(4):
            m=pool.set_index('cohort_index').loc[diag_ids].category.to_numpy()==c
            for name,values in [('real',truth[m]),('GAN',diag[m])]:
                diagnostics.append(dict(seed=seed,category=c,kind=name,n=len(values),mean=float(values.mean()),std=float(values.std()),q90=float(np.quantile(values,.9)),q99=float(np.quantile(values,.99))))
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUTPUT/'gate_coverage.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT/'training_generator_diagnostics.csv',index=False)
    del study.high_x;gc.collect();torch.cuda.empty_cache()
    selected=json.loads((OUTPUT/'selection.json').read_text());assert len(selected['choices'])==33
    assert selected['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json') and selected['status']=='frozen_before_new_development_predictions'
    freeze=(OUTPUT/'selection.json').stat().st_mtime;choices={(r['method'],r['seed']):r for r in selected['choices']}
    frames={};records=[];checks=[];budgets=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=MatchedForecast(study.raw.shape[1],WIDTH).cuda();init=initial_hash(model)
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choice=choices[(method,seed)]
            assert info['status']=='complete' and info['initial_sha256']==init and info['all_real_rows']==1992472
            path=OUTPUT/f'{method}_{seed}.pt';assert fingerprint(path)==info['checkpoint_sha256']==choice['checkpoint_sha256']
            assert choice['validation']==info['validation'] and (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            extra=0 if method.startswith('REGION') else 199248;assert info['n_extra']==extra
            state=torch.load(path,map_location='cuda',weights_only=True);assert state['input_features']==WIDTH and state['no_meteorology'] and state['seed']==seed
            assert state['initial_sha256']==init and state['epoch']==choice['best_epoch']==info['best_epoch']
            if method!='REGION':assert state['information']=='REGION' and state['n_extra']==extra and state['method']==method
            hist=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');best=float('inf');epoch=0
            for r in hist.itertuples(index=False):
                if r.selection_score<best-.001:best=r.selection_score;epoch=int(r.epoch)
            assert epoch==state['epoch'] and len(hist)==info['epochs_run']
            budget=int(np.ceil((1992472+extra)/2048));budgets.append(dict(kind=method,seed=seed,reused=method=='REGION',n_real=1992472,n_extra=extra,
                epochs_run=len(hist),best_epoch=epoch,batches_per_epoch=budget,total_optimizer_steps=budget*len(hist),parameter_count=info['parameter_count']))
            model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test','development_2024']:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path).reset_index(drop=True);cohort=study.index.loc[study.index.split.eq(split)]
                np.testing.assert_array_equal(f.station,cohort.station);np.testing.assert_array_equal(f.target_date,cohort.target_date);np.testing.assert_array_equal(f.y,cohort.label_pm25)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS regional {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    for method in METHODS:
        for split in ['validation','development_test','development_2024']:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False);records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False);pd.DataFrame(budgets).to_csv(OUTPUT/'training_budget.csv',index=False)
    means=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    tables=analyse(OUTPUT,study,frames,METHODS,['development_test','development_2024'],PAIRS,study.raw_hour)
    cuts={(c['method'],c['seed'],c['nominal_validation_FPR']):c['prediction_cut'] for c in selected['validation_alarm_cuts']}
    alarms=[];rank=[]
    for method in METHODS:
        for seed in SEEDS+['ensemble']:
            f=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:assert calibration_cut(f.y,f.prediction,q)==cuts[(method,str(seed),q)]
            for split in ['development_test','development_2024']:
                f=frames[(method,seed,split)];rank.append(dict(kind=method,seed=str(seed),split=split,ROC_AUC=roc_auc_score(f.y>75,f.prediction),average_precision=average_precision_score(f.y>75,f.prediction)))
                for q in [.01,.02,.05]:
                    cut=cuts[(method,str(seed),q)];alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,prediction_cut=cut,**operating(f.y,f.prediction,cut)))
    alarms=pd.DataFrame(alarms);alarms.to_csv(OUTPUT/'validation_cut_alarm_metrics.csv',index=False);pd.DataFrame(rank).to_csv(OUTPUT/'ranking_metrics.csv',index=False)
    evidence=[]
    for split in ['development_test','development_2024']:
        for a,b in PAIRS:
            for group,key in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
                ci=tables['paired_intervals'].loc[lambda f:f.split.eq(split)&f.comparison.eq(a+' - '+b)&f.group.eq(group)]
                effects=tables['per_seed_effects'].loc[lambda f:f.split.eq(split)&f.comparison.eq(a+' - '+b)]
                middle=ci.loc[ci.block_days.eq(14)].iloc[0]
                evidence.append(dict(split=split,comparison=a+' - '+b,group=group,delta_RMSE=middle.delta_RMSE,ci_low=middle.ci_low,ci_high=middle.ci_high,
                    all_seeds_and_blocks_support_decrease=bool(ci.ci_high.lt(0).all() and effects[key].lt(0).all())))
    evidence=pd.DataFrame(evidence);evidence.to_csv(OUTPUT/'mechanism_evidence.csv',index=False)
    report='# 全国同邻站信息的生成与OOF支持筛选对照\n\n新增30预测器、3组生成器/判别器，复用3个REGION基线，33模型99组全量预测重载。所有预测器同74位置、同初始化，六污染物日均/末次小时/固定邻站信息；气象和自身新增PM10位置为零。信息采用此前2022普通MSE验证评分选择REGION，不据2023/2024选择。真实训练1992472行全部保留，扩充组每轮共享199248同锚点额外行。实际早停轮数与总步数另列，不称总预算完全相同。\n\n'
    report+='新纯监测AP85簇（实际簇数见下方），1024训练代表拟合后全高值最近中心归属；不复用含气象簇。生成只改变标签/日均增量，七日真实历史固定；四类未来信息只在训练扩充使用。GAN60轮×128步，HDAY分布约束0.1，不加入HPULSE或物理项。普通MSE/W2各有真实EP与非GAN供体强对照；无扩充另补W2/LDS背景。没有LDS扩充/TCN或未见地区结果。\n\n'
    report=report.replace('AP85簇（实际簇数见下方）',f'AP{meta["clusters"]}簇')
    report+='OOF支持使用重新拟合核验的纯监测LAST-MSE六折教师，气象输入严格零，缺少本轮邻站信息，可能误拒新信息。原含气象教师未复用；regional_generation_v1在下游训练前停止，旧源和检查点保留。类别/原点末次状态组的训练外折残差1%/99%分位向父类收缩；缺失支持或候选越界时回退接收真实标签，不删行、不削峰、不重新抽样。筛选同时用于供体与GAN，不能把回退真实标签的作用仅归于生成器。不是conformal覆盖保证，也不是概率校准。\n\n'
    report+='2023/2024均是此前已查看开发时期；全部33个2022检查点和告警切点冻结后计算。2025原始文件未用作训练、调参或误差评估。所有逐项95%区间未多重校正，种子/块长度不稳定和代价必须保留。\n\n'
    report+='筛选覆盖（所有三种子额外锚点统计，重复锚点按次数计）：\n\n'+coverage.groupby('kind')[['n','missing','rejected','accepted']].sum().to_markdown()
    for split in ['development_test','development_2024']:
        report+=report_tables(metrics,tables,split)
        q=alarms.loc[alarms.split.eq(split)&alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)]
        report+='\n\n2022负类2%目标冻结切点（实际开发FPR未必相同）：\n\n'+q[['kind','prediction_cut','recall','false_positive_rate','precision']].round(4).to_markdown(index=False)
    report+='\n\n生成诊断来自训练期2048固定行，不能当独立预测评估；诊断/全部候选标签、供体和筛选数组均精确重放。旧基线源与副本指纹、AP重拟合、类别支撑/过去教师缺失、预测器初始化/零输入/全量重载通过。源3401日提取质量继承已核验前驱信息批次；本批并未重新解析所有原始文件。\n\n'
    report+='创新边界：组合借鉴条件GAN、分组矩约束、训练外折支持和真实回退，不能保证独创。近期[CRDA 2026](https://proceedings.mlr.press/v306/mohebbi26a.html)已研究残差不变性与特征扰动回归增强；本批保持历史固定，但未完成逐式对比或CRDA复现，不宣称优于该方法。LDS背景来自[Yang等2021](https://proceedings.mlr.press/v139/yang21m.html)。筛选为启发式，需后续教师信息消融及整个方法冻结后的新时期确认。\n'
    (OUTPUT/'全国同邻站生成支持实验报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,pure_monitor_AP_refit=True,clusters=meta['clusters'],same_initialization=True,
        no_meteorology=True,own_added_pm10_disabled=True,past_OOF_chronology=True,label_replays=label_checks,full_prediction_reload=checks,
        reused_files=reused,validation_alarm_cuts_verified=True,verifier_sha256=fingerprint(__file__),report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high']].to_string(index=False))
    print(coverage.groupby('kind')[['n','missing','rejected','accepted']].sum().to_string())


if __name__=='__main__':main()
