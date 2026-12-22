"""Independent source/statistics/input and complete 74-column model replay audit."""
import json
import gc
import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import haversine_distances
from sklearn.metrics import roc_auc_score,average_precision_score
from precursor_train import OUTPUT,FEATURES,OLD,METHODS,WIDTH,PrecursorStudy
from precursor_features import regional_day,PM_FEATURES,REG_FEATURES
from national_gan import ROOT,DATA,BASE,SEEDS,fingerprint,write_json
from national_train import fit_transform,score
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_lds import fit_weights
from report_national_comparison import ensemble,paired_blocks
from night_report_common import analyse,report_tables
from night_alarm_calibration import calibration_cut,operating

PAIRS=[('PM10','BASE'),('REGION','BASE'),('BOTH','PM10'),('BOTH','REGION'),('BOTH','BASE'),
       ('BASE_W2','BASE'),('BASE_LDS','BASE_W2'),('BOTH_W2','BOTH'),('BOTH_LDS','BOTH_W2'),
       ('BOTH_W2','BASE_W2'),('BOTH_LDS','BASE_LDS')]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    for key,path in [('feature_completion_sha256',FEATURES/'completion.json'),('feature_lock_sha256',FEATURES/'protocol_lock.json'),
                     ('cohort_sha256',FEATURES/'cohort.parquet'),('air_stats_sha256',BASE/'preprocessor_air.npz')]:assert fingerprint(path)==lock[key]
    data_lock=json.loads((FEATURES/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in data_lock['sources'].items():assert fingerprint(ROOT/p)==digest
    for key,path in [('old_cohort_sha256',OLD/'cohort.parquet'),('old_pm25_hour_sha256',OLD/'hour_features.npy'),
                     ('air_sha256',DATA/'pollutant_daily.npy'),('manifest_sha256',DATA/'source_manifest.csv'),
                     ('catalog_sha256',DATA/'tensor_stations.csv'),('dates_sha256',DATA/'tensor_dates.parquet')]:assert fingerprint(path)==data_lock[key]
    meta=json.loads((FEATURES/'completion.json').read_text(encoding='utf-8'))
    for filename,key in [('pm10_features.npy','pm10_sha256'),('regional_features.npy','regional_sha256'),('neighbor_indices.npy','neighbor_sha256')]:assert fingerprint(FEATURES/filename)==meta[key]
    cohort=pd.read_parquet(FEATURES/'cohort.parquet');old=pd.read_parquet(OLD/'cohort.parquet');old.loc[old.split.eq('confirmation'),'split']='development_2024'
    pd.testing.assert_frame_equal(cohort,old)
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');pm10=np.load(FEATURES/'pm10_features.npy',mmap_mode='r')
    region=np.load(FEATURES/'regional_features.npy',mmap_mode='r');hour=np.load(OLD/'hour_features.npy',mmap_mode='r')
    neighbors=np.load(FEATURES/'neighbor_indices.npy');catalog=pd.read_csv(DATA/'tensor_stations.csv')
    valid=catalog.coordinate_valid.to_numpy(dtype=bool)&np.isfinite(catalog.lat)&np.isfinite(catalog.lon)&catalog.lat.abs().le(90)&catalog.lon.abs().le(180)
    ids=np.flatnonzero(valid);coordinates=np.deg2rad(catalog.loc[valid,['lat','lon']].to_numpy(dtype='float64'))
    distances=haversine_distances(coordinates)*6371;np.fill_diagonal(distances,np.inf)
    for i,station in enumerate(ids):
        order=np.argsort(distances[i],kind='stable');expected=ids[order[distances[i,order]<=100]][:8]
        np.testing.assert_array_equal(neighbors[station,neighbors[station]>=0],expected)
    assert (neighbors[~valid]==-1).all() and not ((neighbors==np.arange(len(catalog))[:,None])&(neighbors>=0)).any()
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date);needed=np.zeros(len(dates),bool)
    for lag in range(1,8):needed[cohort.target_date_index.to_numpy()-lag]=True
    required=np.flatnonzero(needed);assert len(required)==meta['needed_days']
    source_checks=pd.read_csv(FEATURES/'source_checks.csv');assert not source_checks.date.duplicated().any()
    np.testing.assert_array_equal(pd.to_datetime(source_checks.date),dates[required])
    manifest=pd.read_csv(DATA/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date);manifest=manifest.set_index('date')
    for row in source_checks.itertuples(index=False):
        entry=manifest.loc[pd.Timestamp(row.date)];assert entry.source==row.source and entry.sha256==row.sha256 and entry.status=='ok'
    reference_checks=[]
    for year in np.unique(dates[required].year):
        marker=json.loads((FEATURES/f'year_{year}.json').read_text(encoding='utf-8'))
        assert fingerprint(FEATURES/f'pm10_{year}.npy')==marker['sha256']
        np.testing.assert_array_equal(pm10[dates.year==year],np.load(FEATURES/f'pm10_{year}.npy',mmap_mode='r'))
        reference_checks.extend(marker['fast_vs_reference_checks'])
    # Full regional arrays on 100 fixed calendar positions are rebuilt; direct spot checks below use medians independently.
    for d in required[np.linspace(0,len(required)-1,min(100,len(required)),dtype=int)]:
        np.testing.assert_array_equal(region[d],regional_day(raw[d],hour[d],pm10[d],neighbors))
    rng=np.random.default_rng(20261010)
    for _ in range(200):
        d=int(rng.choice(required));s=int(rng.choice(ids));other=neighbors[s];other=other[other>=0]
        values=raw[d,other,0];values=values[np.isfinite(values)]
        expected=np.median(values) if len(values)>=2 else np.nan
        np.testing.assert_array_equal(region[d,s,0],np.float32(expected))
    train=cohort.loc[cohort.split.eq('train')]
    for name,tensor in [('pm10',pm10),('regional',region)]:
        values,stats=fit_transform(tensor,train);del values;gc.collect();saved=np.load(OUTPUT/f'preprocessor_{name}.npz')
        for key,value in stats.items():np.testing.assert_array_equal(value,saved[key])
    weights,_,_=fit_weights(train.label_pm25.to_numpy(dtype='float32'));np.testing.assert_array_equal(weights,np.load(OUTPUT/'training_lds_weights.npy'))
    assert fingerprint(OUTPUT/'preprocessor_air.npz')==lock['air_stats_sha256'] and fingerprint(OUTPUT/'preprocessor_hour.npz')==lock['hour_stats_sha256']
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'));assert len(selection['choices'])==24
    assert selection['status']=='frozen_before_new_development_predictions';freeze=(OUTPUT/'selection.json').stat().st_mtime
    choices={(c['method'],c['seed']):c for c in selection['choices']}
    study=PrecursorStudy();checks=[];budgets=[];frames={};records=[]
    for method in METHODS:
        study.active=method;test_ids=torch.cat([study.positions[s][:128] for s in study.positions]);x=study.inputs(test_ids)
        assert x.shape[2]==WIDTH and torch.count_nonzero(x[:,:,12:38])==0
        arm=method.split('_')[0]
        if arm not in ['PM10','BOTH']:assert torch.count_nonzero(x[:,:,50:62])==0
        if arm not in ['REGION','BOTH']:assert torch.count_nonzero(x[:,:,62:74])==0
        inactive=[38+i for i in range(12) if i not in [0,4,6,10]];assert torch.count_nonzero(x[:,:,inactive])==0
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=MatchedForecast(raw.shape[1],WIDTH).cuda();expected_init=initial_hash(model)
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf-8'));path=OUTPUT/f'{method}_{seed}.pt'
            assert info['status']=='complete' and info['initial_sha256']==expected_init and fingerprint(path)==info['checkpoint_sha256']
            choice=choices[(method,seed)];assert choice['checkpoint_sha256']==info['checkpoint_sha256'] and choice['validation']==info['validation']
            assert (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            state=torch.load(path,map_location='cuda',weights_only=True)
            assert state['input_features']==WIDTH and state['method']==method and state['seed']==seed and state['no_meteorology'] and state['no_augmentation']
            assert state['initial_sha256']==expected_init and state['epoch']==choice['best_epoch']==info['best_epoch']
            history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');best=float('inf');best_epoch=0
            for row in history.itertuples(index=False):
                if row.selection_score<best-.001:best=float(row.selection_score);best_epoch=int(row.epoch)
            assert best_epoch==state['epoch'];assert info['all_real_rows']==1992472 and info['n_extra']==0
            budgets.append(dict(kind=method,seed=seed,n_real=1992472,n_extra=0,epochs_run=len(history),best_epoch=best_epoch,
                batches_per_epoch=int(np.ceil(1992472/2048)),total_optimizer_steps=int(np.ceil(1992472/2048))*len(history),parameter_count=info['parameter_count']))
            model.load_state_dict(state['state_dict']);study.active=method
            for split in ['validation','development_test','development_2024']:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path).reset_index(drop=True);r=cohort.loc[cohort.split.eq(split)]
                assert f.station.tolist()==r.station.tolist();np.testing.assert_array_equal(f.target_date,r.target_date);np.testing.assert_array_equal(f.y,r.label_pm25)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS precursor {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    for method in METHODS:
        for split in ['validation','development_test','development_2024']:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False);pd.DataFrame(budgets).to_csv(OUTPUT/'training_budget.csv',index=False)
    means=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    tables=analyse(OUTPUT,study,frames,METHODS,['development_test','development_2024'],PAIRS,hour)
    cuts={(c['method'],c['seed'],c['nominal_validation_FPR']):c['prediction_cut'] for c in selection['validation_alarm_cuts']}
    alarm=[];rank=[]
    for method in METHODS:
        for seed in SEEDS+['ensemble']:
            val=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:assert calibration_cut(val.y,val.prediction,q)==cuts[(method,str(seed),q)]
            for split in ['development_test','development_2024']:
                f=frames[(method,seed,split)]
                rank.append(dict(kind=method,seed=str(seed),split=split,ROC_AUC=roc_auc_score(f.y>75,f.prediction),average_precision=average_precision_score(f.y>75,f.prediction)))
                for q in [.01,.02,.05]:
                    cut=cuts[(method,str(seed),q)];alarm.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,prediction_cut=cut,**operating(f.y,f.prediction,cut)))
    alarms=pd.DataFrame(alarm);alarms.to_csv(OUTPUT/'validation_cut_alarm_metrics.csv',index=False);pd.DataFrame(rank).to_csv(OUTPUT/'ranking_metrics.csv',index=False)
    interpretations=[]
    for split in ['development_test','development_2024']:
        for a,b in [('PM10','BASE'),('REGION','BASE'),('BOTH','BASE')]:
            for group in ['overall','high']:
                ci=tables['paired_intervals'];part=ci.loc[ci.split.eq(split)&ci.comparison.eq(a+' - '+b)&ci.group.eq(group)]
                seed_effect=tables['per_seed_effects'];seed_effect=seed_effect.loc[seed_effect.split.eq(split)&seed_effect.comparison.eq(a+' - '+b)]
                key='delta_RMSE' if group=='overall' else 'delta_RMSE_high';middle=part.loc[part.block_days.eq(14)].iloc[0]
                consistent=bool(part.ci_high.lt(0).all() and seed_effect[key].lt(0).all())
                interpretations.append(dict(split=split,comparison=a+' - '+b,group=group,delta_RMSE=middle.delta_RMSE,ci_low=middle.ci_low,
                    ci_high=middle.ci_high,all_block_lengths_and_seeds_support_decrease=consistent))
    interpretation=pd.DataFrame(interpretations);interpretation.to_csv(OUTPUT/'information_evidence.csv',index=False)
    audit=ROOT/'results/precursor_training_audit_v1';assert json.loads((audit/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    report='# 全国纯监测 PM10 与邻站前驱信息对照\n\n新增24预测器，全部真实1992472训练行，无扩充、无新GAN。四信息组BASE/PM10/REGION/BOTH各三种子普通MSE，BASE与BOTH另补W2/LDS各三种子。所有74输入位置、hidden48、初始化、数据队列与验证选择规则相同；气象26位置严格零，新增信息不用时以零位置控制容量。\n\n'
    report+='PM10比值严格采用同小时配对，缺测/重复冲突保留，峰值与比值>1不截断；邻站为有效坐标100km内最近最多8站，排除自身，浓度至少2个及时观测，模型只取目标日前七日。邻站不是上风向，不使用风向或未经核定的天气预报。静态坐标历史版本和公开归档可得时点仍有限制，不称提前完整24小时业务预测。\n\n'
    report+='所有24验证检查点与2022负例告警切点先冻结，才计算两个开发时期。2023和2024均此前查看，本轮仅是开发信息消融，不能将2024再次称未见确认。原样本资格沿用历史气象匹配队列，但模型数值输入完全没有气象，不概括为全部原始2030站。\n\n'
    report+='主信息证据（负值为左方法降低误差，最后列须所有三种子方向和7/14/28区间一致）：\n\n'+interpretation.round(4).to_markdown(index=False)
    for split in ['development_test','development_2024']:
        report+=report_tables(metrics,tables,split)
        q=alarms.loc[alarms.split.eq(split)&alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)]
        report+='\n\n验证负例2%标定切点（实际开发FPR未必2%，不是概率校准）：\n\n'+q[['kind','prediction_cut','recall','precision','false_positive_rate']].round(4).to_markdown(index=False)
    report+='\n\n训练期关联和原点覆盖见[诊断](../precursor_training_audit_v1/训练期前驱信号诊断.md)。观察关联不等于预测收益或因果关系；若信息收益稳定，必须将同信息强损失/真实采样/非GAN标签控制统一后再评价生成增量，不归于GAN或原创算法。保留所有未改善、代价增加、种子不一致及区间跨零结果；逐项95%区间未多重校正。还没有本信息集下的TCN、GAN或新独立时期确认。\n\n'
    report+=f'{len(source_checks)}个源日期的两种日均完整回算、{len(reference_checks)}组快解析/参考逐小时数组、100日全量邻站重算与200独立点检查、训练统计重算、同容量/初始化/零气象、24模型72组完整预测重载通过。数值见verification.json，全部图提供PNG/PDF/SVG。\n'
    (OUTPUT/'全国前驱信息对照报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,source_days=len(source_checks),fast_reference_checks=reference_checks,
        independent_neighbor_order_verified=True,regional_full_day_replays=100,independent_neighbor_point_checks=200,training_statistics_recomputed=True,
        cohort_unchanged_except_exposed_2024_split_name=True,no_meteorology_verified=True,same_initialization_per_seed=True,
        full_prediction_reload=checks,validation_only_alarm_cuts_verified=True,verifier_sha256=fingerprint(__file__),report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high','bias_high']].to_string(index=False))
    print(interpretation.to_string(index=False))


if __name__=='__main__':main()
