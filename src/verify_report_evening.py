"""Source-recover hourly features, refit past-only stats and replay equal-width models."""
import json
import gc
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_evening_train import OUTPUT, ARMS, EveningStudy, initial_hash
from national_evening_features import OUTPUT as HOUR_DATA, FEATURES, extract_frame
from national_preprocess import SOURCE, parse_source
from national_gan import ROOT, DATA, BASE, SEEDS, fingerprint, write_json
from national_train import fit_transform, gather, score
from national_matched_train import MatchedForecast
from report_national_comparison import ensemble, aligned, paired_blocks
from audit_pollution_events import stages, metric


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['source_hashes'].items():assert fingerprint(ROOT/p)==digest
    for name,key in [('cohort.parquet','cohort_sha256'),('preprocessor_air.npz','air_stats_sha256'),('preprocessor_weather.npz','met_stats_sha256')]:
        assert fingerprint(BASE/name)==lock[key]
    assert fingerprint(HOUR_DATA/'protocol_lock.json')==lock['hour_data_lock_sha256']
    assert fingerprint(HOUR_DATA/'hour_features.npy')==lock['feature_sha256']
    data_lock=json.loads((HOUR_DATA/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in data_lock['sources'].items():assert fingerprint(ROOT/p)==digest
    for name,key in [('source_manifest.csv','manifest_sha256'),('tensor_dates.parquet','dates_sha256'),
        ('tensor_stations.csv','stations_sha256'),('pollutant_daily.npy','daily_tensor_sha256')]:assert fingerprint(DATA/name)==data_lock[key]
    base_config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    assert fingerprint(DATA/'weather_daily_provisional.npy')==base_config['data_sha256']['weather_daily_provisional.npy']
    tensor=np.load(HOUR_DATA/'hour_features.npy',mmap_mode='r')
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    catalog=pd.read_csv(DATA/'tensor_stations.csv');codes=pd.Index(catalog.station)
    sources=pd.read_csv(HOUR_DATA/'source_manifest.csv');sources['date']=pd.to_datetime(sources.date)
    source_index=sources.set_index('date')
    # Every processed source is unchanged; no need to parse all columns a second time.
    for r in sources.itertuples(index=False):assert fingerprint(SOURCE/r.source)==r.sha256
    index=pd.read_parquet(BASE/'cohort.parquet')
    rng=np.random.default_rng(2026);probes=[]
    for split in ['train','validation','development_test']:
        ids=np.flatnonzero(index.split.eq(split));picked=rng.choice(ids,80,replace=False)
        for i in picked:
            row=index.iloc[i];lag=int(rng.integers(1,8))
            probes.append((int(row.target_date_index)-lag,int(row.station_index),pd.Timestamp(row.target_date),split))
    direct_checks=[]
    for day,station,target,split in probes:
        date=dates[day];entry=source_index.loc[date]
        # Unfiltered source parser is independent of the extraction's PM-only optimization.
        frame,station_codes,qc=parse_source((SOURCE/entry.source).read_bytes())
        values,daily,count,flags=extract_frame(frame,station_codes,date)
        j=station_codes.index(codes[station])
        np.testing.assert_array_equal(values[j],tensor[day,station])
        np.testing.assert_equal(daily[j],raw[day,station,0])
        assert date+pd.Timedelta(hours=23)<target
        direct_checks.append(dict(date=str(date.date()),station=codes[station],target_date=str(target.date()),split=split,exact_match=True))
    normalized,stats=fit_transform(tensor,index.loc[index.split.eq('train')]);del normalized;gc.collect()
    saved=np.load(OUTPUT/'preprocessor_hour.npz')
    for key,value in stats.items():np.testing.assert_array_equal(saved[key],value)
    study=EveningStudy(OUTPUT)
    probe_ids=torch.tensor(rng.choice(len(index),1000,replace=False),device='cuda')
    old=super(EveningStudy,study).inputs(probe_ids)
    hourly=gather(study.hour,study.days[probe_ids],study.stations[probe_ids])
    for arm in ARMS:
        study.active_arm=arm;x=study.inputs(probe_ids)
        assert x.shape==(1000,7,50) and torch.equal(x[:,:,:38],old)
        expected=hourly*study.masks[arm]
        assert torch.equal(x[:,:,38:],expected)
    torch.set_num_threads(4)
    records=[];frames={};reload_checks=[];initial_checks=[]
    choices=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert choices['status']=='frozen_before_learned_development_predictions'
    chosen={(x['arm'],x['seed']):x for x in choices['choices']}
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(study.raw.shape[1],50).cuda();expected_init=initial_hash(model)
        for arm in ARMS:
            study.active_arm=arm
            info=json.loads((OUTPUT/f'{arm}_{seed}.json').read_text(encoding='utf-8'))
            assert info['status']=='complete' and info['initial_sha256']==expected_init
            assert info['all_real_rows']==len(study.positions['train'])
            assert fingerprint(OUTPUT/f'{arm}_{seed}.pt')==info['checkpoint_sha256']
            state=torch.load(OUTPUT/f'{arm}_{seed}.pt',map_location='cuda',weights_only=True)
            assert state['input_features']==50 and state['seed']==seed and state['arm']==arm
            assert state['initial_sha256']==expected_init and state['epoch']==info['best_epoch']==chosen[(arm,seed)]['best_epoch']
            history=pd.read_csv(OUTPUT/f'{arm}_{seed}_history.csv')
            best=float('inf');best_epoch=0
            for r in history.itertuples(index=False):
                if r.selection_score<best-.001:best=float(r.selection_score);best_epoch=int(r.epoch)
            assert best_epoch==info['best_epoch'];np.testing.assert_allclose(best,info['validation']['selection_score'],rtol=1e-6)
            model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test']:
                f=pd.read_parquet(OUTPUT/f'{arm}_{seed}_{split}.parquet').reset_index(drop=True)
                reference=pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True);aligned(f,reference)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                calculated=score(f.y,f.prediction)
                if split=='validation':
                    for key,value in calculated.items():np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                frames[(arm,seed,split)]=f;records.append(dict(method=arm,seed=str(seed),split=split,**calculated))
                reload_checks.append(dict(arm=arm,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS {arm} seed={seed}: initialization, checkpoint choice, full predictions',flush=True)
        initial_checks.append(dict(seed=seed,shared_initial_sha256=expected_init,arms=ARMS))
        del model;torch.cuda.empty_cache()
    for arm in ARMS:
        for split in ['validation','development_test']:
            f=ensemble([frames[(arm,s,split)] for s in SEEDS]);frames[(arm,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{arm}_ensemble_{split}.parquet',index=False)
            records.append(dict(method=arm,seed='ensemble',split=split,**score(f.y,f.prediction)))
    for method,column in [('LastObservedPersistence',0),('Late6Persistence',1)]:
        for split in ['validation','development_test']:
            part=index.loc[index.split.eq(split)]
            d=part.target_date_index.to_numpy()-1;s=part.station_index.to_numpy()
            expected=tensor[d,s,column]
            if column:expected=np.where(np.isfinite(expected),expected,raw[d,s,0])
            f=pd.read_parquet(OUTPUT/f'{method}_0_{split}.parquet').reset_index(drop=True)
            np.testing.assert_array_equal(f.prediction,expected);aligned(f,frames[('PAD_ZERO','ensemble',split)])
            frames[(method,'reference',split)]=f;records.append(dict(method=method,seed='reference',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    means=metrics.loc[metrics.seed.isin([str(s) for s in SEEDS])].groupby(['method','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    means.columns=['_'.join(c) for c in means.columns];means.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    intervals=[];seed_effects=[]
    for a,b in [('LAST','PAD_ZERO'),('EVENING','PAD_ZERO'),('EVENING','LAST')]:
        for row in paired_blocks(frames[(a,'ensemble','development_test')],frames[(b,'ensemble','development_test')]):
            intervals.append(dict(comparison=a+' - '+b,**row))
        for seed in SEEDS:
            am=score(frames[(a,seed,'development_test')].y,frames[(a,seed,'development_test')].prediction)
            bm=score(frames[(b,seed,'development_test')].y,frames[(b,seed,'development_test')].prediction)
            seed_effects.append(dict(comparison=a+' - '+b,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
    intervals=pd.DataFrame(intervals);intervals.to_csv(OUTPUT/'paired_intervals.csv',index=False)
    pd.DataFrame(seed_effects).to_csv(OUTPUT/'per_seed_effects.csv',index=False)
    references={
        'Old_daily_38':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_development_test_ensemble.parquet',
        'Old_weighted_38':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_weighted_development_test_ensemble.parquet',
        'LDS':ROOT/'results/national_lds_v1/LDS_ensemble_development_test.parquet',
        'Previous_increment_GAN':ROOT/'results/national_conditional_increment_v1/CGAN_DELTA_fixed10_ensemble_development_test.parquet'}
    comparison=[];evaluation_frames={}
    for arm in ARMS:
        f=frames[(arm,'ensemble','development_test')];comparison.append(dict(method=arm,**score(f.y,f.prediction)));evaluation_frames[arm]=f
    for method,path in references.items():
        f=pd.read_parquet(path).reset_index(drop=True);aligned(f,frames[('PAD_ZERO','ensemble','development_test')])
        comparison.append(dict(method=method,**score(f.y,f.prediction)));evaluation_frames[method]=f
    for method in ['LastObservedPersistence','Late6Persistence']:
        f=frames[(method,'reference','development_test')];comparison.append(dict(method=method,**score(f.y,f.prediction)));evaluation_frames[method]=f
    comparison=pd.DataFrame(comparison);comparison.to_csv(OUTPUT/'comparison_metrics.csv',index=False)
    dev=index.loc[index.split.eq('development_test')].reset_index(drop=True)
    y=dev.label_pm25.to_numpy();previous=raw[dev.target_date_index.to_numpy()-1,dev.station_index.to_numpy(),0]
    stage=stages(y,previous)
    jump=json.loads((ROOT/'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    masks={g:stage==g for g in ['onset','persistent_high','ordinary','recovery']}
    masks.update(onset_above150=(stage=='onset')&(y>150),persistent_above150=(stage=='persistent_high')&(y>150),all_above150=y>150,
        rapid_rise_high=(y>75)&(y-previous>jump))
    stage_rows=[];macro=[]
    for method,f in evaluation_frames.items():
        for group,mask in masks.items():stage_rows.append(dict(method=method,group=group,**metric(y[mask],f.prediction.to_numpy()[mask])))
        e=f.prediction.to_numpy(dtype='float64')-y
        errors=pd.DataFrame(dict(station=f.station,square=e**2,absolute=abs(e),high=y>75))
        per=errors.groupby('station')[['square','absolute']].mean();high=errors.loc[errors.high].groupby('station').square.mean()
        macro.append(dict(method=method,stations=len(per),stations_with_high=len(high),mean_station_RMSE=float(np.sqrt(per.square).mean()),
            mean_station_MAE=float(per.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(high).mean())))
    stage_table=pd.DataFrame(stage_rows);stage_table.to_csv(OUTPUT/'stage_metrics.csv',index=False)
    macro=pd.DataFrame(macro);macro.to_csv(OUTPUT/'station_macro_metrics.csv',index=False)
    fig,axes=plt.subplots(3,3,figsize=(12,8),sharex=True)
    for i,seed in enumerate(SEEDS):
        for j,arm in enumerate(ARMS):
            h=pd.read_csv(OUTPUT/f'{arm}_{seed}_history.csv');info=json.loads((OUTPUT/f'{arm}_{seed}.json').read_text(encoding='utf-8'))
            axes[i,j].plot(h.epoch,h.selection_score);axes[i,j].axvline(info['best_epoch'],color='grey',linestyle='--')
            axes[i,j].set_title(f'{arm} seed={seed}');axes[i,j].grid(alpha=.2)
            if i==2:axes[i,j].set_xlabel('Epoch')
            if j==0:axes[i,j].set_ylabel('Validation selection score')
    fig.tight_layout();fig.savefig(OUTPUT/'validation_learning_curves.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for r in comparison.itertuples(index=False):ax.scatter(r.RMSE,r.RMSE_high,label=r.method,s=55)
    ax.set(xlabel='Overall RMSE',ylabel='Target >75 RMSE',title='2023 development: observed evening information')
    ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT/'evening_information_comparison.png',dpi=180);plt.close(fig)
    report='# 全国晚间观测信息对照\n\n'
    report+='完成九个普通MSE预测器。同一全国气象匹配队列、全部真实行、50列输入尺寸、初始化和每轮顺序相同，仅启用的信息不同。PAD_ZERO额外12列全零，LAST启用末次PM2.5与观测年龄及其缺失标记，EVENING启用六个晚间字段和六个缺失标记。没有加入GAN、加权或重复采样，本轮任何收益属于真实观测信息。\n\n'
    report+='三种子集成与参考：\n\n'+comparison[['method','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
    report+='\n\n14日日期块主对照，负值表示左组更低：\n\n'+intervals.loc[intervals.block_days.eq(14)].round(4).to_markdown(index=False)
    report+='\n\n单模型种子差值：\n\n'+pd.DataFrame(seed_effects).round(4).to_markdown(index=False)
    report+='\n\n每站点等权宏平均：\n\n'+macro.round(4).to_markdown(index=False)
    report+='\n\n起涨与极值：\n\n'+stage_table.loc[stage_table.group.isin(['onset_above150','all_above150','rapid_rise_high'])].round(4).to_markdown(index=False)
    report+='\n\n![晚间信息误差对比](evening_information_comparison.png)\n\n'
    report+='旧38列模型仅是历史参考，其初始化随机数消耗不同；PAD_ZERO才是同尺寸、同初始化的信息因果对照。所有九个验证检查点选择在新增学习模型2023预测前写盘，2023已有开发历史，不能称盲测。日期块7/14/28日区间逐项95%，未作多重比较校正，不能证明未见年份/地区泛化。末次小时/晚间持续性为预先固定参考，晚间不足4小时用前日日均回退。\n\n'
    report+='小时输入仅来自每个历史日0–23时，七日祖先严格早于目标日；原点是整日记录完整可得以后。公开归档当前提示完整前日文件通常次日约02时后提供，两个公开CSV与本地逐字节匹配，详见[来源初核](../../reports/空气数据来源与可得时间核对.md)及[归档说明](https://quotsoft.net/air/)。历史逐小时发布时间尚未核验，不把这个日均任务称为提前完整24小时业务预报。ERA5为再分析且时间/单位关联provisional。缺失晚间行全部保留，中位数/均值/标准差只用唯一训练历史站点日，不跨日或未来插值、不削峰。首次使用小时信息不是本项目可保证的创新，后续生成增强需与同样小时信息的真实控制比较。\n\n'
    report+=f'处理源文件{len(sources):,}个均重新核验SHA256；240个分层直接源恢复检查、1000个完整输入掩码/因果窗口检查、训练统计重算、三个种子初始化指纹与18组全量预测重载通过。源提取时已回算全部处理站点日均，详情在数据目录metadata.json、source_manifest.csv和本目录verification.json。\n'
    (OUTPUT/'全国晚间信息实验报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_files_rehashed=len(sources),direct_source_checks=direct_checks,
        train_hour_stats_recomputed=True,input_mask_and_causal_checks=1000,initialization_checks=initial_checks,
        full_prediction_reload=reload_checks,metric_rows=len(metrics),verifier_sha256=fingerprint(__file__)))
    print(comparison[['method','RMSE','RMSE_high']].to_string(index=False));print(intervals.loc[intervals.block_days.eq(14)].to_string(index=False))


if __name__=='__main__':main()
