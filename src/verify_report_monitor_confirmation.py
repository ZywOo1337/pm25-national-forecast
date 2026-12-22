"""Audit the predeclared monitor-only 2024 confirmation without new selection."""
import json
import gc
import numpy as np
import pandas as pd
import torch
from monitor_confirmation import OUTPUT,EXT,KINDS,MonitorStudy,OLD_HOUR
from national_gan import ROOT,DATA,BASE,SEEDS,fingerprint,write_json
from national_preprocess import SOURCE
from national_train import fit_transform
from night_report_common import replay_models,analyse,report_tables

PAIRS=[('LAST','PAD'),('WEIGHT2','LAST'),('LDS','WEIGHT2'),('ALL_ROS','LAST'),
       ('ROW_ROS','ALL_ROS'),('EPISODE_ROS','ROW_ROS'),('EPISODE_ROS','ALL_ROS')]


def main():
    exposure=json.loads((OUTPUT/'confirmation_exposure.json').read_text(encoding='utf-8'));assert exposure['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    for key,path in [('cohort_sha256',BASE/'cohort.parquet'),('old_hour_sha256',OLD_HOUR/'hour_features.npy'),
                     ('raw_pm_sha256',DATA/'pollutant_daily.npy'),('source_manifest_sha256',DATA/'source_manifest.csv')]:
        assert fingerprint(path)==lock[key]
    evening_lock=json.loads((ROOT/'results/national_evening_v1/protocol_lock.json').read_text(encoding='utf-8'))
    assert fingerprint(BASE/'preprocessor_air.npz')==evening_lock['air_stats_sha256']
    config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    for name in ['pollutant_daily.npy','tensor_dates.parquet','tensor_stations.csv','station_to_weather_grid.npy']:
        assert fingerprint(DATA/name)==config['data_sha256'][name]
    choices=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert choices['status']=='frozen_before_confirmation_predictions' and len(choices['choices'])==21
    assert choices['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
    start=json.loads((OUTPUT/'confirmation_started.json').read_text(encoding='utf-8'))
    assert start['selection_sha256']==fingerprint(OUTPUT/'selection.json')
    freeze_mtime=(OUTPUT/'selection.json').stat().st_mtime
    for c in choices['choices']:
        info=json.loads((OUTPUT/f'{c["kind"]}_{c["seed"]}.json').read_text(encoding='utf-8'))
        assert c['best_epoch']==info['best_epoch'] and c['validation']==info['validation']
        assert (OUTPUT/f'{c["kind"]}_{c["seed"]}.json').stat().st_mtime<=freeze_mtime
        for split in ['development_test','confirmation']:
            assert (OUTPUT/f'{c["kind"]}_{c["seed"]}_{split}.parquet').stat().st_mtime>=freeze_mtime
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    main=pd.read_parquet(BASE/'cohort.parquet');combined=pd.read_parquet(EXT/'cohort.parquet')
    pd.testing.assert_frame_equal(main,combined.iloc[:len(main)].reset_index(drop=True))
    confirm=combined.loc[combined.split.eq('confirmation')]
    valid=np.isfinite(raw[:,:,0]);prefix=np.concatenate([np.zeros((1,raw.shape[1]),dtype='int32'),valid.cumsum(0,dtype='int32')])
    allowed=np.zeros(raw.shape[1],bool);allowed[main.loc[main.split.eq('train'),'station_index'].unique()]=True
    expected_days=[];expected_station=[]
    for day in np.flatnonzero((dates>=lock['confirm_start'])&(dates<=lock['confirm_end'])):
        stations=np.flatnonzero(allowed&valid[day]&((prefix[day]-prefix[day-7])==7))
        expected_days.extend([day]*len(stations));expected_station.extend(stations)
    np.testing.assert_array_equal(confirm.target_date_index,expected_days);np.testing.assert_array_equal(confirm.station_index,expected_station)
    np.testing.assert_array_equal(confirm.label_pm25,raw[expected_days,expected_station,0])
    hour=np.load(EXT/'hour_features.npy',mmap_mode='r');old=np.load(OLD_HOUR/'hour_features.npy',mmap_mode='r')
    marker=json.loads((EXT/'features_complete.json').read_text(encoding='utf-8'));assert marker['feature_sha256']==fingerprint(EXT/'hour_features.npy')
    known=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(OLD_HOUR/'source_manifest.csv').date))
    np.testing.assert_array_equal(hour[dates.isin(known)],old[dates.isin(known)])
    source_checks=pd.read_csv(EXT/'new_source_checks.csv')
    for row in source_checks.itertuples(index=False):assert fingerprint(SOURCE/row.source)==row.sha256
    values,stats=fit_transform(hour,main.loc[main.split.eq('train')]);del values;gc.collect()
    stored=np.load(OUTPUT/'preprocessor_hour.npz')
    for key,value in stats.items():np.testing.assert_array_equal(value,stored[key])
    for seed in SEEDS:
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            assert fingerprint(OUTPUT/f'{kind}_anchors_{seed}.npy')==fingerprint(ROOT/f'results/national_last_balancing_v1/{kind}_anchors_{seed}.npy')
            assert combined.iloc[np.load(OUTPUT/f'{kind}_anchors_{seed}.npy')].split.eq('train').all()
    study=MonitorStudy(OUTPUT)
    for method in KINDS:
        study.active=method
        ids=torch.cat([study.positions[s][:128] for s in study.positions])
        x=study.inputs(ids);assert x.shape[2]==50 and torch.count_nonzero(x[:,:,12:38])==0
        if method=='PAD':assert torch.count_nonzero(x[:,:,38:])==0
        else:
            inactive=[38+i for i in range(12) if i not in [0,4,6,10]]
            assert torch.count_nonzero(x[:,:,inactive])==0
    frames,metrics,checks=replay_models(OUTPUT,study,KINDS,['validation','development_test','confirmation'])
    tables=analyse(OUTPUT,study,frames,KINDS,['development_test','confirmation'],PAIRS,hour)
    counts=confirm.assign(month=pd.DatetimeIndex(confirm.target_date).month,high=confirm.label_pm25>75,severe=confirm.label_pm25>150).groupby('month').agg(n=('station','size'),stations=('station','nunique'),n_high=('high','sum'),n_above150=('severe','sum')).reset_index()
    counts.to_csv(OUTPUT/'confirmation_month_coverage.csv',index=False)
    report='# 2024 年纯监测场景预声明确认\n\n方案在新一轮 2024 模型误差被查看前固定：7 个方法 × 3 个种子，全部检查点仅根据 2022 验证集选择。先完成并冻结全部 21 次拟合，再生成 2023 和 2024 预测。已有原始数据质量核查，不称为密码封存的盲测；本轮完成后 2024 已被查看，后续调参不能再称其为未见确认集。\n\n'
    report+='2024 RH 等气象资料不完整，所以本轮完全移除气象输入（26 个位置严格置零）。使用历史污染物与末次小时 PM2.5；PAD 则把小时位置也置零。它确认信息与训练平衡策略的跨年表现，不能代替完整气象 GAN 框架的独立验证。固定使用真实训练出现的站点，目标日和过去七日有效 PM2.5 构成资格；未使用 2024 误差筛站。\n\n'
    report+=f'确认范围 2024-01-01 至 2024-10-26，{len(confirm):,} 站点日，{confirm.station.nunique():,} 个站点。不是全年、不是未见站点，也不是官方全国所有站点的无条件总体。原训练队列沿用匹配气象的样本资格，完全去气象后的训练资格并未重新扩展。\n\n月度覆盖：\n\n'+counts.to_markdown(index=False)
    report+=report_tables(metrics,tables,'confirmation')
    report+=report_tables(metrics,tables,'development_test')
    report+='\n\n解释边界：高污染回归误差、告警召回、误报率和恢复阶段误差必须一起看。75/150 是固定研究阈值，不作为法定污染类别。日期块保留同日所有站点，7/14/28 日区间均保存；这是逐项 95% 区间，未作多重比较校正。种子均值/标准差见 CSV，集成不是三个独立样本的大样本统计。早停造成实际总更新量不同，训练预算单独记录。小时记录公开发布时刻尚未逐日证实，沿用数据来源与可得时间报告限制，不能宣传完整提前 24 小时的在线预报。\n\n63 组完整预测均从检查点重算；历史小时统计仅从训练输入重算；原小时文件完整保留；新增日期源指纹、确认资格、每种子相同初始化、气象零输入核验通过。所有方法完整保留，不依确认表现重新选择方法。\n'
    (OUTPUT/'2024纯监测确认报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,confirmation_eligibility_recomputed=True,
        training_hour_statistics_recomputed=True,meteorology_zero_verified=True,new_source_days=len(source_checks),
        first_exposure=exposure,confirmation_started_at=start['started_at'],file_order_consistent_with_frozen_choices=True,
        full_prediction_reload=checks,verifier_sha256=fingerprint(__file__),
        report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('confirmation'),['kind','n','n_high','RMSE','RMSE_high','bias_high']].to_string(index=False))


if __name__=='__main__':main()
