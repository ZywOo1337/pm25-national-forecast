"""Replay non-neural donor controls and compare with all frozen primary GAN predictions."""
import json
import numpy as np
import pandas as pd
from night_label_donor import OUTPUT,PRIMARY,BALANCE,KINDS,METHODS,donor_ids
from national_last_balancing import BalancingStudy
from national_gan import ROOT,BASE,DATA,SEEDS,fingerprint,write_json
from night_last_increment import GENERATORS
from night_report_common import replay_models,analyse,report_tables
from report_national_comparison import aligned

PAIRS=[(k+'_'+loss,'EPISODE_ROS'+('_W2' if loss=='W2' else '')) for k in KINDS for loss in ['MSE','W2']]+[
    (g+'_'+loss,k+'_'+loss) for g in GENERATORS for loss in ['MSE','W2'] for k in KINDS]+[
    ('GROUP_DONOR_'+loss,'CLASS_DONOR_'+loss) for loss in ['MSE','W2']]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    assert fingerprint(PRIMARY/'verification.json')==lock['primary_verification_sha256']
    assert fingerprint(PRIMARY/'cache/high_context.parquet')==lock['pool_sha256']
    assert fingerprint(BASE/'cohort.parquet')==lock['cohort_sha256']
    assert fingerprint(OUTPUT/'preprocessor_hour.npz')==fingerprint(BALANCE/'preprocessor_hour.npz')
    study=BalancingStudy(OUTPUT);pool=pd.read_parquet(PRIMARY/'cache/high_context.parquet')
    hour=np.load(ROOT/'data/national_evening_v1/hour_features.npy',mmap_mode='r');checks=[]
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy')
        np.testing.assert_array_equal(anchor,np.load(BALANCE/f'EPISODE_ROS_anchors_{seed}.npy'))
        expected,table=donor_ids(seed,pool,study.index,study.raw,hour,anchor)
        pd.testing.assert_frame_equal(table,pd.read_csv(OUTPUT/f'group_support_{seed}.csv'),check_exact=False,rtol=1e-12,atol=1e-12)
        cats=pool.set_index('cohort_index').loc[anchor].category.to_numpy()
        previous=study.raw[study.index.iloc[anchor].target_date_index.to_numpy()-1,study.index.iloc[anchor].station_index.to_numpy(),0]
        np.testing.assert_array_equal(cats<2,previous<=75)
        for kind in KINDS:
            ids=np.load(OUTPUT/f'{kind}_donor_ids_{seed}.npy');labels=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')
            np.testing.assert_array_equal(ids,expected[kind]);np.testing.assert_array_equal(labels,study.labels[ids])
            assert study.index.iloc[ids].split.eq('train').all() and len(ids)==len(anchor)==199248
            assert not np.isin(ids,pool.loc[pool.diagnostic,'cohort_index']).any()
            assert np.isfinite(labels).all() and (labels>75).all();np.testing.assert_array_equal(labels>150,cats%2==1)
            checks.append(dict(kind=kind,seed=seed,n=len(ids),distinct_donor_rows=len(np.unique(ids)),diagnostic_excluded=True,
                               class_support_exact=True,random_draws_replayed=True))
    frozen=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'));assert len(frozen['choices'])==12
    assert frozen['status']=='frozen_before_new_development_predictions'
    freeze_mtime=(OUTPUT/'selection.json').stat().st_mtime
    for c in frozen['choices']:
        info=json.loads((OUTPUT/f'{c["method"]}_{c["seed"]}.json').read_text(encoding='utf-8'))
        assert c['best_epoch']==info['best_epoch'] and c['validation']==info['validation'] and info['n_extra']==199248
        assert (OUTPUT/f'{c["method"]}_{c["seed"]}.json').stat().st_mtime<=freeze_mtime
        assert (OUTPUT/f'{c["method"]}_{c["seed"]}_development_test.parquet').stat().st_mtime>=freeze_mtime
    frames,metrics,reloads=replay_models(OUTPUT,study,METHODS,['validation','development_test'])
    old_metrics=pd.read_csv(PRIMARY/'metrics.csv');old_methods=old_metrics.kind.drop_duplicates().tolist();provenance=[]
    for method in old_methods:
        for seed in SEEDS+['ensemble']:
            for split in ['validation','development_test']:
                path=PRIMARY/f'{method}_{seed}_{split}.parquet';f=pd.read_parquet(path).reset_index(drop=True)
                aligned(frames[(METHODS[0],42,split)],f);frames[(method,seed,split)]=f
                provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
    metrics=pd.concat([old_metrics,metrics],ignore_index=True);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    tables=analyse(OUTPUT,study,frames,old_methods+METHODS,['development_test'],PAIRS,hour)
    report='# 非GAN供体标签强对照\n\n新增12预测器，没有新增生成器。CLASS_DONOR按未来四类均匀抽训练标签；GROUP_DONOR按四类/原AP簇/原点末次高低分组抽标签，并用整个组的过程代理数向四类父池混合，支持不足直接父类回退。所有12方法共享原锚点、未来组成、LAST信息、初始化、全部真实行和199248额外预算，普通/加权损失分别对照。未来类只用于训练扩充，推理模型仍只有过去信息。\n\n'
    report+='这项补充检验学习生成器相对简单条件标签随机化是否必要，不作为原创机制。规则在root读取新增GAN开发指标前单独固定；已有2023一直是开发，补充不变成新的盲测或追溯预声明的主批次。全部12验证选择先冻结，才计算新增开发预测。GROUP的整池支持与HPULSE的batch支持不同，不把它当作完全同目标的单项收缩消融。\n'
    report+=report_tables(metrics,tables,'development_test')
    report+='\n\n12新检查点24组完整预测重载、六组供体随机数组及标签重放、真实训练来源/2048诊断排除、类别支撑和相同预算通过；主批预测来自已核验源，逐文件指纹记录，没有再训练或改写。真实供体标签来自其他历史场景，接收历史保持不变，因此仍有标签与历史不匹配的风险，正是简单控制应检验的局限。没有TCN供体或跨年供体确认。整个/高值、误报、恢复与严重起涨完整保留，不以高值最佳数作全面胜出结论。\n'
    (OUTPUT/'非GAN标签供体对照报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,donor_checks=checks,
        reused_primary_predictions=provenance,full_prediction_reload=reloads,verifier_sha256=fingerprint(__file__),
        report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.kind.isin(METHODS)&metrics.seed.eq('ensemble')&metrics.split.eq('development_test'),['kind','RMSE','RMSE_high','bias_high']].to_string(index=False))


if __name__=='__main__':main()
