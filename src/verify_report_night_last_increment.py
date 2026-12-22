"""Replay nine LAST-conditioned GANs and all forty-five fixed downstream models."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from night_last_increment import OUTPUT,BALANCE,HOUR,GENERATORS,EPOCHS,NightStudy
from national_conditional_increment import INVENTORY,AP
from national_gan import ROOT,DATA,BASE,SEEDS,fingerprint,write_json
from national_event_composition import CLASSES
from night_report_common import replay_models,analyse,report_tables
from verify_report_conditional_increment import c2st,distribution_rows

METHODS=['PLAIN','WEIGHT2','LDS','ALL_ROS','ROW_ROS','EPISODE_ROS']+[
    x+'_W2' for x in ['ALL_ROS','ROW_ROS','EPISODE_ROS']]+[g+'_'+loss for g in GENERATORS for loss in ['MSE','W2']]
PAIRS=[('WEIGHT2','PLAIN'),('LDS','WEIGHT2'),('EPISODE_ROS','ROW_ROS'),('EPISODE_ROS_W2','ROW_ROS_W2'),
       ('EPISODE_ROS_W2','WEIGHT2')]+[(g+'_MSE','EPISODE_ROS') for g in GENERATORS]+[
    (g+'_W2','EPISODE_ROS_W2') for g in GENERATORS]+[(g+'_W2','LDS') for g in GENERATORS]+[
    (g+'_'+loss,b+'_'+loss) for g,b in [('HDAY','HBASE'),('HPULSE','HDAY')] for loss in ['MSE','W2']]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    assert fingerprint(BASE/'cohort.parquet')==lock['cohort_sha256']
    assert fingerprint(BALANCE/'protocol_lock.json')==lock['balancing_lock_sha256']
    balance_lock=json.loads((BALANCE/'protocol_lock.json').read_text(encoding='utf-8'))
    assert fingerprint(INVENTORY)==balance_lock['inventory_sha256']
    assert fingerprint(HOUR/'hour_features.npy')==balance_lock['feature_sha256']
    assert fingerprint(OUTPUT/'preprocessor_hour.npz')==balance_lock['hour_stats_sha256']
    oldlock=json.loads((ROOT/'results/national_conditional_increment_v1/protocol_lock.json').read_text(encoding='utf-8'))
    assert fingerprint(AP)==oldlock['ap_sha256']
    for name,key in [('preprocessor_air.npz','air_stats_sha256'),('preprocessor_weather.npz','met_stats_sha256')]:
        assert fingerprint(BASE/name)==oldlock[key]
    config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    for name in ['pollutant_daily.npy','weather_daily_provisional.npy','station_to_weather_grid.npy','tensor_dates.parquet','tensor_stations.csv']:
        assert fingerprint(DATA/name)==config['data_sha256'][name]
    provenance=json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf-8'))
    for row in provenance:assert fingerprint(ROOT/row['source'])==row['sha256']==fingerprint(OUTPUT/row['filename'])
    frozen=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'));assert len(frozen['choices'])==27
    assert frozen['status']=='frozen_before_new_development_predictions'
    freeze_mtime=(OUTPUT/'selection.json').stat().st_mtime
    for row in frozen['choices']:
        info=json.loads((OUTPUT/f'{row["method"]}_{row["seed"]}.json').read_text(encoding='utf-8'))
        assert row['best_epoch']==info['best_epoch'] and row['validation']==info['validation']
        assert (OUTPUT/f'{row["method"]}_{row["seed"]}.json').stat().st_mtime<=freeze_mtime
        assert (OUTPUT/f'{row["method"]}_{row["seed"]}_development_test.parquet').stat().st_mtime>=freeze_mtime
    saved_config=json.loads((OUTPUT/'cache/increment_config.json').read_text(encoding='utf-8'))
    saved_pulse=json.loads((OUTPUT/'cache/pulse_configuration.json').read_text(encoding='utf-8'))
    study=NightStudy(OUTPUT);study.prepare_night()
    assert study.increment_config==saved_config and np.isclose(saved_pulse['hour_residual_scale'],study.hour_residual_scale,rtol=1e-14)
    pool=study.high_ids.cpu().numpy();categories=study.category.cpu().numpy();diag=study.diagnostic.cpu().numpy()
    assert study.index.iloc[pool].split.eq('train').all() and len(diag)==2048
    fit=np.ones(len(pool),bool);fit[diag]=False
    assert not np.intersect1d(diag,np.concatenate([g.cpu().numpy() for g in study.fit_groups])).size
    last=study.last.cpu().numpy();episodes=study.episodes.cpu().numpy();support=[]
    for c,name in enumerate(CLASSES):
        for high in [False,True]:
            m=fit&(categories==c)&((last>75)==high)
            support.append(dict(category=name,origin_last_high=high,fit_rows=int(m.sum()),unique_proxy_episodes=int(np.unique(episodes[m]).size),
                                meaning='whole pool support; training shrinkage uses per-batch unique proxies'))
    pd.DataFrame(support).to_csv(OUTPUT/'pulse_training_support.csv',index=False)
    checks=[];input_checks=[];diagnostics=[];classifiers=[];distributions=[]
    diag_ids=pool[diag];diag_real=study.labels[diag_ids];diag_last=last[diag];diag_cats=categories[diag]
    desc=study.descriptors(study.high_ids[study.diagnostic]).cpu().numpy()
    desc=np.column_stack([desc,diag_last/study.hour_residual_scale,(diag_last>75).astype('float32')])
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'anchors_{seed}.npy');np.testing.assert_array_equal(anchor,np.load(BALANCE/f'EPISODE_ROS_anchors_{seed}.npy'))
        pos=pd.Index(pool).get_indexer(anchor);assert (pos>=0).all()
        previous=study.previous[torch.tensor(pos,device='cuda')].cpu().numpy()
        diag_previous=study.previous[study.diagnostic].cpu().numpy()
        distributions.extend(distribution_rows('REAL',seed,study.labels[anchor],previous,categories[pos],'anchors'))
        distributions.extend(distribution_rows('REAL',seed,diag_real,diag_previous,diag_cats,'diagnostic'))
        for kind in ['ALL_ROS','ROW_ROS','EPISODE_ROS']:
            np.testing.assert_array_equal(np.load(OUTPUT/f'{kind}_anchors_{seed}.npy'),np.load(BALANCE/f'{kind}_anchors_{seed}.npy'))
        for chunk in np.array_split(np.arange(len(anchor)),40):
            ids=torch.tensor(anchor[chunk],device='cuda');positions=torch.tensor(pos[chunk],device='cuda')
            assert torch.equal(study.inputs(ids),study.high_x[positions])
        input_checks.append(dict(seed=seed,n=len(anchor),all_history_features_bitwise_identical=True))
        for kind in GENERATORS:
            info=json.loads((OUTPUT/f'{kind}_generator_{seed}.json').read_text(encoding='utf-8'))
            path=OUTPUT/f'{kind}_generator_{seed}.pt';assert fingerprint(path)==info['checkpoint_sha256'] and info['epochs']==EPOCHS
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert state['kind']==kind and state['seed']==seed and state['config']==saved_config
            history=pd.read_csv(OUTPUT/f'{kind}_history_{seed}.csv');assert history.epoch.tolist()==list(range(1,EPOCHS+1))
            assert np.isfinite(history[['D','G','day','pulse']]).all().all()
            meta=json.loads((OUTPUT/f'{kind}_synthetic_{seed}.json').read_text(encoding='utf-8'))
            for name,key in [('synthetic_y','synthetic_y_sha256'),('synthetic_delta','synthetic_delta_sha256'),('diagnostic_y','diagnostic_y_sha256')]:
                assert fingerprint(OUTPUT/f'{kind}_{name}_{seed}.npy')==meta[key]
            replay_anchor,p,delta=study.generation(seed,kind)
            label=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy');saved_delta=np.load(OUTPUT/f'{kind}_synthetic_delta_{seed}.npy')
            np.testing.assert_array_equal(anchor,replay_anchor);np.testing.assert_allclose(p,label,rtol=1e-6,atol=1e-5)
            np.testing.assert_allclose(delta,saved_delta,rtol=1e-6,atol=1e-5)
            np.testing.assert_array_equal(saved_delta,label-study.previous[torch.tensor(pos,device='cuda')].cpu().numpy())
            assert np.isfinite(label).all() and (label>75).all();np.testing.assert_array_equal(label>150,categories[pos]%2==1)
            _,d,_=study.generation(seed,kind,True);saved_d=np.load(OUTPUT/f'{kind}_diagnostic_y_{seed}.npy')
            np.testing.assert_allclose(d,saved_d,rtol=1e-6,atol=1e-5)
            distributions.extend(distribution_rows(kind,seed,label,previous,categories[pos],'anchors'))
            distributions.extend(distribution_rows(kind,seed,d,diag_previous,diag_cats,'diagnostic'))
            for c,name in enumerate(CLASSES):
                for high in [False,True]:
                    mask=(diag_cats==c)&((diag_last>75)==high)
                    real=diag_real[mask].astype('float64')-diag_last[mask];fake=d[mask].astype('float64')-diag_last[mask]
                    if not len(real):continue
                    diagnostics.append(dict(kind=kind,seed=seed,category=name,origin_last_high=high,n=len(real),
                        real_hour_residual_mean=float(real.mean()),fake_hour_residual_mean=float(fake.mean()),
                        mean_bias=float(fake.mean()-real.mean()),real_hour_residual_std=float(real.std()),fake_hour_residual_std=float(fake.std()),
                        real_hour_residual_q99=float(np.quantile(real,.99)),fake_hour_residual_q99=float(np.quantile(fake,.99))))
            classifiers.append(dict(kind=kind,seed=seed,**c2st(desc,diag_cats,diag_real,d,study.previous[study.diagnostic].cpu().numpy(),study.increment_config['delta_scale'],diag_ids)))
            checks.append(dict(kind=kind,seed=seed,n=len(label),max_replay_difference=float(np.max(abs(p-label))),diagnostic_max_difference=float(np.max(abs(d-saved_d)))))
            print(f'PASS generator {kind} seed={seed}',flush=True)
    diagnostics=pd.DataFrame(diagnostics);diagnostics.to_csv(OUTPUT/'generation_pulse_diagnostics.csv',index=False)
    pd.DataFrame(distributions).to_csv(OUTPUT/'generation_class_statistics.csv',index=False)
    pd.DataFrame(classifiers).to_csv(OUTPUT/'generation_diagnostic_auc.csv',index=False)
    diagnostics['row']=diagnostics.kind+' / '+diagnostics.seed.astype(str)
    diagnostics['column']=diagnostics.category+' / last '+diagnostics.origin_last_high.map({False:'<=75',True:'>75'})
    heat=diagnostics.pivot(index='row',columns='column',values='mean_bias')
    limit=float(np.nanmax(abs(heat.to_numpy())));fig,ax=plt.subplots(figsize=(13,5))
    im=ax.imshow(heat.to_numpy(),cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set(xticks=np.arange(len(heat.columns)),xticklabels=heat.columns,yticks=np.arange(len(heat)),yticklabels=heat.index,
           title='Held-out training diagnostics: generated minus real hourly residual mean')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right');fig.colorbar(im,ax=ax,label='Mean bias (ug/m3)')
    fig.tight_layout()
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'generation_pulse_mean_bias.{extension}',dpi=220)
    plt.close(fig)
    frames,metrics,reloads=replay_models(OUTPUT,study,METHODS,['validation','development_test'])
    tables=analyse(OUTPUT,study,frames,METHODS,['development_test'],PAIRS,study.raw_hour)
    report='# 同末次信息与同损失下的条件增量 GAN 实验\n\n新增 9 个生成器和 27 个下游预测器，逐字节复用 18 个真实对照预测器。全部方法同 50 列 LAST 信息、全部真实训练行、初始化和验证选择规则；额外样本数 199,248。生成组与真实过程重复组使用完全相同的历史锚点和未来四类组成。生成只替换额外行的目标增量，不是新增独立情景。\n\n'
    report+='HBASE 为条件对抗生成，HDAY 额外约束日均增量统计，HPULSE 再增加按原点末次 PM2.5 是否超过 75 分组的小时残差约束。小组真实统计向所属四类父组收缩；支持量是 batch 中不同过程代理数，不是真实独立事件数。分组与收缩本轮一起加入，未单独识别两者贡献；未证明该组合原创。未来标签类别只用于训练期扩充条件，不进入真实预测器。生成器训练诊断留出仅用于生成质量，不能当作独立跨时预测检验。\n\n'
    report+='每种生成策略同时检验普通 MSE 与固定高值权重 2；真实 ALL/ROW/EPISODE 三组也补齐 W2 控制。重要对照是同损失下 GAN 减 EPISODE_ROS，以及 HDAY 减 HBASE、HPULSE 减 HDAY。WEIGHT2 和 LDS 保留为强基线。所有 27 个新增预测器先只根据 2022 选检查点并冻结，之后统一评估已查看过的 2023 开发集，不称为盲测。\n'
    report+=report_tables(metrics,tables,'development_test')
    report+='\n\n生成分组诊断完整值在 generation_pulse_diagnostics.csv，四类标签/日均增量统计在 generation_class_statistics.csv，识别 AUC 在 generation_diagnostic_auc.csv。诊断四类各512锚点，属于人为平衡的训练留出，并非真实总体频数。AUC 更接近 0.5 或分布统计更近都不能代替下游效果。\n\n![生成小时残差偏差](generation_pulse_mean_bias.png)\n\n7/14/28 日配对区间、种子均值/标准差、各站等权、季节与实际预算全部保存。区间为逐项 95%，未作多重比较修正。早停会造成总更新步数不同。\n\n9 组完整合成池及诊断重放、90 组完整验证/开发预测重载、90 个复用文件、输入位级一致、数据/源码指纹通过。小时可得时点及再分析气象限制沿用数据来源报告。2024 纯监测确认使用不同的无气象模型，不能视为本轮 GAN 的独立确认。若本轮没有可靠收益，完整保留负结果，不继续根据同一 2023 改系数。\n'
    (OUTPUT/'末次条件GAN完整报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,reuse_files_checked=len(provenance),
        generator_replay=checks,history_input_checks=input_checks,full_prediction_reload=reloads,verifier_sha256=fingerprint(__file__),
        report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('development_test'),['kind','RMSE','RMSE_high','bias_high']].to_string(index=False))


if __name__=='__main__':main()
