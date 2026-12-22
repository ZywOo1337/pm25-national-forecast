"""Verify reused/new fits and report controlled policy-versus-composition effects."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_event_composition import OUTPUT, OLD, ARMS, CLASSES, classify, sample_conditional
from national_gan import ROOT, DATA, BASE, SEEDS, Study, fingerprint, write_json
from national_matched_train import MatchedForecast
from national_train import score
from report_national_comparison import aligned, ensemble, paired_blocks
from audit_pollution_events import stages, metric

PAIRS = [
    ('unit_effect_at_row_composition','EPISODE_CROW','ROW_CROW'),
    ('unit_effect_at_episode_composition','EPISODE_CEPISODE','ROW_CEPISODE'),
    ('composition_effect_with_row_policy','ROW_CEPISODE','ROW_CROW'),
    ('composition_effect_with_episode_policy','EPISODE_CEPISODE','EPISODE_CROW')]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status'] == 'complete'
    lock = json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items(): assert fingerprint(ROOT/p) == digest
    for filename,field in [('cohort.parquet','cohort_sha256'),('preprocessor_air.npz','air_stats_sha256'),
                           ('preprocessor_weather.npz','met_stats_sha256')]:
        assert fingerprint(BASE/filename) == lock[field]
    assert fingerprint(OLD/'protocol_lock.json') == lock['old_protocol_sha256']
    assert fingerprint(OLD/'high_candidate_inventory.parquet') == lock['inventory_sha256']
    base_config = json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    for filename in ['pollutant_daily.npy','weather_daily_provisional.npy','station_to_weather_grid.npy',
                     'tensor_dates.parquet','tensor_stations.csv']:
        assert fingerprint(DATA/filename) == base_config['data_sha256'][filename]
    provenance = json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf-8'))
    for record in provenance:
        assert fingerprint(ROOT/record['source']) == record['sha256']
        assert fingerprint(OUTPUT/record['arm']/record['filename']) == record['sha256']
    inv = pd.read_parquet(OLD/'high_candidate_inventory.parquet')
    inv['stratum'] = classify(inv); lookup = inv.set_index('cohort_index')
    quotas = {(x['composition'],x['seed']):x['counts'] for x in json.loads((OUTPUT/'quotas.json').read_text(encoding='utf-8'))}
    summary = pd.read_csv(OUTPUT/'anchor_summary.csv')
    selection = json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert selection['status'] == 'frozen_before_new_development_predictions'
    choices = {(x['arm'],x['seed']):x for x in selection['choices']}
    baseline_metrics = pd.read_csv(BASE/'metrics.csv')
    study = Study(OUTPUT)
    frames,records,checks = {},[],[]
    for arm,(policy,composition) in ARMS.items():
        directory = OUTPUT/arm
        for seed in SEEDS:
            anchor = np.load(directory/f'anchors_{seed}.npy')
            original = np.load(OLD/composition/f'anchors_{seed}.npy')
            quota = lookup.loc[original].stratum.value_counts().reindex(CLASSES,fill_value=0)
            assert {g:int(quota[g]) for g in CLASSES} == quotas[(composition,seed)]
            actual = lookup.loc[anchor].stratum.value_counts().reindex(CLASSES,fill_value=0)
            np.testing.assert_array_equal(actual,quota)
            if policy != composition:
                np.testing.assert_array_equal(anchor,sample_conditional(inv,policy,quotas[(composition,seed)],seed))
            else: np.testing.assert_array_equal(anchor,original)
            row = summary.loc[summary.arm.eq(arm)&summary.seed.eq(seed)].iloc[0]
            assert fingerprint(directory/f'anchors_{seed}.npy') == row.anchors_sha256
            assert len(anchor) == row.n_extra == int(np.ceil(len(study.positions['train'])*.10))
            info = json.loads((directory/f'ROS_10_{seed}.json').read_text(encoding='utf-8'))
            assert fingerprint(directory/f'ROS_10_{seed}.pt') == info['checkpoint_sha256']
            state = torch.load(directory/f'ROS_10_{seed}.pt',map_location='cuda',weights_only=True)
            assert state['seed'] == seed and state['ratio'] == .10 and state['kind'] == 'ROS'
            model = MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test']:
                f = pd.read_parquet(directory/f'ROS_10_{seed}_{split}.parquet').reset_index(drop=True)
                baseline = pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(f,baseline)
                p = study.predict(model,split)
                np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                if split == 'validation':
                    for key,value in score(f.y,f.prediction).items():
                        np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                    base_score = float(baseline_metrics.loc[baseline_metrics.method.eq('air_met_LSTM')
                        & baseline_metrics.seed.eq(seed) & baseline_metrics.split.eq(split),'selection_score'].iloc[0])
                    expected = .10 if info['validation']['selection_score'] < base_score else 0.
                    assert choices[(arm,seed)]['ratio'] == expected
                    np.testing.assert_allclose(choices[(arm,seed)]['base_validation_score'],base_score)
                source = directory/f'ROS_10_{seed}_{split}.parquet' if choices[(arm,seed)]['ratio'] else BASE/f'air_met_LSTM_{seed}_{split}.parquet'
                selected = OUTPUT/f'{arm}_selected_{seed}_{split}.parquet'
                assert fingerprint(source) == fingerprint(selected)
                for variant, frame in [('fixed10',f),('selected',pd.read_parquet(selected).reset_index(drop=True))]:
                    frames[(arm,variant,seed,split)] = frame
                    records.append(dict(method=arm,policy=policy,composition=composition,variant=variant,
                        seed=str(seed),split=split,**score(frame.y,frame.prediction)))
                checks.append(dict(arm=arm,seed=seed,split=split,reused=policy==composition,n=len(f),
                    max_prediction_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            del model;torch.cuda.empty_cache()
            print(f'PASS {arm} seed={seed}',flush=True)
    for arm,(policy,composition) in ARMS.items():
        for variant in ['fixed10','selected']:
            for split in ['validation','development_test']:
                f = ensemble([frames[(arm,variant,s,split)] for s in SEEDS])
                frames[(arm,variant,'ensemble',split)] = f
                f.to_parquet(OUTPUT/f'{arm}_{variant}_ensemble_{split}.parquet',index=False)
                records.append(dict(method=arm,policy=policy,composition=composition,variant=variant,
                    seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics = pd.DataFrame(records); metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    means = metrics.loc[metrics.seed.ne('ensemble')].groupby(['method','variant','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    means.columns = ['_'.join(c) for c in means.columns]
    means.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    effects, seed_effects = [],[]
    for label,a,b in PAIRS:
        left,right = frames[(a,'fixed10','ensemble','development_test')],frames[(b,'fixed10','ensemble','development_test')]
        for row in paired_blocks(left,right):effects.append(dict(effect=label,left=a,right=b,**row))
        for seed in SEEDS:
            am = score(frames[(a,'fixed10',seed,'development_test')].y,frames[(a,'fixed10',seed,'development_test')].prediction)
            bm = score(frames[(b,'fixed10',seed,'development_test')].y,frames[(b,'fixed10',seed,'development_test')].prediction)
            seed_effects.append(dict(effect=label,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
    effects = pd.DataFrame(effects);effects.to_csv(OUTPUT/'paired_effect_intervals.csv',index=False)
    pd.DataFrame(seed_effects).to_csv(OUTPUT/'per_seed_effects.csv',index=False)
    dev = study.index.loc[study.index.split.eq('development_test')].reset_index(drop=True)
    previous = study.raw[dev.target_date_index.to_numpy()-1,dev.station_index.to_numpy(),0]
    y = dev.label_pm25.to_numpy();stage = stages(y,previous)
    jump = json.loads((ROOT/'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    masks = {g:stage==g for g in ['onset','persistent_high','ordinary','recovery']}
    masks.update(onset_above150=(stage=='onset')&(y>150),persistent_above150=(stage=='persistent_high')&(y>150),
        all_above150=y>150,rapid_rise_high=(y>75)&(y-previous>jump))
    stage_rows,macro_rows = [],[]
    for arm in ARMS:
        f = frames[(arm,'fixed10','ensemble','development_test')]
        np.testing.assert_array_equal(f.y,y)
        for group,mask in masks.items(): stage_rows.append(dict(method=arm,group=group,**metric(y[mask],f.prediction.to_numpy()[mask])))
        e = f.prediction.to_numpy(dtype='float64')-y
        df = pd.DataFrame({'station':f.station,'sq':e**2,'absolute':abs(e),'high':y>75})
        overall = df.groupby('station')[['sq','absolute']].mean()
        high = df.loc[df.high].groupby('station').sq.mean()
        macro_rows.append(dict(method=arm,stations=len(overall),stations_with_high=len(high),
            mean_station_RMSE=float(np.sqrt(overall.sq).mean()),mean_station_MAE=float(overall.absolute.mean()),
            mean_high_station_RMSE=float(np.sqrt(high).mean())))
    stage_table = pd.DataFrame(stage_rows);stage_table.to_csv(OUTPUT/'stage_metrics.csv',index=False)
    macro = pd.DataFrame(macro_rows);macro.to_csv(OUTPUT/'station_macro_metrics.csv',index=False)
    selected_metrics = metrics.loc[metrics.seed.eq('ensemble') & metrics.split.eq('development_test')]
    fig,axes = plt.subplots(1,2,figsize=(10,4.5))
    fixed = selected_metrics.loc[selected_metrics.variant.eq('fixed10')].set_index('method')
    for ax,metric_name,title in zip(axes,['RMSE','RMSE_high'],['Overall RMSE','Target >75 RMSE']):
        for policy,marker in [('ROW','o'),('EPISODE','s')]:
            arms = [f'{policy}_CROW',f'{policy}_CEPISODE']
            ax.plot([0,1],fixed.loc[arms,metric_name],marker=marker,label=policy)
        ax.set_xticks([0,1],['Native ROW\ncomposition','Native EPISODE\ncomposition'])
        ax.set_title(title);ax.grid(alpha=.25);ax.legend()
    fig.suptitle('2023 development: conditional policy / composition cross')
    fig.tight_layout();fig.savefig(OUTPUT/'policy_composition_cross.png',dpi=180);plt.close(fig)
    descriptions = {'unit_effect_at_row_composition':'固定行组成时过程策略−行策略',
        'unit_effect_at_episode_composition':'固定过程组成时过程策略−行策略',
        'composition_effect_with_row_policy':'行策略中过程组成−行组成',
        'composition_effect_with_episode_policy':'过程策略中过程组成−行组成'}
    conclusions = []
    for r in effects.loc[effects.block_days.eq(14)].itertuples(index=False):
        group = '整体' if r.group=='overall' else '>75子集'
        status = '区间支持下降' if r.ci_high<0 else ('区间支持上升' if r.ci_low>0 else '区间跨零')
        conclusions.append(f'{descriptions[r.effect]}，{group}：差值{r.delta_RMSE:+.4f}，95%日期块区间[{r.ci_low:+.4f}, {r.ci_high:+.4f}]，{status}。')
    report = '# 全国事件采样组成交叉对照\n\n'
    report += '本轮新增6次预测器拟合，逐字节复用6个已完成模型。所有模型使用全部1,992,472条真实训练行，额外199,248条真实高值行。未训练新GAN；新增机制的生成效用需要后续实验。模型与超参数相同，抽样配额只来自2015–2021训练锚点的四类计数。\n\n'
    report += '命名中前缀ROW/EPISODE是抽样策略，CROW/CEPISODE是原行/原过程的类别组成。给定类别时，过程策略的行权重是1/该过程在完整高值候选池中的行数，而非该类中的行数。因此本轮保留原策略的条件规律。四类计数匹配不意味着连续浓度、季节、站点或增量分布也匹配。\n\n'
    report += '\n\n'.join(conclusions)
    report += '\n\n固定预算及2022验证选择的集成：\n\n'+selected_metrics[['method','variant','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
    report += '\n\n![策略与组成交叉](policy_composition_cross.png)\n\n'
    report += '三个种子的固定预算指标：\n\n'+metrics.loc[metrics.variant.eq('fixed10')&metrics.split.eq('development_test')&metrics.seed.ne('ensemble'),['method','seed','RMSE','RMSE_high']].round(4).to_markdown(index=False)
    report += '\n\n各种子差值（负值误差更低）：\n\n'+pd.DataFrame(seed_effects).round(4).to_markdown(index=False)
    report += '\n\n四类精确配额核验：\n\n'+summary[['arm','seed',*CLASSES,'n_extra','distinct_rows','fallback_fraction']].round(4).to_markdown(index=False)
    report += '\n\n每站点等权宏平均：\n\n'+macro.round(4).to_markdown(index=False)
    report += '\n\n极值与快速上升诊断：\n\n'+stage_table.loc[stage_table.group.isin(['onset_above150','all_above150','rapid_rise_high'])].round(4).to_markdown(index=False)
    report += '\n\n验证选择：\n\n'+pd.DataFrame(selection['choices']).round(4).to_markdown(index=False)
    report += '\n\n解释仅限这两套抽样规则与这四类组成在本开发队列上的交叉结果。原组计数随机生成，交叉组固定到实际计数，三种子只反映有限训练/抽样随机性。配对区间对同一日期所有站点一起成块抽样；不证明代理单位物理独立。区间为逐项95%，未作多重比较校正，四项对比全部报告；不据某一项区间声称方法全面优越。复用组2023预测已在上一轮查看，新增预测在所有本轮2022选择写盘后产生，整个2023仍是开发数据。气象来源/单位关联为provisional，未完成独立年份或地区确认。\n\n'
    report += 'source文件、36个复用文件、12组类别配额/锚点、全部12个模型的24组全量预测重载及选择规则均核验通过。具体来源和差值见reuse_provenance.json、verification.json、paired_effect_intervals.csv（包含7/14/28日）。条件增量GAN、OOF残差支持和物理先验尚未执行。\n'
    (OUTPUT/'全国组成匹配消融报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_lock_verified=True,reuse_files_checked=len(provenance),
        anchor_checks=12,exact_quota_checks=12,model_reload=checks,metric_rows=len(metrics),
        verifier_sha256=fingerprint(__file__)))
    print(selected_metrics[['method','variant','RMSE','RMSE_high']].to_string(index=False))
    print(effects.loc[effects.block_days.eq(14)].to_string(index=False))


if __name__ == '__main__': main()
