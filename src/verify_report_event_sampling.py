"""Full checkpoint replay, anchor reconstruction, and counting-unit experiment report."""
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_event_sampling import OUTPUT, ARMS, AUDIT, inventory, sample_units
from national_gan import ROOT, DATA, BASE, Study, SEEDS, fingerprint, write_json
from national_matched_train import MatchedForecast
from national_train import score
from audit_pollution_events import stages, metric
from report_national_comparison import ensemble, aligned, paired_blocks


def main():
    assert json.loads((OUTPUT / 'completion.json').read_text(encoding='utf-8'))['status'] == 'complete'
    lock = json.loads((OUTPUT / 'protocol_lock.json').read_text(encoding='utf-8'))
    for p, digest in lock['sources'].items(): assert fingerprint(ROOT / p) == digest
    assert fingerprint(BASE / 'cohort.parquet') == lock['cohort_sha256']
    assert fingerprint(AUDIT / 'training_grid_episodes.parquet') == lock['episodes_sha256']
    for field, filename in [('air_preprocessor_sha256', 'preprocessor_air.npz'),
                            ('weather_preprocessor_sha256', 'preprocessor_weather.npz')]:
        assert fingerprint(BASE / filename) == lock[field]
    base_config = json.loads((BASE / 'config.json').read_text(encoding='utf-8'))
    checked_inputs = {}
    for filename in ['pollutant_daily.npy', 'weather_daily_provisional.npy',
                     'station_to_weather_grid.npy', 'tensor_dates.parquet', 'tensor_stations.csv']:
        checked_inputs[filename] = fingerprint(DATA / filename)
        assert checked_inputs[filename] == base_config['data_sha256'][filename]
    study = Study(OUTPUT)
    inv, counts = inventory(study.index, study.raw)
    pd.testing.assert_frame_equal(inv, pd.read_parquet(OUTPUT / 'high_candidate_inventory.parquet'))
    assert counts == json.loads((OUTPUT / 'candidate_counts.json').read_text(encoding='utf-8'))
    selection = json.loads((OUTPUT / 'selection.json').read_text(encoding='utf-8'))
    assert selection['status'] == 'frozen_before_this_run_development_predictions'
    choices = {(x['arm'], x['seed']): x for x in selection['choices']}
    assert len(choices) == 9
    summary = pd.read_csv(OUTPUT / 'anchor_summary.csv')
    reference_metrics = pd.read_csv(BASE / 'metrics.csv')
    rows, checks, frames = [], [], {}
    for arm, column in zip(ARMS, ['row_key', 'grid_day_key', 'episode_key']):
        for seed in SEEDS:
            directory = OUTPUT / arm
            info = json.loads((directory / f'ROS_10_{seed}.json').read_text(encoding='utf-8'))
            anchor, units = sample_units(inv.cohort_index, inv[column], int(np.ceil(counts['training_rows'] * .10)), seed)
            np.testing.assert_array_equal(anchor, np.load(directory / f'anchors_{seed}.npy'))
            anchor_record = summary.loc[summary.arm.eq(arm) & summary.seed.eq(seed)].iloc[0]
            assert fingerprint(directory / f'anchors_{seed}.npy') == anchor_record.anchors_sha256
            assert anchor_record.units == units
            assert info['status'] == 'complete' and info['n_extra'] == len(anchor)
            assert fingerprint(directory / f'ROS_10_{seed}.pt') == info['checkpoint_sha256']
            state = torch.load(directory / f'ROS_10_{seed}.pt', map_location='cuda', weights_only=True)
            assert state['seed'] == seed and state['kind'] == 'ROS' and state['ratio'] == .10
            model = MatchedForecast(state['stations'], 38).cuda()
            model.load_state_dict(state['state_dict'])
            for split in ['validation', 'development_test']:
                f = pd.read_parquet(directory / f'ROS_10_{seed}_{split}.parquet').reset_index(drop=True)
                baseline = pd.read_parquet(BASE / f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(baseline, f)
                p = study.predict(model, split)
                np.testing.assert_allclose(p, f.prediction, rtol=1e-6, atol=1e-5)
                calculated = score(f.y, f.prediction)
                if split == 'validation':
                    for key, value in calculated.items():
                        np.testing.assert_allclose(value, info['validation'][key], rtol=1e-9, atol=1e-9)
                    base_score = float(reference_metrics.loc[reference_metrics.method.eq('air_met_LSTM')
                        & reference_metrics.seed.eq(seed) & reference_metrics.split.eq(split), 'selection_score'].iloc[0])
                    expected = .10 if calculated['selection_score'] < base_score else 0.
                    assert choices[(arm, seed)]['ratio'] == expected
                    np.testing.assert_allclose(choices[(arm, seed)]['candidate_validation_score'], calculated['selection_score'])
                selected_path = OUTPUT / f'{arm}_selected_{seed}_{split}.parquet'
                source = directory / f'ROS_10_{seed}_{split}.parquet' if choices[(arm, seed)]['ratio'] else BASE / f'air_met_LSTM_{seed}_{split}.parquet'
                assert fingerprint(selected_path) == fingerprint(source)
                sf = pd.read_parquet(selected_path).reset_index(drop=True)
                for variant, frame in [('fixed10', f), ('selected', sf)]:
                    frames[(arm, variant, seed, split)] = frame
                    rows.append(dict(method=arm, variant=variant, seed=str(seed), split=split, **score(frame.y, frame.prediction)))
                checks.append(dict(arm=arm, seed=seed, split=split, n=len(f), max_prediction_difference=float(np.max(abs(p - f.prediction.to_numpy())))))
            del model
            torch.cuda.empty_cache()
            print(f'PASS {arm} seed={seed}: anchors, checkpoint, both full splits, selection', flush=True)
    for arm in ARMS:
        for variant in ['fixed10', 'selected']:
            for split in ['validation', 'development_test']:
                f = ensemble([frames[(arm, variant, seed, split)] for seed in SEEDS])
                f.to_parquet(OUTPUT / f'{arm}_{variant}_ensemble_{split}.parquet', index=False)
                frames[(arm, variant, 'ensemble', split)] = f
                rows.append(dict(method=arm, variant=variant, seed='ensemble', split=split, **score(f.y, f.prediction)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT / 'metrics.csv', index=False)
    means = metrics.loc[metrics.seed.ne('ensemble')].groupby(['method', 'variant', 'split'])[['RMSE', 'RMSE_high', 'MAE']].agg(['mean', 'std'])
    means.columns = ['_'.join(c) for c in means.columns]
    means.reset_index().to_csv(OUTPUT / 'seed_mean_std.csv', index=False)
    intervals = []
    for variant in ['fixed10', 'selected']:
        for a, b in [('GRID_DAY', 'ROW'), ('EPISODE', 'ROW'), ('EPISODE', 'GRID_DAY')]:
            for result in paired_blocks(frames[(a, variant, 'ensemble', 'development_test')], frames[(b, variant, 'ensemble', 'development_test')]):
                intervals.append(dict(variant=variant, comparison=f'{a} - {b}', **result))
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(OUTPUT / 'paired_intervals.csv', index=False)
    references = {
        'Ordinary': ROOT / 'results/national_comparison_v1/matched_air_met_LSTM_development_test_ensemble.parquet',
        'Fixed_weighted': ROOT / 'results/national_comparison_v1/matched_air_met_LSTM_weighted_development_test_ensemble.parquet',
        'LDS': ROOT / 'results/national_lds_v1/LDS_ensemble_development_test.parquet',
        'GAN_v2': ROOT / 'results/national_gan_v2/GAN_selected_ensemble_development_test.parquet'}
    comparison, evaluation_frames = [], {}
    for method, path in references.items():
        f = pd.read_parquet(path).reset_index(drop=True)
        aligned(f, frames[('ROW', 'fixed10', 'ensemble', 'development_test')])
        evaluation_frames[method] = f
        comparison.append(dict(method=method, variant='reference', **score(f.y, f.prediction)))
    for arm in ARMS:
        for variant in ['fixed10', 'selected']:
            f = frames[(arm, variant, 'ensemble', 'development_test')]
            comparison.append(dict(method=arm, variant=variant, **score(f.y, f.prediction)))
            evaluation_frames[f'{arm}_{variant}'] = f
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(OUTPUT / 'comparison_metrics.csv', index=False)
    station_records, macro_records = [], []
    for method, f in evaluation_frames.items():
        error = f.prediction.to_numpy(dtype='float64') - f.y.to_numpy(dtype='float64')
        errors = pd.DataFrame({'station':f.station, 'square':error**2, 'absolute':abs(error), 'high':f.y.gt(75)})
        all_stations = errors.groupby('station').agg(n=('square', 'size'), MSE=('square', 'mean'), MAE=('absolute', 'mean'))
        high_stations = errors.loc[errors.high].groupby('station').agg(n_high=('square', 'size'), MSE_high=('square', 'mean'))
        per_station = all_stations.join(high_stations)
        per_station['RMSE'] = np.sqrt(per_station.MSE)
        per_station['RMSE_high'] = np.sqrt(per_station.MSE_high)
        for r in per_station.reset_index().to_dict('records'):
            station_records.append(dict(method=method, **r))
        macro_records.append(dict(method=method, stations=len(per_station), stations_with_high=len(high_stations),
            mean_station_RMSE=float(per_station.RMSE.mean()), mean_station_MAE=float(per_station.MAE.mean()),
            mean_high_station_RMSE=float(per_station.RMSE_high.mean())))
    pd.DataFrame(station_records).to_csv(OUTPUT / 'per_station_metrics.csv', index=False)
    macro = pd.DataFrame(macro_records)
    macro.to_csv(OUTPUT / 'station_macro_metrics.csv', index=False)
    evaluation_index = study.index.loc[study.index.split.eq('development_test')].reset_index(drop=True)
    first = next(iter(evaluation_frames.values()))
    assert first[['station', 'target_date']].equals(evaluation_index[['station', 'target_date']])
    y = first.y.to_numpy(dtype='float64')
    previous = study.raw[evaluation_index.target_date_index.to_numpy()-1, evaluation_index.station_index.to_numpy(), 0]
    stage = stages(y, previous)
    threshold = json.loads((AUDIT / 'metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    stage_records = []
    masks = {g: stage == g for g in ['onset', 'persistent_high', 'ordinary', 'recovery']}
    masks.update(onset_above150=(stage == 'onset') & (y > 150),
        persistent_above150=(stage == 'persistent_high') & (y > 150),
        rapid_rise_high=(y > 75) & (y-previous > threshold))
    for method, f in evaluation_frames.items():
        for group, mask in masks.items():
            stage_records.append(dict(method=method, group=group, **metric(y[mask], f.prediction.to_numpy()[mask])))
    stage_table = pd.DataFrame(stage_records)
    stage_table.to_csv(OUTPUT / 'stage_metrics.csv', index=False)
    # Scientific artifacts use conventional matplotlib, with explicit labels and units status in report.
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in comparison.loc[comparison.variant.ne('selected')].itertuples(index=False):
        ax.scatter(r.RMSE, r.RMSE_high, s=65, marker='o' if r.variant != 'fixed10' else 'x',
            label=r.method + (' fixed10' if r.variant == 'fixed10' else ''))
    ax.set(xlabel='Overall RMSE', ylabel='RMSE for target PM2.5 > 75', title='2023 development: three-seed ensembles')
    ax.grid(alpha=.25)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT / 'counting_unit_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    for i, seed in enumerate(SEEDS):
        for j, arm in enumerate(ARMS):
            h = pd.read_csv(OUTPUT / arm / f'ROS_10_{seed}_history.csv')
            best = json.loads((OUTPUT / arm / f'ROS_10_{seed}.json').read_text(encoding='utf-8'))['best_epoch']
            axes[i, j].plot(h.epoch, h.selection_score, label='Validation selection score')
            axes[i, j].axvline(best, color='grey', linestyle='--', alpha=.7)
            axes[i, j].set_title(f'{arm}, seed {seed}')
            axes[i, j].grid(alpha=.2)
            if i == 2: axes[i, j].set_xlabel('Epoch')
            if j == 0: axes[i, j].set_ylabel('(RMSE + high RMSE) / 2')
    fig.suptitle('2022 validation trajectories; dashed line = retained checkpoint')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'validation_learning_curves.png', dpi=180)
    plt.close(fig)
    core = intervals.loc[intervals.variant.eq('fixed10') & intervals.comparison.eq('EPISODE - ROW') & intervals.block_days.eq(14)]
    conclusions = []
    for r in core.itertuples(index=False):
        group = '整体' if r.group == 'overall' else '>75子集'
        result = '区间支持误差下降' if r.ci_high < 0 else ('区间支持误差上升' if r.ci_low > 0 else '区间跨零，未显示稳定差异')
        conclusions.append(f'{group}：固定10% EPISODE−ROW RMSE差值 {r.delta_RMSE:+.4f}，14日块95%区间[{r.ci_low:+.4f}, {r.ci_high:+.4f}]，{result}。')
    report = '# 全国事件计数采样对照结果\n\n'
    report += '本轮完成9次真实重复采样预测器拟合，不训练新GAN。检验的是相同扩充预算下计数单位是否影响预测；不能把重复采样结果归因于生成器，也不能据此保证创新性。全部真实训练数据参与，每种子额外199,248条高污染行；候选池一致，固定10%及验证选0/10%两套结果都报告。\n\n'
    report += f'训练候选{counts["high_candidate_rows"]:,}站点日，网格日{counts["grid_day_units"]:,}；有效网格过程{counts["eligible_grid_episode_units"]:,}，回退站点过程{counts["fallback_station_episode_units"]:,}，总采样单位{counts["episode_total_units"]:,}。回退覆盖{counts["fallback_rows"]:,}条行，防止孤立站点高值被网格中位数过滤。该混合代理不是全国独立物理事件计数。\n\n'
    report += '\n\n'.join(conclusions) + '\n\n三种子2023开发集集成：\n\n' + comparison[['method', 'variant', 'n', 'n_high', 'RMSE', 'RMSE_high', 'MAE', 'bias_high']].round(4).to_markdown(index=False)
    report += '\n\n![固定预算与背景参考的误差权衡](counting_unit_comparison.png)\n'
    report += '\n\n验证选择（只用2022）：\n\n' + pd.DataFrame(selection['choices']).round(4).to_markdown(index=False)
    report += '\n\n抽样组成（目标依赖阶段只作训练审计，未输入预测器）：\n\n' + summary.drop(columns=['anchors_sha256']).round(4).to_markdown(index=False)
    report += '\n\n固定10%同预算对照，14日日期块配对区间：\n\n' + intervals.loc[intervals.variant.eq('fixed10') & intervals.block_days.eq(14)].round(4).to_markdown(index=False)
    report += '\n\n每站点等权宏平均（先算站点RMSE再平均；高值宏平均仅包括存在高值样本的站点，不是总体RMSE）：\n\n' + macro.round(4).to_markdown(index=False)
    report += '\n\n单模型三种子均值/标准差（不是集成误差）：\n\n' + means.loc[(slice(None), 'fixed10', 'development_test'), :].round(4).to_markdown()
    report += '\n\n起涨>150与快速上升的开发性诊断：\n\n' + stage_table.loc[stage_table.group.isin(['onset_above150', 'rapid_rise_high'])].round(4).to_markdown(index=False)
    report += '\n\n训练2015–2021、验证2022；本轮九个候选全部训练完并写盘选择后才预测2023，但2023此前已被查看，因此仍是开发性评估。统计区间保留同日期所有站点并按日历7/14/28日成块抽样；不证明站点独立，也不代替未见时期或地区确认。气象时间/单位关联仍为provisional，RMSE采用原数据浓度数值。旧ROS使用较小代表池，与本轮完整候选池不同，未作为本轮主要因果对照。\n\n'
    report += '下一步须根据本轮同预算差异确定是否保留事件分配，再做训练期时间交叉拟合与条件增量生成及逐项消融。阶段误差不用于2023驱动的训练配额；物理公式尚未确认，不加入DI/RI/PDE项。计数单位改变也会改变站点、季节及标签分布，当前归因只限于整个采样机制；不能单独声称某个物理因素导致收益。\n\n18次全量验证/开发预测重载、9组锚点复算、选择规则及源文件指纹核验通过，详情见verification.json。\n'
    (OUTPUT / '全国事件采样对照报告.md').write_text(report, encoding='utf-8')
    write_json(OUTPUT / 'verification.json', dict(status='passed', full_prediction_reload=checks,
        anchor_reconstruction=9, selection_rule_checks=9, metric_rows=len(metrics),
        verifier_sha256=fingerprint(__file__), source_lock_verified=True, base_input_sha256=checked_inputs))
    print(comparison[['method', 'variant', 'RMSE', 'RMSE_high']].to_string(index=False))
    print(core.to_string(index=False))


if __name__ == '__main__': main()
