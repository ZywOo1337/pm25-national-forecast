import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import ROOT, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='pilot_v1')
    args = parser.parse_args()
    out = ROOT / 'results' / args.run_name
    config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    assert config['status'] == 'complete', 'Cannot report an incomplete run'
    assert hashlib.sha256((ROOT / 'src/run_experiments.py').read_bytes()).hexdigest() == config['code_sha256'], 'Training code changed since run'
    snapshot = out / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for source in list((ROOT / 'src').glob('*.py')) + [ROOT / 'README.md', ROOT / 'run.ps1', ROOT / 'environment.txt']:
        shutil.copy2(source, snapshot / source.name)
    results = pd.read_csv(out / 'metrics.csv')
    # Independently recompute every stored metric from its prediction file.
    for row in results.to_dict('records'):
        path = out / row['city'] / str(row['seed']) / f"{row['method']}_{row['split']}.csv"
        pred = pd.read_csv(path, parse_dates=['origin_date', 'target_date'])
        assert (pred.target_date - pred.origin_date == pd.Timedelta(days=1)).all()
        assert not pred.target_date.duplicated().any()
        for key, value in metrics(pred.observed, pred.predicted).items():
            assert np.isclose(row[key], value, rtol=1e-8, atol=1e-8), (path, key)
    cities = ['changsha', 'zhuzhou', 'xiangtan']
    names = {'changsha': '长沙', 'zhuzhou': '株洲', 'xiangtan': '湘潭'}
    methods = ['Persistence', 'Mean7', 'Ridge', 'RF', 'HistGB', 'RF_weighted', 'RF_oversample', 'RF_cWGAN']
    tested = results[results.split == 'test']
    average = tested.groupby(['city', 'method']).mean(numeric_only=True)
    spread = tested.groupby(['city', 'method']).std(numeric_only=True)
    annual_rows = []
    for city in cities:
        raw = pd.read_csv(ROOT / 'data' / f'{city}.csv', parse_dates=['date'])
        for year, frame in raw.groupby(raw.date.dt.year):
            observed = frame['PM2.5'].dropna()
            annual_rows.append({'city': city, 'year': year, 'calendar_rows': len(frame),
                'observed_pm25': len(observed), 'missing_pm25': int(frame['PM2.5'].isna().sum()),
                'above75': int((observed > 75).sum()), 'fraction_above75': float((observed > 75).mean()),
                'mean_pm25': float(observed.mean()), 'maximum_pm25': float(observed.max())})
    pd.DataFrame(annual_rows).to_csv(out / 'annual_data_audit.csv', index=False)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
    for i, city in enumerate(cities):
        for j, metric in enumerate(['RMSE', 'RMSE_above75']):
            ax = axes[i, j]
            means = [average.loc[(city, m), metric] for m in methods]
            errors = [spread.loc[(city, m), metric] for m in methods]
            colors = ['#A5ADBA'] * 2 + ['#557DA5'] * 3 + ['#D39D44'] * 2 + ['#3B8C7A']
            ax.barh(methods, means, xerr=errors, color=colors, capsize=3)
            ax.invert_yaxis()
            ax.set_title(f'{city.title()} | {"All days" if j == 0 else "Observed PM2.5 > 75"}')
            ax.set_xlabel('RMSE (source concentration units; lower is better)')
            ax.grid(axis='x', alpha=.2)
            ax.set_axisbelow(True)
    fig.suptitle('Next-day PM2.5 | test 2023-2025 | mean and SD across 3 seeds', fontsize=15)
    fig.savefig(out / 'model_comparison.png', dpi=160)
    plt.close(fig)
    # Fix calendar year and choose plotted model on validation, never on test.
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    chosen = {}
    for ax, city in zip(axes, cities):
        val = results[(results.city == city) & (results.split == 'validation')]
        method = val.groupby('method').selection_score.mean().idxmin()
        chosen[city] = method
        p = pd.read_csv(out / city / '42' / f'{method}_test.csv', parse_dates=['target_date'])
        p = p[p.target_date.dt.year == 2024]
        ax.plot(p.target_date, p.observed, color='#333333', lw=1, label='Observed')
        ax.plot(p.target_date, p.predicted, color='#397B9E', lw=1, alpha=.9, label=method)
        ax.axhline(75, color='#AE7430', ls='--', lw=.8)
        ax.set_title(f'{city.title()} | validation-selected method, seed 42 | 2024')
        ax.set_ylabel('PM2.5')
        ax.legend(loc='upper right')
    fig.savefig(out / 'forecasts_2024.png', dpi=160)
    plt.close(fig)
    counts = pd.read_csv(out / 'split_counts.csv')
    lines = ['# 长株潭次日 PM2.5 第一轮实验结果', '',
             '本轮已完成三个城市、三个随机种子的基线与样本扩充实验。所有数值由新代码实际运行产生；已逐文件重算指标并核对日期。', '',
             '## 实验设置', '',
             '目标为下一自然日日均 PM2.5；训练截至 2020 年，验证为 2021–2022 年，测试为 2023 年至 2025-02-28。输入只取预测原点当天及过去的信息。目标缺失不填补。', '',
             '高浓度子集定义为真实目标 >75。模型与扩充量通过验证集上整体 RMSE 和高浓度 RMSE 的均值选择。表中为三个种子的均值，完整标准差见 summary.csv。', '',
             '| 城市 | 训练样本 | 验证样本 | 测试样本 | 测试高浓度样本 |',
             '|---|---:|---:|---:|---:|']
    for city in cities:
        c = counts[counts.city == city].set_index('split')
        lines.append(f'| {names[city]} | {c.loc["train", "n"]} | {c.loc["validation", "n"]} | {c.loc["test", "n"]} | {c.loc["test", "n_above75"]} |')
    lines += ['', '## 测试集结果', '', '| 城市 | 方法 | RMSE | MAE | 高浓度 RMSE | 高浓度召回率 |', '|---|---|---:|---:|---:|---:|']
    for city in cities:
        for method in methods:
            r = average.loc[(city, method)]
            lines.append(f'| {names[city]} | {method} | {r.RMSE:.2f} | {r.MAE:.2f} | {r.RMSE_above75:.2f} | {r.recall_above75:.1%} |')
    lines += ['', '## 本轮可以支持的结论', '']
    for city in cities:
        base, gan = average.loc[(city, 'RF')], average.loc[(city, 'RF_cWGAN')]
        delta_all = 100 * (gan.RMSE / base.RMSE - 1)
        delta_high = 100 * (gan.RMSE_above75 / base.RMSE_above75 - 1)
        lines.append(f'- {names[city]}：GAN 扩充相对固定 RF 的整体 RMSE 变化 {delta_all:+.2f}%，高浓度 RMSE 变化 {delta_high:+.2f}%。负数为误差下降，正数为误差上升。')
    lines += ['', '以上是本轮独立留出期的观测差异，尚未检验统计显著性，不能仅因数值变小就宣称方法有效。加权和重复采样作为低成本对照一并报告。']
    lines += ['', '## GAN 扩充是否被验证集选中', '', '| 城市 | 随机种子 | 选择扩充倍数 | 候选接受数 / 10000 |', '|---|---:|---:|---:|']
    for row in tested[tested.method == 'RF_cWGAN'].to_dict('records'):
        params = json.loads(row['parameters'])
        lines.append(f'| {names[row["city"]]} | {row["seed"]} | {params["ratio"]} | {params["accepted"]} |')
    lines += ['', '0 倍表示验证集拒绝了本轮 GAN 扩充，最终使用原始 RF。不能把该行与 RF 相同的结果解释成 GAN 有效。', '',
              '## 解释边界', '',
              '- 第一轮条件 GAN 是滞后特征表格生成基线，尚不包含 LSTM、自适应聚类或物理化学约束，不能作为完整大创方法的验证。',
              '- 原始真实高值全部保留；没有使用旧项目处理表或结果。',
              '- 气象数据的实际发布时间和来源仍待确认。本轮为回顾性实验，默认截至原点当天的气象值可用。',
              '- 三个种子仅评估训练随机性；尚未做跨年份滚动验证或时间块置信区间。',
              '- 本轮测试结果已被查看；后续若据此改变方法，需要独立的最终确认设计。', '',
              '## 运行与校验', '',
              f'- 运行耗时：{config["elapsed_seconds"] / 60:.1f} 分钟。',
              f'- 指标记录：{len(results)} 条，逐日预测文件全部重新计算核验通过。',
              '- 时间因果性、缺日处理、缺失标签、目标日期划分和事件指标共 5 项自动检查通过。',
              '- 硬件：RTX 4060 Laptop 8 GB，CPU Ryzen 9 7940HX，约 16 GB 内存。', '',
              '![模型比较](model_comparison.png)', '', '![2024年预测曲线](forecasts_2024.png)', '',
              '方法依据：[WGAN-GP](https://arxiv.org/abs/1704.00028)、[训练与测试预处理隔离](https://scikit-learn.org/1.7/common_pitfalls.html)。']
    (out / '实验结果.md').write_text('\n'.join(lines), encoding='utf-8')
    (out / 'verification.json').write_text(json.dumps({'metric_rows_verified': len(results),
        'all_predictions_match_metrics': True, 'validation_selected_plot_models': chosen}, indent=2), encoding='utf-8')
    print(tested.groupby(['city', 'method'])[['RMSE', 'RMSE_above75', 'recall_above75']].mean().round(3).to_string())
    print('REPORT', out / '实验结果.md')


if __name__ == '__main__':
    main()
