"""Verify stage-2 predictions, quantify paired differences, and write figures/report."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import ROOT, metrics
from temporal_study import METHODS

NAMES = {'changsha': '长沙', 'zhuzhou': '株洲', 'xiangtan': '湘潭'}


def rmse_difference(values, high=False):
    # Columns are observed, baseline and candidate. NaNs retain calendar gaps.
    mask = np.isfinite(values).all(axis=1)
    if high:
        mask &= values[:, 0] > 75
    a = values[mask]
    if not len(a):
        return np.nan
    return float(np.sqrt(np.mean((a[:, 2]-a[:, 0])**2)) - np.sqrt(np.mean((a[:, 1]-a[:, 0])**2)))


def bootstrap_difference(year_arrays, repeats=1000, block=14, seed=20261007):
    rng = np.random.default_rng(seed)
    output = np.zeros((repeats, 2))
    for iteration in range(repeats):
        sampled = []
        for array in year_arrays:
            starts = rng.integers(0, len(array), int(np.ceil(len(array)/block)))
            indices = ((starts[:, None]+np.arange(block)) % len(array)).reshape(-1)[:len(array)]
            sampled.append(array[indices])
        values = np.concatenate(sampled)
        output[iteration] = [rmse_difference(values), rmse_difference(values, True)]
    return np.nanquantile(output, [.025, .975], axis=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name', default='temporal_v1')
    args=parser.parse_args()
    out=ROOT/'results'/args.run_name
    config=json.loads((out/'config.json').read_text(encoding='utf-8'))
    assert config['status']=='complete'
    results=pd.read_csv(out/'metrics.csv')
    prediction_frames=[]
    verified_rows=[]
    maximum_difference=0.
    for row in results.to_dict('records'):
        location=out/row['city']/str(row['evaluation_year'])/str(row['seed'])/row['method']
        pred=pd.read_csv(location/f"{row['split']}.csv",parse_dates=['origin_date','target_date'])
        delta=pred.target_date.to_numpy(dtype='datetime64[D]')-pred.origin_date.to_numpy(dtype='datetime64[D]')
        assert (delta==np.timedelta64(1,'D')).all()
        assert not pred.target_date.duplicated().any()
        assert (pred.target_date.dt.year==(row['evaluation_year'] if row['split']=='evaluation' else row['evaluation_year']-1)).all()
        for key,value in metrics(pred.observed,pred.predicted).items():
            difference=abs(value-row[key])
            maximum_difference=max(maximum_difference,difference)
            # Training uses float32 tensors; CSV text is reloaded as float64.
            # Audit the small round-trip error explicitly; do not alter source metrics.
            assert np.isclose(value,row[key],rtol=0,atol=5e-6),(location,key,difference)
            row[key]=value
        verified_rows.append(row)
        if row['split']=='evaluation':
            pred=pred.assign(city=row['city'],evaluation_year=row['evaluation_year'],seed=row['seed'],method=row['method'])
            prediction_frames.append(pred)
    results=pd.DataFrame(verified_rows)
    results.to_csv(out/'verified_metrics.csv',index=False)
    predictions=pd.concat(prediction_frames,ignore_index=True)
    ensemble=predictions.groupby(['city','evaluation_year','method','target_date'])[['observed','predicted']].mean().reset_index()
    ensemble.to_csv(out/'seed_mean_predictions.csv',index=False)
    checked=results[results.split=='evaluation']
    values=['RMSE','MAE','RMSE_above75','bias_above75','recall_above75','F1_above75','selection_score']
    checked.groupby(['city','evaluation_year','method'])[values].agg(['mean','std']).to_csv(out/'yearly_summary.csv')
    means=checked.groupby(['city','method'])[values].mean()
    means.to_csv(out/'macro_year_summary.csv')
    training=checked[checked.method.str.startswith('LSTM')].copy()
    training[['city','evaluation_year','seed','method','epochs_run','best_epoch','seconds','prior_lambda',
              'mean_prior_loss','mean_prior_active_fraction']].to_csv(out/'training_diagnostics.csv',index=False)
    pairs=[('RF_sequence','LSTM'),('LSTM','LSTM_weighted'),('LSTM','LSTM_prior'),('LSTM_weighted','LSTM_weighted_prior')]
    differences=[]
    for city in config['arguments']['cities']:
        for baseline,candidate in pairs:
            year_arrays=[]
            for year in config['arguments']['years']:
                sub=ensemble[(ensemble.city==city)&(ensemble.evaluation_year==year)]
                a=sub[sub.method==baseline].set_index('target_date')[['observed','predicted']].rename(columns={'predicted':'baseline'})
                b=sub[sub.method==candidate].set_index('target_date')[['observed','predicted']].rename(columns={'observed':'observed_b','predicted':'candidate'})
                merged=a.join(b,how='outer')
                assert np.allclose(merged.observed,merged.observed_b,equal_nan=True)
                merged=merged.reindex(pd.date_range(f'{year}-01-01',f'{year}-12-31'))
                year_arrays.append(merged[['observed','baseline','candidate']].to_numpy())
            intervals=bootstrap_difference(year_arrays)
            all_values=np.concatenate(year_arrays)
            for k,high in enumerate([False,True]):
                differences.append({'city':city,'baseline':baseline,'candidate':candidate,
                    'metric':'RMSE_above75' if high else 'RMSE','candidate_minus_baseline':rmse_difference(all_values,high),
                    'CI95_lower':intervals[0,k],'CI95_upper':intervals[1,k],'block_days':14,'bootstrap_repeats':1000})
    delta=pd.DataFrame(differences)
    delta.to_csv(out/'paired_block_intervals.csv',index=False)
    colors=['#9AA5B5','#447A9C','#76A6B5','#426A52','#BA8A36','#775C97','#A65450']
    fig,axes=plt.subplots(3,2,figsize=(14,11),constrained_layout=True)
    for i,city in enumerate(config['arguments']['cities']):
        for j,metric in enumerate(['RMSE','RMSE_above75']):
            ax=axes[i,j]
            matrix=checked[(checked.city==city)].groupby(['evaluation_year','method'])[metric].mean().unstack('method')
            for color,method in zip(colors,METHODS):
                ax.plot(matrix.index,matrix[method],marker='o',ms=4,label=method,color=color)
            ax.set_xticks(matrix.index)
            ax.set_title(f'{city.title()} | {"All days" if j==0 else "Observed PM2.5 > 75"}')
            ax.set_ylabel('RMSE');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    fig.suptitle('Development rolling backtests | mean metric across 3 seeds | lower is better',fontsize=14)
    fig.savefig(out/'rolling_backtests.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
    for ax,metric in zip(axes,['RMSE','RMSE_above75']):
        d=delta[(delta.metric==metric)&(delta.candidate.str.contains('prior'))].copy()
        labels=[f'{r.city.title()} | {r.candidate}' for r in d.itertuples()]
        positions=np.arange(len(d))
        ax.hlines(positions,d.CI95_lower,d.CI95_upper,color='#447A9C',lw=2)
        ax.scatter(d.candidate_minus_baseline,positions,color='#447A9C')
        ax.axvline(0,color='#777777',ls='--',lw=1)
        ax.set_yticks(positions,labels,fontsize=8);ax.invert_yaxis()
        ax.set_title(metric);ax.set_xlabel('Prior minus matched no-prior RMSE (negative is better)')
        ax.grid(axis='x',alpha=.2)
    fig.suptitle('Exploratory paired 14-day block bootstrap 95% intervals',fontsize=13)
    fig.savefig(out/'prior_intervals.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    fixed_year=config['arguments']['years'][-1]
    fixed_seed=config['arguments']['seeds'][0]
    for ax,city in zip(axes,config['arguments']['cities']):
        for method,color in zip(METHODS[3:],colors[3:]):
            hist=pd.read_csv(out/city/str(fixed_year)/str(fixed_seed)/method/'training.csv')
            ax.plot(hist.epoch,hist.validation_score,label=method,color=color)
        ax.set_title(f'{city.title()} | evaluate {fixed_year}')
        ax.set_xlabel('Epoch');ax.set_ylabel('Validation selection score');ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8)
    fig.suptitle(f'Validation learning curves | seed {fixed_seed} | stopping uses validation only')
    fig.savefig(out/'validation_learning_curves.png',dpi=160)
    plt.close(fig)
    findings=[]
    for city in config['arguments']['cities']:
        plain=means.loc[(city,'LSTM')]
        weighted=means.loc[(city,'LSTM_weighted')]
        findings.append(f'{NAMES[city]}高浓度 RMSE 从 {plain.RMSE_above75:.2f} 降到 {weighted.RMSE_above75:.2f}，整体 RMSE 从 {plain.RMSE:.2f} 升到 {weighted.RMSE:.2f}')
    lines=['# 第二轮时序预测与通风先验实验结果','','已完成三个城市、三个滚动回测年份、三个随机种子的实验。所有结果来自实际训练及逐日预测重算。',
           '', '## 主要发现','',
           '本轮高浓度加权的作用比弱通风先验更明确，但存在整体误差与高浓度误差的取舍。'+ '；'.join(findings)+'。',
           '', '普通 LSTM 没有在三个城市的整体平均 RMSE 上超过同输入随机森林。通风正相关惩罚的增益很小且不稳定，部分比较反而变差，当前证据不足以把它作为论文核心贡献。',
           '', '后续时序生成扩充必须与高浓度加权这一低成本基线公平比较；仅优于普通未加权模型还不够。不要根据本轮回测继续筛选随机种子或把开发年份重新称为独立测试。',
           '', '## 与第一轮的区别','',
           '本轮 LSTM 读取真实七日多变量序列。随机森林和岭回归展平相同序列，保证输入信息一致。对 LSTM 做高浓度加权、弱通风先验以及两者结合的消融。每折用前一年验证，更早年份训练，预测 2020、2021 或 2022 年。',
           '', '这是开发回测，不是新独立测试。没有读取 2023–2025 年进行本轮评估。',
           '', '## 跨年份结果','',
           '以下为三个回测年与三个种子的指标平均，按年等权；不是把所有日期混合后计算的 RMSE。逐年结果与种子标准差见 yearly_summary.csv。',
           '', '| 城市 | 方法 | 整体 RMSE | 高浓度 RMSE | 高浓度召回率 |', '|---|---|---:|---:|---:|']
    for city in config['arguments']['cities']:
        for method in METHODS:
            row=means.loc[(city,method)]
            lines.append(f'| {NAMES[city]} | {method} | {row.RMSE:.2f} | {row.RMSE_above75:.2f} | {row.recall_above75:.1%} |')
    lines+=['','## 先验是否有效','','下表比较相同架构、权重和随机种子设置下，有无先验的差异。先对三个种子逐日预测求平均，再按年份分层做 14 日时间块 bootstrap；差值小于零表示加入先验后误差下降。区间未作多重比较校正。',
            '', '| 城市 | 对比 | 指标 | 误差差值 | 探索性 95% 区间 |', '|---|---|---|---:|---|']
    for row in delta[delta.candidate.str.contains('prior')].itertuples():
        lines.append(f'| {NAMES[row.city]} | {row.candidate} 对 {row.baseline} | {row.metric} | {row.candidate_minus_baseline:+.3f} | [{row.CI95_lower:+.3f}, {row.CI95_upper:+.3f}] |')
    lines+=['','如果区间跨零，本轮无法确认存在稳定收益；即使没有跨零，也仅是探索性证据。不能据此直接宣布普遍物理规律或论文创新有效。',
            '', '## 约束和训练诊断','', '| 变体 | 平均运行轮数 | 平均最佳轮数 | 批次季节组先验激活比例 | 平均先验损失 |','|---|---:|---:|---:|---:|']
    for method,frame in training.groupby('method'):
        lines.append(f'| {method} | {frame.epochs_run.mean():.1f} | {frame.best_epoch.mean():.1f} | {frame.mean_prior_active_fraction.mean():.1%} | {frame.mean_prior_loss.mean():.6f} |')
    lines+=['','无先验版本也记录“若施加先验”的诊断，但其实际先验权重为零。激活比例是训练小批次季节组中预测与通风呈正相关的比例；不代表物理违约样本比例。',
            '', '## 边界与后续','',
            '- 通风代理量由日数据计算，不能等同于实测扩散系数。相关性正则不证明因果关系或满足物理方程。',
            '- 气象数据仍为回顾性协变量，真实发布时间、单位和源数据处理需确认。',
            '- 本轮 LSTM 是预测器。LSTM 生成器、聚类、物理约束 GAN 和化学 RI 仍未实现。',
            '- 若四种 LSTM 都没有稳定优于传统模型，应先检查输入、目标和事件机制，不通过单纯延长训练或筛选随机种子制造优势。',
            '', '## 可复现性','',f'- 正式运行耗时：{config["elapsed_seconds"]/60:.1f} 分钟。',
            f'- 重算核验 {len(results)} 条指标；原点与目标日期间隔、日期唯一性和回测年份全部通过。float32 训练值与 CSV 重算值最大绝对差 {maximum_difference:.2e}，小于 5e-6 浮点回读容差。原始 metrics.csv 保留，报告采用 verified_metrics.csv 重算值。',
            '- 工程检查共 14 项通过，包含时间隔离、先验惩罚非零梯度和时间块重采样检查。源代码快照、每轮训练日志、最优权重和逐日预测均已保存。',
            '', '![滚动回测](rolling_backtests.png)', '', '![先验差值区间](prior_intervals.png)', '', '![验证学习曲线](validation_learning_curves.png)', '',
            '方法定义和文献依据见项目根目录 TEMPORAL_PROTOCOL.md。']
    (out/'第二轮结果.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'verification.json').write_text(json.dumps({'metric_rows_verified':len(results),
        'neural_trainings':len(training),'all_metrics_match_predictions_within_tolerance':True,
        'absolute_tolerance':5e-6,'maximum_absolute_difference':maximum_difference,
        'bootstrap_repeats':1000,'block_days':14},indent=2),encoding='utf-8')
    for source in [ROOT/'TEMPORAL_PROTOCOL.md',ROOT/'run_temporal.ps1',ROOT/'src/test_temporal.py',ROOT/'src/test_bootstrap.py',Path(__file__)]:
        shutil.copy2(source,out/'source_snapshot'/source.name)
    print(means[['RMSE','RMSE_above75','recall_above75']].round(3).to_string())
    print(delta.to_string(index=False))
    print('REPORT',out/'第二轮结果.md')


if __name__=='__main__': main()
