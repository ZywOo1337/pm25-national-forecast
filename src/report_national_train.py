"""Recompute persisted metrics and paired date-block uncertainty, without model selection."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_train import ROOT, score

def intervals(left, right, repetitions=2000):
    """Paired circular 14-day bootstrap; keep every station of a sampled day together."""
    assert left[['station','target_date']].equals(right[['station','target_date']])
    np.testing.assert_array_equal(left.y, right.y)
    rows=[]
    for group in ['overall','high']:
        f=left[['target_date','y']].copy()
        valid=np.ones(len(f),dtype=bool) if group=='overall' else f.y.to_numpy()>75
        f['left_sse']=np.where(valid,(left.prediction.to_numpy()-f.y.to_numpy())**2,0)
        f['right_sse']=np.where(valid,(right.prediction.to_numpy()-f.y.to_numpy())**2,0)
        f['n']=valid.astype('int64')
        daily=f.groupby('target_date')[['left_sse','right_sse','n']].sum()
        days=pd.date_range(f.target_date.min(),f.target_date.max(),freq='D')
        values=daily.reindex(days,fill_value=0).to_numpy()
        rng=np.random.default_rng(2026)
        starts=rng.integers(0,len(days),size=(repetitions,int(np.ceil(len(days)/14))))
        indices=((starts[:,:,None]+np.arange(14))%len(days)).reshape(repetitions,-1)[:,:len(days)]
        sums=values[indices].sum(axis=1)
        deltas=np.sqrt(sums[:,0]/sums[:,2])-np.sqrt(sums[:,1]/sums[:,2])
        total=values.sum(axis=0)
        rows.append(dict(group=group,delta_RMSE=float(np.sqrt(total[0]/total[2])-np.sqrt(total[1]/total[2])),
                         ci_low=float(np.quantile(deltas,.025)),ci_high=float(np.quantile(deltas,.975))))
    return rows

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='national_lstm_v2'); args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    config=json.loads((output/'config.json').read_text(encoding='utf-8'))
    assert config['status']=='complete'
    metrics=pd.read_csv(output/'metrics.csv')
    for row in metrics.itertuples():
        frame=pd.read_parquet(output/f'{row.method}_{row.seed}_{row.split}.parquet')
        recalculated=score(frame.y,frame.prediction)
        for key,value in recalculated.items():
            np.testing.assert_allclose(value,getattr(row,key),rtol=1e-9,atol=1e-9)
    seeds=config['arguments']['seeds']
    comparisons=[]
    for seed in seeds:
        ordinary=pd.read_parquet(output/f'LSTM_{seed}_development_test.parquet')
        weighted=pd.read_parquet(output/f'LSTM_weighted_{seed}_development_test.parquet')
        persistence=pd.read_parquet(output/'Persistence_0_development_test.parquet')
        for name,a,b in [('LSTM - Persistence',ordinary,persistence),('Weighted - Persistence',weighted,persistence),('Weighted - LSTM',weighted,ordinary)]:
            for result in intervals(a,b): comparisons.append(dict(comparison=name,seed=seed,**result))
    uncertainty=pd.DataFrame(comparisons)
    uncertainty.to_csv(output/'paired_date_block_intervals.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    summaries=[]
    for seed in seeds:
        for method in ['LSTM','LSTM_weighted']:
            history=pd.read_csv(output/f'{method}_{seed}_history.csv')
            for ax,column in zip(axes,['train_normalized_loss','RMSE','RMSE_high']):
                ax.plot(history.epoch,history[column],label=f'{method} {seed}')
                ax.set_xlabel('Epoch'); ax.grid(alpha=.25)
            summaries.append(dict(method=method,seed=seed,epochs=len(history),mean_epoch_seconds=history.seconds.mean(),
                                  peak_allocated_mb=history.gpu_peak_allocated_mb.max()))
    for ax,title in zip(axes,['Training objective (different weights)','Validation RMSE','Validation high-PM2.5 RMSE']): ax.set_title(title)
    axes[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(output/'learning_curves.png',dpi=180); plt.close(fig)
    report=(output/'全国首轮训练结果.md').read_text(encoding='utf-8')
    if args.run_name != 'national_lstm_v2':
        report=report.replace('全国空气输入 LSTM 首轮实验','全国空气输入 LSTM 补充种子实验')
        report=report.replace('首轮固定种子结果不提供训练随机性或时间泛化置信区间；',
                              '本运行种子为 '+', '.join(map(str,seeds))+'；与首轮 seed=42 的联合三种子汇总另见全国多种子与气象对照报告。')
    marker='\n## 复核、资源与不确定性\n'
    report=report.split(marker)[0]+marker+'\n'+pd.DataFrame(summaries).round(3).to_markdown(index=False)
    report+='\n\n全部 '+str(len(metrics))+' 行指标已从保存的逐条预测独立复算。以下是 2023 年开发性评估的配对 RMSE 差值；负数表示比较左侧误差较低。以日期为单位同步重采样所有站点，循环 14 日块、2,000 次，给出 95% 百分位区间。该区间仅描述当前年份及当前已训练模型下的时间抽样不确定性，不覆盖随机种子、跨年或未见地区差异；块长敏感性尚未分析。\n\n'+uncertainty.round(4).to_markdown(index=False)
    report+='\n\n训练曲线见 [learning_curves.png](learning_curves.png)。两模型训练目标的样本权重不同，因此训练损失数值不能直接横向比较。所有样本级预测均保存为 parquet，可按站点、季节与污染过程继续分组审查。\n'
    (output/'全国首轮训练结果.md').write_text(report,encoding='utf-8')
    (output/'metrics_verification.json').write_text(json.dumps(dict(status='passed',recomputed_rows=len(metrics),bootstrap_repetitions=2000,block_days=14),indent=2),encoding='utf-8')
    print(metrics.to_string(index=False)); print(uncertainty.to_string(index=False))

if __name__=='__main__': main()
