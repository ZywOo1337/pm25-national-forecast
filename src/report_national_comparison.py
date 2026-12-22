"""Fixed three-seed means/ensembles, paired calendar-block comparisons and plots."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_train import ROOT,score

SEEDS=[42,123,2026]
FULL={42:ROOT/'results/national_lstm_v2',123:ROOT/'results/national_air_multiseed_v1',2026:ROOT/'results/national_air_multiseed_v1'}
MATCHED=ROOT/'results/national_matched_v1'
OUTPUT=ROOT/'results/national_comparison_v1'

def load(output,method,seed,split):
    return pd.read_parquet(output/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)

def aligned(a,b):
    assert a[['station','target_date']].equals(b[['station','target_date']])
    np.testing.assert_array_equal(a.y,b.y)

def ensemble(frames):
    for frame in frames[1:]: aligned(frames[0],frame)
    result=frames[0].copy()
    result['prediction']=np.stack([f.prediction.to_numpy(dtype='float64') for f in frames]).mean(axis=0)
    return result

def paired_blocks(left,right):
    aligned(left,right); rows=[]
    y=left.y.to_numpy(dtype='float64')
    a=(left.prediction.to_numpy(dtype='float64')-y)**2
    b=(right.prediction.to_numpy(dtype='float64')-y)**2
    for group,valid in [('overall',np.ones(len(y),dtype=bool)),('high',y>75)]:
        f=pd.DataFrame({'date':left.target_date,'a':np.where(valid,a,0),'b':np.where(valid,b,0),'n':valid.astype('int64')})
        days=pd.date_range(f.date.min(),f.date.max(),freq='D')
        values=f.groupby('date')[['a','b','n']].sum().reindex(days,fill_value=0).to_numpy()
        total=values.sum(axis=0)
        delta=float(np.sqrt(total[0]/total[2])-np.sqrt(total[1]/total[2]))
        for length in [7,14,28]:
            rng=np.random.default_rng(2026)
            starts=rng.integers(0,len(days),size=(2000,int(np.ceil(len(days)/length))))
            indices=((starts[:,:,None]+np.arange(length))%len(days)).reshape(2000,-1)[:,:len(days)]
            sums=values[indices].sum(axis=1); keep=sums[:,2]>0
            differences=np.sqrt(sums[keep,0]/sums[keep,2])-np.sqrt(sums[keep,1]/sums[keep,2])
            rows.append(dict(group=group,block_days=length,delta_RMSE=delta,ci_low=float(np.quantile(differences,.025)),ci_high=float(np.quantile(differences,.975)),valid_bootstrap_repetitions=int(keep.sum())))
    return rows

def main():
    for directory in set(FULL.values())|{MATCHED}:
        assert json.loads((directory/'config.json').read_text(encoding='utf-8'))['status']=='complete'
    assert json.loads((MATCHED/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    for directory in set(FULL.values()):
        assert json.loads((directory/'model_reload_verification.json').read_text(encoding='utf-8'))['status']=='passed'
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows=[]; frames={}; intervals=[]; checks=0
    methods={'full_air':['LSTM','LSTM_weighted'],'matched':['air_LSTM','air_LSTM_weighted','air_met_LSTM','air_met_LSTM_weighted']}
    for scope,names in methods.items():
        for split in ['validation','development_test']:
            base_dir=FULL[42] if scope=='full_air' else MATCHED
            for method in ['Persistence','Mean7']:
                frame=load(base_dir,method,0,split)
                frames[(scope,split,method,0)]=frame
                rows.append(dict(scope=scope,split=split,method=method,seed='reference',**score(frame.y,frame.prediction)))
            for method in names:
                predictions=[]
                for seed in SEEDS:
                    directory=FULL[seed] if scope=='full_air' else MATCHED
                    frame=load(directory,method,seed,split)
                    aligned(frames[(scope,split,'Persistence',0)],frame)
                    original=pd.read_csv(directory/'metrics.csv')
                    record=original.loc[original.method.eq(method)&original.seed.eq(seed)&original.split.eq(split)].iloc[0]
                    calculated=score(frame.y,frame.prediction)
                    for key,value in calculated.items(): np.testing.assert_allclose(value,record[key],rtol=1e-9,atol=1e-9)
                    checks+=1
                    frames[(scope,split,method,seed)]=frame
                    predictions.append(frame)
                    rows.append(dict(scope=scope,split=split,method=method,seed=str(seed),**calculated))
                combined=ensemble(predictions)
                frames[(scope,split,method,'ensemble')]=combined
                combined.to_parquet(OUTPUT/f'{scope}_{method}_{split}_ensemble.parquet',index=False)
                rows.append(dict(scope=scope,split=split,method=method,seed='ensemble',**score(combined.y,combined.prediction)))
    metrics=pd.DataFrame(rows); metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    selected=metrics.loc[metrics.seed.isin([str(s) for s in SEEDS])]
    meanstd=selected.groupby(['scope','split','method'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    meanstd.columns=['_'.join(c) for c in meanstd.columns]; meanstd=meanstd.reset_index()
    meanstd.to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    comparisons={'full_air':[('weighted - ordinary','LSTM_weighted','LSTM'),('ordinary - persistence','LSTM','Persistence')],
                 'matched':[('weather ordinary - air ordinary','air_met_LSTM','air_LSTM'),
                            ('weather weighted - air weighted','air_met_LSTM_weighted','air_LSTM_weighted'),
                            ('air weighted - air ordinary','air_LSTM_weighted','air_LSTM'),
                            ('weather weighted - weather ordinary','air_met_LSTM_weighted','air_met_LSTM')]}
    for scope,pairs in comparisons.items():
        for label,left,right in pairs:
            for seed in SEEDS+['ensemble']:
                a=frames[(scope,'development_test',left,seed)]
                b=frames[(scope,'development_test',right,0 if right=='Persistence' else seed)]
                for record in paired_blocks(a,b): intervals.append(dict(scope=scope,comparison=label,seed=str(seed),**record))
    intervals=pd.DataFrame(intervals); intervals.to_csv(OUTPUT/'paired_block_intervals.csv',index=False)
    # Histories are shown separately for every seed, preserving the early-stop trajectory.
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for column,seed in enumerate(SEEDS):
        for method in methods['matched']:
            history=pd.read_csv(MATCHED/f'{method}_{seed}_history.csv')
            for row,metric in enumerate(['RMSE','RMSE_high']):
                axes[row,column].plot(history.epoch,history[metric],label=method)
                axes[row,column].set_title(f'Seed {seed}: validation {metric}')
                axes[row,column].set_xlabel('Epoch'); axes[row,column].grid(alpha=.25)
    axes[0,0].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUTPUT/'matched_validation_curves.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    display=meanstd.loc[meanstd.scope.eq('matched')&meanstd.split.eq('development_test')]
    for ax,column in zip(axes,['RMSE','RMSE_high']):
        positions=np.arange(len(display))
        ax.bar(positions,display[column+'_mean'],yerr=display[column+'_std'],capsize=4,color=['#4477aa','#66aacc','#cc8844','#eeaa66'])
        ax.set_xticks(positions,['Air','Air weighted','Air + weather','Air + weather weighted'],rotation=20,ha='right')
        ax.set_ylabel(column); ax.set_title('2023 development: mean +/- seed SD'); ax.grid(axis='y',alpha=.25)
    fig.tight_layout(); fig.savefig(OUTPUT/'matched_seed_comparison.png',dpi=180); plt.close(fig)
    ensemble_rows=metrics.loc[metrics.seed.isin(['reference','ensemble'])&metrics.split.eq('development_test'),['scope','method','seed','n','RMSE','RMSE_high','MAE']]
    station_records=[]; season_records=[]; macro_records=[]
    catalog=pd.read_csv(ROOT/'data/national_v1/tensor_stations.csv').set_index('station')
    for scope,names in methods.items():
        for method in names:
            f=frames[(scope,'development_test',method,'ensemble')].copy()
            error=f.prediction.to_numpy(dtype='float64')-f.y.to_numpy(dtype='float64')
            f['sse']=error**2; f['ae']=abs(error); f['high']=f.y>75
            f['high_sse']=np.where(f.high,f.sse,0)
            stations=f.groupby('station').agg(n=('y','size'),sse=('sse','sum'),ae=('ae','sum'),n_high=('high','sum'),high_sse=('high_sse','sum'))
            stations['RMSE']=np.sqrt(stations.sse/stations.n); stations['MAE']=stations.ae/stations.n
            stations['RMSE_high']=np.sqrt(stations.high_sse/stations.n_high.replace(0,np.nan))
            stations['city']=catalog.city.reindex(stations.index)
            stations['scope']=scope; stations['method']=method
            station_records.append(stations.reset_index()[['scope','method','station','city','n','n_high','RMSE','MAE','RMSE_high']])
            macro_records.append(dict(scope=scope,method=method,stations=len(stations),macro_station_RMSE=float(stations.RMSE.mean()),
                                      stations_with_high_events=int(stations.n_high.gt(0).sum()),macro_station_high_RMSE=float(stations.RMSE_high.mean())))
            f['season']=pd.DatetimeIndex(f.target_date).month.map({12:'winter',1:'winter',2:'winter',3:'spring',4:'spring',5:'spring',6:'summer',7:'summer',8:'summer',9:'autumn',10:'autumn',11:'autumn'})
            for season,part in f.groupby('season'):
                season_records.append(dict(scope=scope,method=method,season=season,**score(part.y,part.prediction)))
    pd.concat(station_records,ignore_index=True).to_csv(OUTPUT/'station_diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(season_records).to_csv(OUTPUT/'season_diagnostics.csv',index=False)
    macro=pd.DataFrame(macro_records); macro.to_csv(OUTPUT/'macro_station_metrics.csv',index=False)
    interval_rows=intervals.loc[intervals.seed.eq('ensemble')&intervals.block_days.eq(14)]
    resource=[]
    for scope,names in methods.items():
        for method in names:
            for seed in SEEDS:
                directory=FULL[seed] if scope=='full_air' else MATCHED
                h=pd.read_csv(directory/f'{method}_{seed}_history.csv')
                resource.append(dict(scope=scope,method=method,seed=seed,epochs=len(h),mean_epoch_seconds=h.seconds.mean(),peak_allocated_mb=h.gpu_peak_allocated_mb.max()))
    resources=pd.DataFrame(resource); resources.to_csv(OUTPUT/'training_resources.csv',index=False)
    cohort_records=[]
    for scope,directory in [('full_air',FULL[42]),('matched',MATCHED)]:
        index=pd.read_parquet(directory/'cohort.parquet')
        train_codes=set(index.loc[index.split.eq('train'),'station'])
        assert set(index.loc[~index.split.eq('train'),'station']).issubset(train_codes)
        assert not index.duplicated(['station','target_date']).any()
        for split,part in index.groupby('split'):
            cohort_records.append(dict(scope=scope,split=split,samples=len(part),stations_with_samples=part.station.nunique()))
    cohort_sizes=pd.DataFrame(cohort_records); cohort_sizes.to_csv(OUTPUT/'cohort_sizes.csv',index=False)
    report='# 全国多种子与气象对照实验报告\n\n'
    full_eval=ensemble_rows.loc[ensemble_rows.scope.eq('full_air')].set_index('method')
    matched_eval=ensemble_rows.loc[ensemble_rows.scope.eq('matched')].set_index('method')
    report+=('完整空气队列三种子等权集成：普通 LSTM 整体 RMSE 为 '+f'{full_eval.loc["LSTM","RMSE"]:.3f}'
             +'，加权模型为 '+f'{full_eval.loc["LSTM_weighted","RMSE"]:.3f}'
             +'；高浓度 RMSE 分别为 '+f'{full_eval.loc["LSTM","RMSE_high"]:.3f}'+' 与 '
             +f'{full_eval.loc["LSTM_weighted","RMSE_high"]:.3f}'+'。\n\n')
    report+=('相同气象匹配队列三种子等权集成：空气普通模型整体/高浓度 RMSE 为 '
             +f'{matched_eval.loc["air_LSTM","RMSE"]:.3f} / {matched_eval.loc["air_LSTM","RMSE_high"]:.3f}'
             +'，加入气象后为 '+f'{matched_eval.loc["air_met_LSTM","RMSE"]:.3f} / {matched_eval.loc["air_met_LSTM","RMSE_high"]:.3f}'
             +'；气象加权模型为 '+f'{matched_eval.loc["air_met_LSTM_weighted","RMSE"]:.3f} / {matched_eval.loc["air_met_LSTM_weighted","RMSE_high"]:.3f}'+'。\n\n')
    report+='固定种子 42、123、2026，覆盖全国已见站点的未来日期预测。完整空气主队列共有 1,311 个站点、2,209,174 条训练样本；气象匹配队列共有 1,172 个站点、1,992,472 条训练样本。所有样本均参与训练，模型选择只依据 2022 年验证分数。2023 年为已部分查看的开发性回顾评估。\n\n'
    report+='表中 full_air 表示完整空气主队列，matched 表示气象匹配队列；这两种范围的误差分别解释。所有四种 matched 模型共用同一队列。\n\n'
    report+='各时期实际有合格样本的站点数如下。入选训练队列的站点在后续年份可能停测或缺少完整七日历史，不能把训练入选数直接写成每年评估数。所有验证/评估站点均在训练中出现过。\n\n'+cohort_sizes.to_markdown(index=False)+'\n\n'
    report+='## 三种子结果\n\n均值和样本标准差来自三个单独模型，标准差仅表示训练随机性。\n\n'+meanstd.round(4).to_markdown(index=False)
    report+='\n\n## 等权集成与参考预测\n\n所有种子均参与平均，没有按 2023 年表现选择种子。表中分数为平均预测后的误差，与平均单模型误差含义不同。完整空气与气象匹配队列样本不同，只在同一 scope 内比较。\n\n'+ensemble_rows.round(4).to_markdown(index=False)
    report+='\n\n上述总体误差按样本汇总。以下为先计算每站点误差、再对站点等权平均的补充指标，用于检查总体结论对样本数量分布的依赖；它与总体 RMSE 的定义不同。高浓度宏平均只包含该评估期实际出现高浓度标签的站点，不能将没有事件的站点记为零误差。\n\n'+macro.round(4).to_markdown(index=False)
    report+='\n\n## 配对差值与时间不确定性\n\n下表为等权集成在 2023 年的配对 RMSE 差值，负数表示比较左侧误差更低。固定 14 日循环日期块、2,000 次重采样，所有站点随日期一起抽取。各单种子以及 7/28 日块敏感性结果见 paired_block_intervals.csv。区间不覆盖跨年、未见地区或新方法选择的不确定性。\n\n'+interval_rows.round(4).to_markdown(index=False)
    ordinary_weather=intervals.loc[intervals.scope.eq('matched')&intervals.seed.eq('ensemble')&intervals.comparison.eq('weather ordinary - air ordinary')]
    weighted_weather=intervals.loc[intervals.scope.eq('matched')&intervals.seed.eq('ensemble')&intervals.comparison.eq('weather weighted - air weighted')&intervals.group.eq('high')]
    if ordinary_weather.ci_high.lt(0).all():
        report+='\n\n普通模型加入气象的整体及高浓度 RMSE 改善，在 7、14、28 日块检查下区间均低于零。这支持当前年份、当前已见站点与当前 ERA5 暂定版本下的改善。\n'
    if ((weighted_weather.ci_low<=0)&(weighted_weather.ci_high>=0)).all():
        report+='\n在已经加权的模型基础上再加入气象，高浓度误差点估计降低，但三种块长的区间均跨零，额外高浓度收益的证据仍不充分。不能把气象加权模型的较低分数解释为所有组成部分都带来确定的高浓度改善。\n'
    report+='\n加权相对于各自普通模型表现为高浓度误差降低、整体误差增加，两个指标需同时呈现。学习曲线显示气象模型较早达到最佳验证分数，继续训练损失下降也不能视为泛化持续改善。\n'
    report+='\n\n## 数据、核验与论文边界\n\n空气与空气+气象四变体使用相同站点日期键、标签、训练/验证/评估边界。填补和缩放只拟合训练历史，气象通过站点—网格映射按七日前序日期读取；训练前独立核对 100 个气象窗口。保存模型重新载入后对所有验证和开发性评估样本复算，核验文件在各运行目录。汇总又复核 '+str(checks)+' 行模型指标，参考方法包含在各运行核验中。\n\n'
    report+='ERA5 的时间数组关联及源物理单位仍未独立确认，目前结果对应暂定版本。再分析数据的回顾性收益不能直接证明实时业务预报收益。807 个未匹配经纬度的原始代码仍保存在空气数据中；气象匹配范围不能写成全国所有站点或省份均覆盖。站点嵌入适用于训练中已见站点。聚类、序列 GAN、DI/RI 生成约束与未见地区实验尚未完成，本报告不提供这些方法的有效性结论。\n\n'
    report+='学习曲线见 [matched_validation_curves.png](matched_validation_curves.png)，三种子对比图见 [matched_seed_comparison.png](matched_seed_comparison.png)，资源统计见 training_resources.csv。逐站点与季节诊断分别见 station_diagnostics.csv 和 season_diagnostics.csv，仅供解释该开发年份的误差分布，不据此删除误差大的站点或回调模型。结果报告和集成不能作为后续依据 2023 年反复调参的选择集；后续确认应使用另外锁定的独立时段或资料。\n'
    matched_config=json.loads((MATCHED/'config.json').read_text(encoding='utf-8'))
    if matched_config.get('resume_history'):
        report+='\n气象对照运行曾在第 10 个拟合过程中中断（进程退出码 0x40010004，没有 Python 异常）。恢复时核验数据指纹，保留已完成的 9 个拟合，从同一原始种子重新训练中断拟合并完成剩余拟合。原始代码保存为 national_matched_train_initial.py，中断的历史保存为 interrupted_history.csv，config.json 中有代码指纹和恢复记录。各模型最终历史包含其完整有效训练，恢复进程的 config.seconds 不代表首次启动至完成的总墙钟时间。\n'
    (OUTPUT/'全国多种子与气象对照报告.md').write_text(report,encoding='utf-8')
    (OUTPUT/'verification.json').write_text(json.dumps(dict(status='passed',model_metric_rows_recomputed=checks,seeds=SEEDS,bootstrap_repetitions=2000,block_lengths=[7,14,28]),indent=2),encoding='utf-8')
    print(ensemble_rows.to_string(index=False)); print(interval_rows.to_string(index=False))

if __name__=='__main__': main()
