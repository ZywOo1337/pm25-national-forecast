import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import ROOT,metrics

def paired_interval(a,b,replicates=1000):
    # Same sampled calendar blocks for both methods AND every station.
    keys=['station','target_date']
    m=a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
    assert len(m)==len(a)==len(b) and np.allclose(m.y_a,m.y_b)
    m['n']=1; m['high_n']=(m.y_a>75).astype(int)
    for tag in ['a','b']:
        m['sq_'+tag]=(m['prediction_'+tag]-m.y_a)**2
        m['high_sq_'+tag]=m['sq_'+tag]*m.high_n
    daily=m.groupby('target_date')[['n','high_n','sq_a','sq_b','high_sq_a','high_sq_b']].sum()
    calendar=pd.date_range(daily.index.min(),daily.index.max())
    values=daily.reindex(calendar,fill_value=0).to_numpy()
    rng=np.random.default_rng(2026); diffs=[]
    n=len(values); block=14
    for _ in range(replicates):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        positions=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        sums=values[positions].sum(axis=0)
        if sums[1]==0: continue
        diffs.append([np.sqrt(sums[3]/sums[0])-np.sqrt(sums[2]/sums[0]),np.sqrt(sums[5]/sums[1])-np.sqrt(sums[4]/sums[1])])
    bounds=np.quantile(diffs,[.025,.975],axis=0)
    am,bm=metrics(m.y_a,m.prediction_a),metrics(m.y_a,m.prediction_b)
    return {'delta_RMSE':bm['RMSE']-am['RMSE'],'RMSE_low':bounds[0,0],'RMSE_high':bounds[1,0],
            'delta_high_RMSE':bm['RMSE_above75']-am['RMSE_above75'],'high_low':bounds[0,1],'high_high':bounds[1,1],'valid_bootstrap_replicates':len(diffs)}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-name',default='stations_v1'); args=parser.parse_args()
    out=ROOT/'results'/args.run_name
    config=json.loads((out/'config.json').read_text(encoding='utf-8'))
    assert config['status']=='complete'
    saved=pd.read_csv(out/'metrics.csv')
    frames=[]; maximum_error=0.
    for path in out.glob('pred_*.parquet'):
        f=pd.read_parquet(path); frames.append(f)
        for city in ['ALL']+sorted(f.city.unique()):
            part=f if city=='ALL' else f.loc[f.city.eq(city)]
            actual=metrics(part.y,part.prediction)
            row=saved.loc[(saved.input_set==f.input_set.iloc[0])&(saved.method==f.method.iloc[0])&(saved.seed==f.seed.iloc[0])&(saved.split==f.split.iloc[0])&(saved.city==city)].iloc[0]
            for name,value in actual.items():
                difference=abs(value-row[name]); maximum_error=max(maximum_error,difference)
                assert np.isclose(value,row[name],atol=1e-5,rtol=1e-6), (path,name,difference)
    predictions=pd.concat(frames,ignore_index=True)
    assert not predictions.duplicated(['input_set','method','seed','split','station','target_date']).any()
    expected_cohort=pd.read_parquet(out/'cohort.parquet')
    expected_rows=int(expected_cohort.split.isin(['validation','test']).sum())*(6+4*len(config['arguments']['seeds']))
    assert len(predictions)==expected_rows
    for (_,_,_,split),part in predictions.groupby(['input_set','method','seed','split']):
        reference=expected_cohort.loc[expected_cohort.split.eq(split),['station','target_date','label_pm25']]
        match=part.merge(reference,on=['station','target_date'],validate='one_to_one')
        assert len(match)==len(reference)==len(part)
        np.testing.assert_allclose(match.y,match.label_pm25,rtol=1e-6)
    ensemble=predictions.groupby(['input_set','method','split','station','city','target_date'],as_index=False).agg(y=('y','first'),prediction=('prediction','mean'),seeds=('seed','nunique'))
    ensemble.to_parquet(out/'seed_ensemble_predictions.parquet',index=False)
    rows=[]; comparison={}
    for (mode,method,split),part in ensemble.groupby(['input_set','method','split']):
        for city in ['ALL']+sorted(part.city.unique()):
            f=part if city=='ALL' else part.loc[part.city.eq(city)]
            rows.append({'input_set':mode,'method':method,'split':split,'city':city,**metrics(f.y,f.prediction)})
        if split=='test': comparison[mode+'/'+method]=part
    table=pd.DataFrame(rows); table.to_csv(out/'ensemble_metrics.csv',index=False,encoding='utf-8-sig')
    cohort=pd.read_parquet(out/'cohort.parquet')
    distribution=cohort.groupby('split').agg(samples=('label_pm25','size'),mean_pm25=('label_pm25','mean'),high_samples=('eligible_high_pm25_with_met','sum'))
    distribution['high_fraction']=distribution.high_samples/distribution.samples
    distribution['dates_with_high_pm25']=cohort.loc[cohort.label_pm25.gt(75)].groupby('split').target_date.nunique()
    distribution.to_csv(out/'label_distribution.csv')
    comparisons=[]
    pairs=[('shared/Persistence','air/LSTM'),('shared/Persistence','air_met/LSTM'),('air/LSTM','air_met/LSTM'),('air/LSTM_weighted','air_met/LSTM_weighted'),('air/LSTM','air/LSTM_weighted'),('air_met/LSTM','air_met/LSTM_weighted')]
    for a,b in pairs: comparisons.append({'baseline':a,'candidate':b,**paired_interval(comparison[a],comparison[b])})
    intervals=pd.DataFrame(comparisons); intervals.to_csv(out/'paired_date_block_intervals.csv',index=False)
    summary=saved.loc[saved.city.eq('ALL')].groupby(['input_set','method','split'])[['RMSE','RMSE_above75','MAE','R2']].agg(['mean','std'])
    summary.to_csv(out/'seed_metric_summary.csv')
    test=table.loc[table.split.eq('test')&table.city.eq('ALL')].copy()
    test['model']=test.input_set+'/'+test.method
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,col,title in zip(axes,['RMSE','RMSE_above75'],['Overall RMSE','RMSE on observed PM2.5 > 75']):
        ax.barh(test.model,test[col]); ax.set_title(title); ax.invert_yaxis(); ax.set_xlabel('Lower is better')
    fig.suptitle('2023 retrospective benchmark; LSTM uses three-seed prediction mean')
    fig.tight_layout(); fig.savefig(out/'benchmark.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    training=[]
    for ax,(mode,method) in zip(axes.flat,[(m,k) for m in ['air','air_met'] for k in ['LSTM','LSTM_weighted']]):
        for seed in config['arguments']['seeds']:
            directory=out/f'{mode}_{method}_{seed}'
            hist=pd.read_csv(directory/'training.csv'); detail=json.loads((directory/'training_summary.json').read_text())
            ax.plot(hist.epoch,hist.validation_score,label=f'seed {seed}')
            ax.scatter([detail['best_epoch']],[detail['validation_score']],s=20)
            training.append({'input_set':mode,'method':method,'seed':seed,
                'first_train_loss':float(hist.mse_loss.iloc[0]),'final_train_loss':float(hist.mse_loss.iloc[-1]),
                'last_validation_score':float(hist.validation_score.iloc[-1]),
                'last_minus_best_validation':float(hist.validation_score.iloc[-1]-detail['validation_score']),**detail})
        ax.set_title(mode+'/'+method); ax.set_xlabel('Epoch'); ax.set_ylabel('Validation selection score'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'validation_curves.png',dpi=160); plt.close(fig)
    pd.DataFrame(training).to_csv(out/'training_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,(mode,method) in zip(axes.flat,[(m,k) for m in ['air','air_met'] for k in ['LSTM','LSTM_weighted']]):
        for seed in config['arguments']['seeds']:
            hist=pd.read_csv(out/f'{mode}_{method}_{seed}'/'training.csv')
            ax.plot(hist.epoch,hist.mse_loss,label=f'seed {seed}')
        ax.set_title(mode+'/'+method); ax.set_xlabel('Epoch'); ax.set_ylabel('Standardized training objective'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=160); plt.close(fig)
    verification={'status':'passed','metric_rows_recomputed':len(saved),'maximum_metric_roundtrip_difference':maximum_error,'prediction_rows':len(predictions),'date_block_bootstrap':'1000 circular 14-calendar-day resamples, all stations resampled together'}
    (out/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    report='# 多站点基线实验\n\n'
    report+='任务：过去七个完整自然日预测次日 PM2.5 日均；24 个站点共享模型。训练 2015–2021、验证 2022、回顾性测试 2023。两组输入使用相同样本，训练 41763、验证 6578、测试 7429。\n\n'
    report+=f'本机 {config["gpu"]}；完整实验耗时 {config["seconds"]/60:.1f} 分钟。12 个 LSTM（两组输入 × 两种损失 × 三个随机种子），另有持续性、七日均值、岭回归、梯度提升树。\n\n'
    report+='各时期标签分布：\n\n'+distribution.round(4).to_markdown()+'\n\n高浓度样本是站点日数量，dates_with_high_pm25 是至少一个入选站点超阈值的日期数；二者都不等于独立污染过程数。\n\n'
    report+='## 2023 年结果\n\n下表 LSTM 是三个种子的预测均值再计算指标；其他模型单次拟合。每个种子的独立指标见 metrics.csv，均值/标准差见 seed_metric_summary.csv。\n\n'
    report+=test[['model','RMSE','MAE','R2','RMSE_above75','recall_above75']].round(4).to_markdown(index=False)+'\n\n'
    report+='总体指标按全部站点日汇总，长沙 10 站、株洲/湘潭各 7 站，没有按人口加权。分城市结果保存在 ensemble_metrics.csv。\n\n'
    by_model=test.set_index('model')
    plain=by_model.loc['air_met/LSTM']; weighted=by_model.loc['air_met/LSTM_weighted']; persistence=by_model.loc['shared/Persistence']
    report+='## 本轮解读\n\n'
    report+=f'加入气象的普通 LSTM 整体 RMSE 为 {plain.RMSE:.3f}，持续性基线为 {persistence.RMSE:.3f}。但时间块区间仍跨过零，不能据此认定跨年稳定优于基线。仅空气质量 LSTM 的整体点估计也没有优于持续性基线。\n\n'
    report+=f'相同气象输入下，高浓度加权使高浓度 RMSE 从 {plain.RMSE_above75:.3f} 降至 {weighted.RMSE_above75:.3f}，整体 RMSE 点估计从 {plain.RMSE:.3f} 升至 {weighted.RMSE:.3f}。对应高浓度差值区间不跨零，支持该年度内的高浓度误差改善；不等于已证实跨年稳定收益。\n\n'
    report+='训练曲线仍有过拟合迹象：多数模型很早达到验证最优，随后训练损失下降而验证分数回升。已恢复验证最优权重；扩大样本并没有自动消除过拟合。\n\n'
    report+='## 配对时间块区间\n\n差值为候选减基线，负数表示候选误差更低。按日期成块且所有站点一起抽样，以保留站点间同时发生的波动；区间仅描述本年度的时间抽样不确定性，不证明跨年或跨站泛化。\n\n'
    report+=intervals.round(4).to_markdown(index=False)+'\n\n'
    report+='## 学习曲线\n\n'+pd.DataFrame(training)[['input_set','method','seed','best_epoch','epochs_run','first_train_loss','final_train_loss','last_minus_best_validation']].round(4).to_markdown(index=False)+'\n\n'
    report+='训练目标和验证综合分数的量纲不同，不能直接比较数值大小；关注训练损失继续下降时验证分数是否恶化。表中最后一轮减最优验证分数大于零表示后续轮次验证表现变差，实际预测使用最优权重。\n\n'
    report+='## 使用边界\n\n- 2023 年曾用于前期城市实验，不能宣称为从未查看的最终盲测集；本轮没有依据其表现修改配置。\n- 气象时间关联和单位仍未完成来源核验，ERA5 结果为候选离线结果；SSR/TP 未输入模型。\n- 相同站点未来年份预测不等于未见站点泛化；数据扩大也不能直接证明过拟合已消失。\n- 高浓度权重固定为 2，阈值 >75 为研究分组；早停与岭回归参数只按验证集选择。\n- 本轮未加入生成式扩充或物理约束，以建立可比较的多站点基线。\n\n'
    report+='![指标](benchmark.png)\n\n![验证曲线](validation_curves.png)\n\n![训练曲线](training_curves.png)\n'
    (out/'实验结果.md').write_text(report,encoding='utf-8')
    print(test[['model','RMSE','MAE','R2','RMSE_above75']].to_string(index=False),flush=True)
    print(json.dumps(verification),flush=True)

if __name__=='__main__': main()
