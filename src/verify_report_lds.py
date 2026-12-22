"""Reload the literature baseline and compare it on the existing fixed cohort."""
import json
import numpy as np
import pandas as pd
import torch
from national_gan import ROOT,BASE,Study,SEEDS,fingerprint,write_json
from national_lds import fit_weights
from national_matched_train import MatchedForecast
from national_train import score
from report_national_comparison import ensemble,aligned,paired_blocks

def main():
    output=ROOT/'results/national_lds_v1';config=json.loads((output/'config.json').read_text(encoding='utf-8'))
    assert config['status']=='complete' and config['source_sha256']==fingerprint(ROOT/'src/national_lds.py')
    assert config['cohort_sha256']==fingerprint(BASE/'cohort.parquet')
    study=Study(output)
    weights,_,_=fit_weights(study.labels[study.positions['train'].cpu().numpy()])
    np.testing.assert_array_equal(weights,np.load(output/'training_weights.npy'))
    comparisons=[];frames={}
    metrics=pd.read_csv(output/'metrics.csv')
    for seed in SEEDS:
        state=torch.load(output/f'LDS_{seed}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
        for split in ['validation','development_test']:
            f=pd.read_parquet(output/f'LDS_{seed}_{split}.parquet').reset_index(drop=True)
            reference=pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True);aligned(reference,f)
            prediction=study.predict(model,split);np.testing.assert_allclose(prediction,f.prediction,rtol=1e-6,atol=1e-5)
            row=metrics.loc[metrics.seed.eq(seed)&metrics.split.eq(split)].iloc[0]
            for key,value in score(f.y,f.prediction).items():np.testing.assert_allclose(value,row[key],rtol=1e-9,atol=1e-9)
            comparisons.append(dict(seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(prediction-f.prediction.to_numpy())))))
            frames[(seed,split)]=f
        del model;torch.cuda.empty_cache();print(f'PASS LDS seed={seed}',flush=True)
    ensemble_records=[]
    for split in ['validation','development_test']:
        f=ensemble([frames[(s,split)] for s in SEEDS]);f.to_parquet(output/f'LDS_ensemble_{split}.parquet',index=False)
        ensemble_records.append(dict(method='LDS',split=split,**score(f.y,f.prediction)))
    table=pd.DataFrame(ensemble_records);table.to_csv(output/'ensemble_metrics.csv',index=False)
    methods={
        'Ordinary':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_development_test_ensemble.parquet',
        'Fixed_weighted':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_weighted_development_test_ensemble.parquet',
        'GAN_v2':ROOT/'results/national_gan_v2/GAN_selected_ensemble_development_test.parquet'}
    evaluation=pd.read_parquet(output/'LDS_ensemble_development_test.parquet');summary=[dict(method='LDS',**score(evaluation.y,evaluation.prediction))];intervals=[]
    for method,path in methods.items():
        f=pd.read_parquet(path);aligned(evaluation,f)
        summary.append(dict(method=method,**score(f.y,f.prediction)))
        for result in paired_blocks(evaluation,f):intervals.append(dict(comparison='LDS - '+method,**result))
    summary=pd.DataFrame(summary);summary.to_csv(output/'comparison_metrics.csv',index=False)
    intervals=pd.DataFrame(intervals);intervals.to_csv(output/'paired_intervals.csv',index=False)
    meanstd=metrics.groupby('split')[['RMSE','RMSE_high','MAE']].agg(['mean','std']);meanstd.columns=['_'.join(x) for x in meanstd.columns]
    report='# 文献基线LDS全国对照\n\n这是依据 [Yang等，ICML2021](https://proceedings.mlr.press/v139/yang21m.html) 的标签分布平滑思想实现的本地适配基线，不是本项目原创。没有实现FDS，也未声称精确复现原论文所有配置。权重只依据训练标签拟合，全部真实样本参与，预测器与既有对照相同。\n\n'
    report+='固定三种子的单模型均值和标准差：\n\n'+meanstd.round(4).to_markdown()+'\n\n2023年同队列三种子集成：\n\n'+summary.round(4).to_markdown(index=False)
    report+='\n\n14日配对日期块区间，负值表示LDS误差更低；7/28日结果另见CSV。\n\n'+intervals.loc[intervals.block_days.eq(14)].round(4).to_markdown(index=False)
    report+='\n\n该结果是已参与开发的2023年回顾评估，不是新盲测。连续标签密度加权是现有技术，其收益用作检验后续新机制的对照，不计作我们的方法创新。该实现固定箱宽5、高斯核长度5/标准差2箱、平方根倒数密度、权重范围0.25–5、训练均值1；不按本年结果更改这些设置。模型与训练权重重算核验均通过。\n'
    (output/'LDS文献基线结果.md').write_text(report,encoding='utf-8')
    write_json(output/'verification.json',dict(status='passed',weights_recomputed=True,model_reload=comparisons,metric_rows_recomputed=len(metrics)))
    print(summary.to_string(index=False));print(intervals.loc[intervals.block_days.eq(14)].to_string(index=False))

if __name__=='__main__':main()
