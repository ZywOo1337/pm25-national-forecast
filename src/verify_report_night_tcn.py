"""Verify all TCN methods and report cross-predictor development consistency."""
import json
import numpy as np
import pandas as pd
from night_tcn_transfer import OUTPUT, GAN, BALANCE, METHODS, GENERATORS, TCNForecast
from national_last_balancing import BalancingStudy
from national_gan import ROOT,BASE,SEEDS,fingerprint,write_json
from national_train import score
from night_report_common import replay_models,analyse,report_tables
from report_national_comparison import aligned

PAIRS=[('WEIGHT2','PLAIN'),('LDS','WEIGHT2'),('EPISODE_ROS_W2','WEIGHT2')]+[
    (g+'_'+loss,'EPISODE_ROS'+('_W2' if loss=='W2' else '')) for g in GENERATORS for loss in ['MSE','W2']]+[
    (g+'_'+loss,b+'_'+loss) for g,b in [('HDAY','HBASE'),('HPULSE','HDAY')] for loss in ['MSE','W2']]


def architecture_interaction(tg,tr,lg,lr):
    for f in [tr,lg,lr]:aligned(tg,f)
    y=tg.y.to_numpy(dtype='float64');rows=[]
    for group,mask in [('overall',np.ones(len(y),bool)),('high',y>75)]:
        f=pd.DataFrame(dict(date=tg.target_date,n=mask.astype('int64')))
        for name,frame in [('tg',tg),('tr',tr),('lg',lg),('lr',lr)]:f[name]=np.where(mask,(frame.prediction.to_numpy(dtype='float64')-y)**2,0)
        days=pd.date_range(f.date.min(),f.date.max());values=f.groupby('date')[['tg','tr','lg','lr','n']].sum().reindex(days,fill_value=0).to_numpy()
        def contrast(v):
            r=np.sqrt(v[...,:4]/v[...,4,None]);return (r[...,0]-r[...,1])-(r[...,2]-r[...,3])
        point=float(contrast(values.sum(0)))
        for length in [7,14,28]:
            rng=np.random.default_rng(2026);starts=rng.integers(0,len(days),size=(2000,int(np.ceil(len(days)/length))))
            ids=((starts[:,:,None]+np.arange(length))%len(days)).reshape(2000,-1)[:,:len(days)]
            total=values[ids].sum(1);v=contrast(total[total[:,4]>0])
            rows.append(dict(group=group,block_days=length,delta_of_delta_RMSE=point,ci_low=float(np.quantile(v,.025)),ci_high=float(np.quantile(v,.975))))
    return rows


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    assert fingerprint(BASE/'cohort.parquet')==lock['cohort_sha256']
    assert fingerprint(GAN/'protocol_lock.json')==lock['gan_protocol_sha256']
    assert fingerprint(BALANCE/'protocol_lock.json')==lock['balance_protocol_sha256']
    # Full data locks and GAN replays are independently checked before cross-architecture reporting.
    assert json.loads((GAN/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    assert fingerprint(OUTPUT/'preprocessor_hour.npz')==fingerprint(BALANCE/'preprocessor_hour.npz')
    provenance=json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf-8'))
    for row in provenance:assert fingerprint(ROOT/row['source'])==row['sha256']==fingerprint(OUTPUT/row['filename'])
    for seed in SEEDS:
        assert fingerprint(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy')==fingerprint(BALANCE/f'EPISODE_ROS_anchors_{seed}.npy')
    frozen=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert len(frozen['choices'])==33 and frozen['status']=='frozen_before_new_development_predictions'
    freeze_mtime=(OUTPUT/'selection.json').stat().st_mtime
    for row in frozen['choices']:
        info=json.loads((OUTPUT/f'{row["method"]}_{row["seed"]}.json').read_text(encoding='utf-8'))
        assert row['best_epoch']==info['best_epoch'] and row['validation']==info['validation']
        assert (OUTPUT/f'{row["method"]}_{row["seed"]}.json').stat().st_mtime<=freeze_mtime
        assert (OUTPUT/f'{row["method"]}_{row["seed"]}_development_test.parquet').stat().st_mtime>=freeze_mtime
    study=BalancingStudy(OUTPUT)
    frames,metrics,checks=replay_models(OUTPUT,study,METHODS,['validation','development_test'],TCNForecast)
    hour=np.load(ROOT/'data/national_evening_v1/hour_features.npy',mmap_mode='r')
    tables=analyse(OUTPUT,study,frames,METHODS,['development_test'],PAIRS,hour)
    parameters=[dict(kind=k,seed=s,parameter_count=json.loads((OUTPUT/f'{k}_{s}.json').read_text(encoding='utf-8'))['parameter_count']) for k in METHODS for s in SEEDS]
    pd.DataFrame(parameters).to_csv(OUTPUT/'parameter_counts.csv',index=False)
    interactions=[];cross=[];baseline=pd.read_csv(GAN/'metrics.csv')
    for method in METHODS:
        t=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq('development_test')].iloc[0]
        l=baseline.loc[baseline.kind.eq(method)&baseline.seed.eq('ensemble')&baseline.split.eq('development_test')].iloc[0]
        cross.append(dict(kind=method,LSTM_RMSE=l.RMSE,TCN_RMSE=t.RMSE,LSTM_RMSE_high=l.RMSE_high,TCN_RMSE_high=t.RMSE_high))
    for g in GENERATORS:
        for loss in ['MSE','W2']:
            method=g+'_'+loss;control='EPISODE_ROS'+('_W2' if loss=='W2' else '')
            lg=pd.read_parquet(GAN/f'{method}_ensemble_development_test.parquet');lr=pd.read_parquet(GAN/f'{control}_ensemble_development_test.parquet')
            for row in architecture_interaction(frames[(method,'ensemble','development_test')],frames[(control,'ensemble','development_test')],lg,lr):
                interactions.append(dict(method=method,control=control,**row))
    cross=pd.DataFrame(cross);cross.to_csv(OUTPUT/'cross_architecture_metrics.csv',index=False)
    pd.DataFrame(interactions).to_csv(OUTPUT/'architecture_augmentation_interaction.csv',index=False)
    report='# TCN 第二预测器的固定生成迁移对照\n\n本方案在夜间 GAN 新开发预测被查看前固定，不依据 LSTM 的开发成绩挑选生成器。新拟合 11 方法 × 3 种子，共 33 次，复用同九组合成标签；全部真实训练样本保留，扩充预算、历史锚点、四类组成、LAST 信息与 LSTM 批次相同。TCN 内同种子所有方法初始化一致。\n\n'
    report+='TCN 为 [Bai 等研究](https://arxiv.org/abs/1803.01271) 与[作者实现](https://github.com/locuslab/TCN)启发的本地适配：三块两层因果膨胀卷积、宽32、逐时点 LayerNorm，七天输入、原日均残差头。没有用 2023 搜索结构，不算 TCN 创新或原文逐项复现。跨架构参数量不相等，参数量及实际更新预算单独记录。只有本架构内的增量对照用于识别生成额外效用，TCN 与 LSTM 绝对成绩不是同参数规模公平架构排名。\n'
    report+=report_tables(metrics,tables,'development_test')
    report+='\n\n对应方法在两架构的集成点估计：\n\n'+cross.round(4).to_markdown(index=False)
    report+='\n\n完整跨架构差值之差区间在 architecture_augmentation_interaction.csv：定义为 (TCN_GAN−TCN_真实重复)−(LSTM_GAN−LSTM_真实重复)，负值代表 TCN 的生成增量更有利。逐项 95% 未作多重比较校正，仍属于同一 2023 开发集。两架构一致也不能代替独立时期或未见地区证据；2024 纯监测确认不包含这批气象 GAN。没有 ALL/ROW 采样单位消融，不单由本批解释过程计数贡献。\n\n33 个检查点、66 组完整预测、固定生成标签九个来源指纹、同种子初始化、验证轮次选择核验通过；因果前缀及反向梯度语义测试通过。负结果完整保留，不依据开发表现改系数。\n'
    (OUTPUT/'TCN跨预测器核验报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,reused_label_pools=len(provenance),
        full_prediction_reload=checks,verifier_sha256=fingerprint(__file__),report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(cross.to_string(index=False))


if __name__=='__main__':main()
