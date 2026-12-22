"""GAN generation diagnostics and validation-selected downstream comparison."""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from national_train import ROOT,DATA,score
from national_gan import BASE,SEEDS,fingerprint,write_json
from report_national_comparison import ensemble,aligned,paired_blocks

def mmd(a,b,bandwidth):
    k=lambda x,y:np.exp(-cdist(x,y,'sqeuclidean')/(2*bandwidth))
    return float(k(a,a).mean()+k(b,b).mean()-2*k(a,b).mean())

def lagcorr(x):
    return float(np.corrcoef(x[:,:-1,0].ravel(),x[:,1:,0].ravel())[0,1])

def quality(output,seed):
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');stats=np.load(BASE/'preprocessor_air.npz')
    index=pd.read_parquet(BASE/'cohort.parquet')
    diagnostic=np.load(output/'cache/diagnostic_ids.npy')
    high_ids=diagnostic[index.iloc[diagnostic].label_pm25.to_numpy()>75]
    fake=np.load(output/f'synthetic_{seed}_joint.npy',mmap_mode='r')
    anchors=np.load(output/f'synthetic_{seed}_anchor_ids.npy')
    assert index.iloc[anchors].split.eq('train').all()
    rng=np.random.default_rng(2026)
    real_ids=rng.choice(high_ids,size=2048,replace=False)
    d=index.iloc[real_ids].target_date_index.to_numpy();s=index.iloc[real_ids].station_index.to_numpy()
    real=raw[d[:,None]-np.arange(7,-1,-1),s[:,None]]
    real=np.where(np.isfinite(real),real,stats['median'])
    fake_ids=rng.choice(len(fake),size=2048,replace=False)
    generated=np.asarray(fake[fake_ids]).copy()
    anchor=index.iloc[anchors[fake_ids]];d=anchor.target_date_index.to_numpy();s=anchor.station_index.to_numpy()
    missing=~np.isfinite(raw[d[:,None]-np.arange(7,-1,-1),s[:,None]])
    generated=np.where(missing,stats['median'],generated)
    transform=np.load(output/'cache/gan_preprocessor.npz')
    a=((np.log1p(real)-transform['mean'])/transform['std']).reshape(len(real),-1)
    b=((np.log1p(generated)-transform['mean'])/transform['std']).reshape(len(generated),-1)
    bandwidth=float(np.median(cdist(a[:256],a[256:512],'sqeuclidean')));bandwidth=max(bandwidth,1e-6)
    X=np.concatenate([a,b]); y=np.concatenate([np.zeros(len(a)),np.ones(len(b))])
    train,test=train_test_split(np.arange(len(X)),test_size=.25,stratify=y,random_state=2026)
    classifier=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=2026).fit(X[train],y[train])
    auc=float(roc_auc_score(y[test],classifier.predict_proba(X[test])[:,1]))
    rows=[]
    for name,r,f in [('history_PM25',real[:,:7,0].ravel(),generated[:,:7,0].ravel()),('target_PM25',real[:,-1,0],np.asarray(fake[:,-1,0]))]:
        for origin,v in [('real_train_diagnostic',r),('generated',f)]:
            rows.append(dict(seed=seed,field=name,origin=origin,n=len(v),mean=float(v.mean()),std=float(v.std()),q01=float(np.quantile(v,.01)),q50=float(np.quantile(v,.5)),q99=float(np.quantile(v,.99)),maximum=float(v.max())))
    summary=dict(seed=seed,n_generated=len(fake),training_anchor_codes=int(index.iloc[anchors].station.nunique()),
                 generated_label_fraction_high=float((fake[:,-1,0]>75).mean()),
                 mmd_real_fake=mmd(a[:512],b[:512],bandwidth),mmd_real_real=mmd(a[:512],a[512:1024],bandwidth),
                 diagnostic_classifier_auc=auc,real_PM25_lag1=lagcorr(real),generated_PM25_lag1=lagcorr(generated),
                 real_PM25_delta_std=float(np.diff(real[:,:,0],axis=1).std()),generated_PM25_delta_std=float(np.diff(generated[:,:,0],axis=1).std()),
                 real_target_std=float(real[:,-1,0].std()),generated_target_std=float(fake[:,-1,0].std()),
                 real_target_q99=float(np.quantile(real[:,-1,0],.99)),generated_target_q99=float(np.quantile(fake[:,-1,0],.99)),
                 diagnostic_scope='Training-period disjoint anchors; shared forecast preprocessing fitted on full training period. Not an independent temporal holdout.',
                 mmd_scope='512 trajectories each, log-standardized 48-d vector, RBF bandwidth from real training diagnostic pairs',
                 classifier_scope='Real vs fake HistGB on log trajectories, independent row split within training-period diagnostic; does not measure forecasting or cross-year generalization')
    write_json(output/f'quality_{seed}.json',summary)
    pd.DataFrame(rows).to_csv(output/f'quality_quantiles_{seed}.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,values,title in [(axes[0],real,'Real training diagnostic'),(axes[1],generated,'Generated')]:
        for row in values[:30]:ax.plot(np.arange(-7,1),row[:,0],alpha=.25,lw=.8)
        ax.set_title(title);ax.set_xlabel('Day relative to target');ax.set_ylabel('PM2.5');ax.grid(alpha=.2)
    upper=max(float(real[:30,:,0].max()),float(generated[:30,:,0].max()))*1.05
    axes[0].set_ylim(0,upper);axes[1].set_ylim(0,upper)
    bins=np.linspace(min(real[:,-1,0].min(),generated[:,-1,0].min()),max(real[:,-1,0].max(),generated[:,-1,0].max()),41)
    axes[2].hist(real[:,-1,0],bins=bins,density=True,alpha=.5,label='Real')
    axes[2].hist(generated[:,-1,0],bins=bins,density=True,alpha=.5,label='GAN')
    axes[2].set_title(f'Seed {seed}: high target');axes[2].legend();fig.tight_layout();fig.savefig(output/f'quality_{seed}.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_gan_v1')
    parser.add_argument('--quality-only',action='store_true');parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS);args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    quality_rows=[quality(output,s) for s in args.seeds]
    if args.quality_only:return
    assert json.loads((output/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    records=[];selections=[];frames={};candidate_records=[]
    for seed in args.seeds:
        selection=json.loads((output/f'selection_{seed}.json').read_text(encoding='utf-8'));assert selection['status']=='complete'
        for split in ['validation','development_test']:
            baseline=pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True)
            for method in ['BASE','FIXED_WEIGHTED','ROS_selected','GAN_selected']:
                if method=='BASE':f=baseline
                elif method=='FIXED_WEIGHTED':f=pd.read_parquet(BASE/f'air_met_LSTM_weighted_{seed}_{split}.parquet').reset_index(drop=True)
                else:f=pd.read_parquet(output/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(baseline,f);frames[(method,seed,split)]=f
                records.append(dict(method=method,seed=str(seed),split=split,**score(f.y,f.prediction)))
        for candidate in selection['candidates']:
            name=f'{candidate["kind"]}_{int(candidate["ratio"]*100):02d}'
            assert fingerprint(output/f'{name}_{seed}.pt')==candidate['checkpoint_sha256']
            for split in ['validation','development_test']:
                f=pd.read_parquet(output/f'{name}_{seed}_{split}.parquet')
                aligned(frames[('BASE',seed,split)],f)
                calculated=score(f.y,f.prediction)
                if split=='validation':
                    for key,value in calculated.items():np.testing.assert_allclose(value,candidate['validation'][key],rtol=1e-9,atol=1e-9)
                candidate_records.append(dict(kind=candidate['kind'],ratio=candidate['ratio'],seed=seed,split=split,**calculated))
        for kind,chosen in selection['selections'].items():
            baseline_score=score(frames[('BASE',seed,'validation')].y,frames[('BASE',seed,'validation')].prediction)['selection_score']
            options=[(baseline_score,0.)]+[(c['validation']['selection_score'],c['ratio']) for c in selection['candidates'] if c['kind']==kind]
            best=min(options,key=lambda x:x[0]);assert chosen['ratio']==best[1]
            np.testing.assert_allclose(chosen['validation_score'],best[0],rtol=1e-9)
            selections.append(dict(seed=seed,kind=kind,ratio=chosen['ratio'],validation_score=chosen['validation_score']))
    for method in ['BASE','FIXED_WEIGHTED','ROS_selected','GAN_selected']:
        for split in ['validation','development_test']:
            f=ensemble([frames[(method,s,split)] for s in args.seeds]);frames[(method,'ensemble',split)]=f
            f.to_parquet(output/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(method=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(output/'metrics.csv',index=False)
    candidates=pd.DataFrame(candidate_records);candidates.to_csv(output/'candidate_metrics.csv',index=False)
    selected=pd.DataFrame(selections);selected.to_csv(output/'selected_ratios.csv',index=False)
    differences=[]
    for seed in args.seeds+['ensemble']:
        for label,a,b in [('GAN - BASE','GAN_selected','BASE'),('ROS - BASE','ROS_selected','BASE'),('GAN - ROS','GAN_selected','ROS_selected'),('GAN - fixed weighted','GAN_selected','FIXED_WEIGHTED')]:
            for result in paired_blocks(frames[(a,seed,'development_test')],frames[(b,seed,'development_test')]):differences.append(dict(comparison=label,seed=str(seed),**result))
    differences=pd.DataFrame(differences);differences.to_csv(output/'paired_block_intervals.csv',index=False)
    meanstd=metrics.loc[metrics.seed.isin([str(s) for s in args.seeds])].groupby(['method','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    meanstd.columns=['_'.join(x) for x in meanstd.columns];meanstd=meanstd.reset_index();meanstd.to_csv(output/'seed_mean_std.csv',index=False)
    table=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('development_test')]
    intensity=[]
    for method in ['BASE','FIXED_WEIGHTED','ROS_selected','GAN_selected']:
        f=frames[(method,'ensemble','development_test')]
        truth=f.y.to_numpy(dtype='float64');prediction=f.prediction.to_numpy(dtype='float64')
        for name,mask in [('0-75',truth<=75),('75-150',(truth>75)&(truth<=150)),('above150',truth>150)]:
            error=prediction[mask]-truth[mask]
            intensity.append(dict(method=method,concentration_group=name,n=int(mask.sum()),
                RMSE=float(np.sqrt(np.mean(error**2))),MAE=float(np.mean(abs(error))),bias=float(error.mean())))
    intensity=pd.DataFrame(intensity);intensity.to_csv(output/'intensity_diagnostics.csv',index=False)
    cis=differences.loc[differences.seed.eq('ensemble')&differences.block_days.eq(14)]
    quality_table=pd.DataFrame(quality_rows)[['seed','n_generated','mmd_real_fake','mmd_real_real','diagnostic_classifier_auc','real_PM25_lag1','generated_PM25_lag1','real_PM25_delta_std','generated_PM25_delta_std']]
    quality_table.to_csv(output/'quality_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for seed in args.seeds:
        h=pd.read_csv(output/f'gan_{seed}_history.csv')
        for ax,column in zip(axes,['discriminator_loss','generator_loss','statistical_penalty']):
            ax.plot(h.epoch,h[column],label=str(seed));ax.set_title(column);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axes[0].legend(title='Seed');fig.tight_layout();fig.savefig(output/'gan_learning_curves.png',dpi=180);plt.close(fig)
    cache=json.loads((output/'cache/metadata.json').read_text(encoding='utf-8'))
    report='# 全国条件序列 GAN 与扩充对照报告\n\n'
    scores=table.set_index('method')
    report+=('2023年同队列三种子集成整体/高浓度 RMSE：无扩充 '
             +f'{scores.loc["BASE","RMSE"]:.3f}/{scores.loc["BASE","RMSE_high"]:.3f}'
             +'，真实重复采样 '+f'{scores.loc["ROS_selected","RMSE"]:.3f}/{scores.loc["ROS_selected","RMSE_high"]:.3f}'
             +'，GAN验证选择 '+f'{scores.loc["GAN_selected","RMSE"]:.3f}/{scores.loc["GAN_selected","RMSE_high"]:.3f}'+'。\n\n')
    report+='已实际训练三个带LSTM生成器和判别器的条件GAN，生成七日污染物历史与次日标签的联合序列。预测器采用同一空气+气象LSTM，比较无扩充、同条件真实样本重复采样（ROS）、GAN扩充。生成与预测分开评估，扩充量只按2022年验证分数从0/5/10%中选择。2023年仍为开发性回顾评估。\n\n'
    report+='## 下游结果\n\n下表为三个种子等权预测集成，所有方法使用相同321,327个站点日。BASE为无扩充；selected表示每个种子已按验证集固定扩充量，允许0%。FIXED_WEIGHTED为此前固定目标>75权重2的已有对照，仅作附加参照，不参与本轮扩充量选择。\n\n'+table.round(4).to_markdown(index=False)
    report+='\n\n各种子选择量：\n\n'+selected.round(4).to_markdown(index=False)
    report+='\n\n单模型均值与标准差：\n\n'+meanstd.round(4).to_markdown(index=False)
    report+='\n\n配对14日循环日期块区间，2,000次，负差值表示左侧误差更小；7/28日与每种子结果另见CSV。区间不覆盖跨年、未见地区或研究方法选择的不确定性。\n\n'+cis.round(4).to_markdown(index=False)
    if scores.loc['GAN_selected','RMSE_high']<scores.loc['BASE','RMSE_high'] and scores.loc['GAN_selected','RMSE']>scores.loc['BASE','RMSE']:
        report+='\n\n当前GAN扩充相对于无扩充降低了高浓度误差，同时增加整体误差，应作为取舍报告，不能写成全面提升。\n'
    if scores.loc['GAN_selected','RMSE_high']>scores.loc['FIXED_WEIGHTED','RMSE_high']:
        report+='\nGAN的高浓度误差点估计仍高于已有固定加权对照，本轮尚未显示GAN在核心高浓度指标上超过简单加权方法。后续检查生成标签与历史、环境条件的联合关系及预测器的高浓度学习，再进行独立实验；不能仅增加合成样本数量或引入未定义的物理量来解释现有差距。\n'
    report+='\n\n所有5%和10%候选保存于 candidate_metrics.csv，既不隐去失败候选，也不以2023年重新挑选。若选择0%，表示当前GAN扩充未通过验证选择，不能写成GAN已带来收益。\n'
    report+='\n描述性的浓度区间误差如下，检查总体高浓度指标是否掩盖极端值差异。该分组仅作结果诊断，不改变>75的预设选择目标，也不参与扩充量选择。\n\n'+intensity.round(4).to_markdown(index=False)+'\n'
    report+='\n## 生成质量\n\n生成器学习131,072个训练期代表窗口（高/其余类别各半），覆盖'+str(cache['pool_station_codes'])+'个站点。AP在1,024个历史代表窗口上收敛，形成'+str(cache['clusters'])+'个簇，之后按最近代表中心赋类；不是百万窗口全量AP。预测器仍使用全部1,992,472条真实训练样本，每个GAN生成199,248条高浓度条件序列，5%使用相同池的前半部分。\n\n'+quality_table.round(4).to_markdown(index=False)
    report+='\n\nMMD为512条轨迹的log尺度RBF核均值差平方，附真实—真实参照；不是物理一致性或预测效益指标。识别AUC来自训练期留样的真实/生成判别诊断，越接近0.5越难区分，但不能单独证明生成合格。诊断锚点未用于GAN拟合；共享预测器预处理已使用完整训练期，这不是独立跨年盲测。逐分位数和序列例图在 quality_* 文件中。GAN统计稳定项匹配均值、方差和差分方差，并不保证没有模式崩塌。\n'
    tail=pd.DataFrame(quality_rows)[['seed','real_target_std','generated_target_std','real_target_q99','generated_target_q99']]
    report+='\n生成标签的方差与尾部另列如下。真实参照是2,048个训练期留样，生成列来自全部199,248个合成标签，二者样本量不同。\n\n'+tail.round(4).to_markdown(index=False)+'\n'
    if (tail.generated_target_std/tail.real_target_std<.7).all():
        report+='\n三个种子的生成标签方差均低于真实参照，尾部表达存在不足。即使总体MMD较小，也不能据此认为极端污染标签分布已被正确恢复；后续需要改善生成器的标签分布建模。\n'
    elif (tail.generated_target_std<tail.real_target_std).all():
        report+='\n三个种子的生成标签标准差仍略低于真实诊断参照；需结合分位数、联合关系和完整分布解释，不能单凭一个标准差指标判断极端污染尾部已完全恢复。\n'
    report+='\n## 实现、核验与边界\n\n条件只有过去七日气象、站点、季节、簇和类别；第八步重复最后已知气象，不读取目标日气象。类别条件仅进入生成器/判别器，不输入预测器。生成标签来自生成器，ROS标签来自真实训练锚点，双方锚点和新增数量一致。预测器全部真实样本保留，生成历史的缺失指示遵循原始锚点，缺失位置按训练中位数恢复。\n\n'
    report+='本轮AP只作为簇条件，尚未实现按簇频率自适应分配扩充配额。GAN采用非饱和BCE对抗损失及0.1统计稳定项、60轮；不是TimeGAN精确复现，也没有DI/RI、PDE或历史峰值先验惩罚。高浓度类别支持变换不设峰值上限，原始峰值不截断。现有数据缺少明确DI/RI定义，待来源核实后另做物理先验消融；非负输出和统计匹配不能称为物理化学约束已验证。申报书公式的实现前核对另见 reports/大创先验公式核对.md，含扩散项、协方差方向与150示例上限的问题。ERA5来源时间关联与单位仍待核验。\n\n'
    report+='模型重载、合成数据来源与指标核验见 verification.json。源代码、输入队列、预处理和参数指纹锁定；GAN逐轮保存优化器与随机状态，预测器完整拟合可复用。后续仍需独立时期和地区泛化验证。\n\n方法依据：[循环条件GAN原论文](https://arxiv.org/abs/1706.02633)、[亲和传播说明](https://sklearn.org/stable/modules/clustering.html#affinity-propagation)。\n'
    (output/'全国序列GAN实验报告.md').write_text(report,encoding='utf-8')
    write_json(output/'report_verification.json',dict(status='passed',selected_seeds=args.seeds,selection_verified='validation only, including 0%',candidate_metric_rows=len(candidates),summary_rows=len(metrics)))
    print(table.to_string(index=False));print(selected.to_string(index=False));print(cis.to_string(index=False))

if __name__=='__main__':main()
