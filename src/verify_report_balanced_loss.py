"""Independent replay, fixed comparisons and 2022-only operating thresholds."""
import ctypes
import importlib.metadata
import json
import platform
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from balanced_loss import ROOT, OUTPUT, METHODS, REFERENCES, PAIRS, SPLITS, SEEDS, INFO, CORE, SCENE, OLD, BalancedStudy
from national_gan import fingerprint, write_json, stamp
from national_evening_train import initial_hash
from national_matched_train import MatchedForecast
from national_train import score
from report_national_comparison import ensemble, aligned
from night_report_common import analyse, report_tables
from night_alarm_calibration import calibration_cut, operating
from sklearn.metrics import average_precision_score,roc_auc_score


def decision_table(tables):
    ci=tables['paired_intervals'];effects=tables['per_seed_effects'];rows=[]
    for a,b in PAIRS:
        comparison=a+' - '+b
        for group,column in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
            part=ci.loc[ci.comparison.eq(comparison)&ci.group.eq(group)]
            seed=effects.loc[effects.comparison.eq(comparison)]
            assert len(part)==6 and len(seed)==6
            down=bool(part.ci_high.lt(0).all() and seed[column].lt(0).all())
            up=bool(part.ci_low.gt(0).all() and seed[column].gt(0).all())
            rows.append(dict(comparison=comparison,group=group,stable_both_development_periods='decrease' if down else ('increase' if up else 'not_established'),
                seed_directions=','.join('negative' if v<0 else 'positive' if v>0 else 'zero' for v in seed[column]),
                nominal_intervals='unadjusted; exploratory, not a multiplicity-corrected claim'))
    result=pd.DataFrame(rows);result.to_csv(OUTPUT/'cross_period_decisions.csv',index=False);return result


def main():
    assert json.loads((OUTPUT/'completion.json').read_text())['new_forecasters']==12
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:
        run()
    finally:awake(0x80000000)


def run():
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text())
    for p,digest in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/p)==digest,p
    for r in json.loads((OUTPUT/'reuse_provenance.json').read_text()):assert fingerprint(ROOT/r['source'])==r['sha256']
    report_sources=['src/verify_report_balanced_loss.py','src/night_alarm_calibration.py','src/test_balanced_loss.py']
    report_lock={p:fingerprint(ROOT/p) for p in report_sources}
    path=OUTPUT/'report_lock.json'
    if path.exists():assert json.loads(path.read_text())==report_lock
    else:write_json(path,report_lock)
    study=BalancedStudy();selection=json.loads((OUTPUT/'selection.json').read_text())
    write_json(OUTPUT/'runtime.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ['torch','numpy','pandas','pyarrow','scikit-learn','matplotlib']},
        gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        torch_threads=torch.get_num_threads(),cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    assert selection['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
    freeze=(OUTPUT/'selection.json').stat().st_mtime
    choices={(r['method'],r['seed']):r for r in selection['choices']};assert len(choices)==12
    x=study.inputs(torch.cat([study.positions[s][:128] for s in study.positions]))
    assert x.shape[2]==74 and torch.count_nonzero(x[:,:,12:38])==0 and torch.count_nonzero(x[:,:,50:62])==0
    frames={};records=[];replays=[];budgets=[];sigmas=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=MatchedForecast(study.raw.shape[1],74).cuda();init=initial_hash(model)
        assert init==json.loads((INFO/f'REGION_{seed}.json').read_text())['initial_sha256']
        anchors=np.load(CORE/f'anchors_{seed}.npy')
        np.testing.assert_array_equal(anchors,np.load(SCENE/f'anchors_{seed}.npy'))
        assert len(anchors)==199248 and study.index.iloc[anchors].split.eq('train').all()
        assert (study.labels[anchors]>75).all()
        for directory,kind in [(CORE,'GAN'),(SCENE,'NN_LABEL')]:
            fake=np.load(directory/f'{kind}_synthetic_y_{seed}.npy');assert len(fake)==len(anchors) and np.isfinite(fake).all() and (fake>75).all()
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choice=choices[(method,seed)]
            assert info['initial_sha256']==init and info['all_real_rows']==1992472
            assert info['n_extra']==(0 if method=='REGION_BMC' else 199248)
            cp=OUTPUT/f'{method}_{seed}.pt';assert fingerprint(cp)==info['checkpoint_sha256']==choice['checkpoint_sha256']
            assert info['validation']==choice['validation'] and (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            state=torch.load(cp,map_location='cuda',weights_only=True)
            assert state['input_features']==74 and state['no_meteorology'] and state['information']=='REGION'
            assert state['method']==method and state['seed']==seed and state['initial_sha256']==init
            history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');assert history.epoch.tolist()==list(range(1,len(history)+1))
            assert np.isfinite(history[['train_bmc_loss','noise_sigma','sigma_ugm3']]).all().all()
            assert history.noise_sigma.pow(2).gt(1e-8).all()
            best=float('inf');best_epoch=0
            for row in history.itertuples(index=False):
                if row.selection_score<best-.001:best=row.selection_score;best_epoch=int(row.epoch)
            assert best_epoch==info['best_epoch']==state['epoch']==choice['best_epoch']
            assert len(history)==30 or (len(history)>=10 and len(history)-best_epoch>=8)
            sigma=abs(float(state['loss_state_dict']['noise_sigma']))*study.scale
            np.testing.assert_allclose(sigma,history.loc[history.epoch.eq(best_epoch),'sigma_ugm3'].iloc[0],rtol=1e-7)
            np.testing.assert_allclose(sigma,info['best_sigma_ugm3'],rtol=1e-9)
            sigmas.append(dict(kind=method,seed=seed,best_epoch=best_epoch,best_sigma_ugm3=sigma))
            steps=int(np.ceil((1992472+info['n_extra'])/2048))
            budgets.append(dict(kind=method,seed=seed,n_real=1992472,n_extra=info['n_extra'],epochs_run=len(history),
                best_epoch=best_epoch,batches_per_epoch=steps,total_optimizer_steps=steps*len(history),
                inference_parameters=info['parameter_count'],training_extra_loss_parameters=1,peak_gpu_bytes=info['peak_gpu_bytes']))
            model.load_state_dict(state['state_dict'])
            for split in SPLITS:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path).reset_index(drop=True);cohort=study.index.loc[study.index.split.eq(split)]
                assert f.station.tolist()==cohort.station.tolist()
                np.testing.assert_array_equal(pd.to_datetime(f.target_date),pd.to_datetime(cohort.target_date))
                np.testing.assert_array_equal(f.y,cohort.label_pm25)
                p=study.predict(model,split);np.testing.assert_array_equal(p,f.prediction.to_numpy())
                m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m))
                replays.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS full BMC replay {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    assert len(replays)==36
    for method,directory in REFERENCES.items():
        for seed in SEEDS:
            for split in SPLITS:
                f=pd.read_parquet(directory/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(frames[('REGION_BMC',seed,split)],f)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**score(f.y,f.prediction)))
    all_methods=METHODS+list(REFERENCES)
    for method in all_methods:
        for split in SPLITS:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    distributions=[]
    for method in all_methods:
        for split in SPLITS:
            f=frames[(method,'ensemble',split)];p=f.prediction.to_numpy(dtype='float64');y=f.y.to_numpy(dtype='float64')
            distributions.append(dict(kind=method,split=split,overall_bias=float((p-y).mean()),
                zero_prediction_fraction=float((p==0).mean()),prediction_q10=float(np.quantile(p,.1)),
                prediction_q50=float(np.quantile(p,.5)),prediction_q90=float(np.quantile(p,.9)),
                event75_AUROC=float(roc_auc_score(y>75,p)),event75_average_precision=float(average_precision_score(y>75,p))))
    distribution=pd.DataFrame(distributions);distribution.to_csv(OUTPUT/'prediction_distribution.csv',index=False)
    pd.DataFrame(budgets).to_csv(OUTPUT/'training_budget.csv',index=False);pd.DataFrame(sigmas).to_csv(OUTPUT/'sigma_summary.csv',index=False)
    m=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    m.columns=['_'.join(c) for c in m.columns];m.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    val=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation')&metrics.kind.isin(METHODS)]
    assert val.sort_values('selection_score').iloc[0]['kind']==selection['validation_selected_method']
    hour=np.load(OLD/'hour_features.npy',mmap_mode='r')
    tables=analyse(OUTPUT,study,frames,all_methods,SPLITS[1:],PAIRS,hour)
    decisions=decision_table(tables)
    # Secondary diagnostic: define every operating cut using 2022 negatives only.
    alarm_rows=[];cuts=[]
    for method in all_methods:
        for seed in SEEDS+['ensemble']:
            validation=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:
                cut=calibration_cut(validation.y,validation.prediction,q)
                cuts.append(dict(kind=method,seed=str(seed),nominal_validation_FPR=q,cut=cut))
                for split in SPLITS:
                    f=frames[(method,seed,split)]
                    alarm_rows.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,cut=cut,
                                          **operating(f.y,f.prediction,cut)))
    alarm=pd.DataFrame(alarm_rows);alarm.to_csv(OUTPUT/'validation_budget_alarm_metrics.csv',index=False)
    pd.DataFrame(cuts).to_csv(OUTPUT/'validation_only_alarm_cuts.csv',index=False)
    # Compact readable outcome figure: only new arms plus familiar real-data controls.
    shown=['REGION','REGION_W2','REGION_LDS']+METHODS
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for ax,split,title in zip(axes,SPLITS[1:],['2023 viewed development','2024 Jan-Oct viewed development']):
        for i,method in enumerate(shown):
            r=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq(split)].iloc[0]
            ax.scatter(r.RMSE,r.RMSE_high,s=45,color=plt.get_cmap('tab10')(i),label=method)
        ax.set(xlabel='Overall RMSE (ug/m3)',ylabel='Target >75 RMSE (ug/m3)',title=title);ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('Balanced MSE: lower tail error must be weighed against overall error');fig.tight_layout(rect=(0,.17,1,.95))
    for ext in ['png','pdf','svg']:fig.savefig(OUTPUT/f'balanced_loss_tradeoff.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,METHODS):
        for i,seed in enumerate(SEEDS):
            history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv')
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text())
            color=plt.get_cmap('tab10')(i);ax.plot(history.epoch,history.selection_score,color=color,label=str(seed))
            chosen=history.loc[history.epoch.eq(info['best_epoch'])].iloc[0]
            ax.scatter(chosen.epoch,chosen.selection_score,color=color,s=25)
        ax.set(title=method,xlabel='Epoch',ylabel='2022 selection score');ax.grid(alpha=.2)
    axes[0,0].legend(title='Seed',fontsize=8)
    fig.suptitle('2022 selection trajectories; dots mark frozen checkpoints');fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(OUTPUT/f'validation_curves.{ext}',dpi=220)
    plt.close(fig)
    write_json(OUTPUT/'verification.json',dict(status='passed',finished_at=stamp(),full_prediction_replays=replays,
        source_and_input_locks_unchanged=True,reference_readonly_sha256_passed=True,no_numeric_meteorology=True,
        new_forecasters=12,new_generators=0,inference_input_features=74,no_2025_access=True,
        report_source_sha256=report_lock,sigma_checks_passed=True,selection_before_new_development_predictions=True))
    text='# 全国 Balanced MSE 与增强对照报告\n\n'
    text+='12个新预测器已经完成，36份全量预测重放逐值一致。三种子、199万真实训练样本、相同74维 REGION 残差LSTM；气象数值不输入。2023/2024均是已查看开发期，2025未进入此次计算。\n\n'
    text+='方法依据 CVPR 2022 Oral [Balanced MSE 原论文](https://openaccess.thecvf.com/content/CVPR2022/html/Ren_Balanced_MSE_for_Imbalanced_Visual_Regression_CVPR_2022_paper.html) §3.5.2—3.6 与[作者代码](https://github.com/jiawei-ren/BalancedMSE)。这是已有 BMC 损失在本站预测任务中的对照，不能作为原创损失。论文适用的分布假设不自动在空气污染非平稳时序中成立。\n\n'
    text+='噪声尺度从TRAIN目标标准差初始化，每批联合学习；checkpoint按2022的overall/high RMSE等权平均选择。σ只用于训练损失，不是置信区间或物理噪声估计。\n\n'
    text+='REGION_BMC没有增强；EP_BMC真实高值重复；NN_LABEL_BMC复用冻结近邻标签；GAN_BMC复用原始GAN标签。后三者各额外199,248相同anchor，历史不改。BMC分母在增强组估计混合标签分布，增强可能改变平衡校正本身。没有新GAN训练、没有依据开发结果调整损失参数。\n\n'
    text+='## 跨期结论判定\n\n'+decisions[['comparison','group','stable_both_development_periods']].to_markdown(index=False)
    text+='\n\n判定 decrease/increase 要求两期的集成7/14/28日块95%区间排除0且三个种子在两期的六个点估计同向；六个点估计不是六次独立训练。not_established只表示当前稳定性标准未满足，不证明无效。区间未校正十组比较，结论仍是探索性的。\n\n'
    text+='![整体与高污染误差权衡](balanced_loss_tradeoff.png)\n\n'
    text+='## 2022选择及噪声尺度\n\n'+metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation'),['kind','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    text+='\n\n四个新方法中2022选择：'+selection['validation_selected_method']+'。这不等于它超过已有所有参考方法。\n\n'+pd.DataFrame(sigmas).round(4).to_markdown(index=False)
    text+='\n\n![2022选择曲线与冻结checkpoint](validation_curves.png)\n\n'
    text+='\n\n## 相同2022误报预算的次级告警诊断\n\n'
    text+='阈值只用2022负例分位数拟合；表中nominal_validation_FPR是2022预算，未来实际FPR可变化，不能宣称保证校准。本诊断在模型冻结后计算，不参与模型选择。\n\n'
    text+=alarm.loc[alarm.seed.eq('ensemble')&alarm.kind.isin(shown)&alarm.nominal_validation_FPR.eq(.02)].round(4).to_markdown(index=False)
    text+='\n\n## 输出分布与告警排序诊断\n\n'
    text+='整体均值偏差可能抵消低值和高值的不同方向，不等于预测普遍上移。zero_prediction_fraction是既定非负推理约束下的零值比例，未删除或截断真实观测。AUROC/AP为次级描述指标，本轮未给它们构造比较区间，不能依据小幅差值下稳定优势结论。\n\n'
    text+=distribution.loc[distribution.kind.isin(shown)].round(4).to_markdown(index=False)
    for split in SPLITS[1:]:text+=report_tables(metrics,tables,split)
    text+='\n\n## 创新与适用边界\n\n'
    text+='本轮的作用是排查损失与增强的贡献，不是把CVPR方法改名为创新。若BMC在不增加历史信息时超过GAN，其结果会削弱“必须用GAN”的论证；若GAN只在固定75告警阈值有优势而相同2022误报预算无优势，须审查预测整体抬高。反之，GAN须可靠超过同剂量真实重复与强非GAN供体才有新增贡献证据。\n\n'
    text+='全年/全国外推仍需更严格时间确认；当前cohort继承原天气资格筛选、2024只到10月26日。高峰不截断、不删除。未新增可信气象、风向输送或独立生成历史，不能声称物理一致、因果传输或已解决突发污染。2025继续保留给完整方案冻结后的最终确认。\n\n'
    text+='## 复现与证据\n\n'
    text+='[协议](../../BALANCED_LOSS_PROTOCOL.md)、[训练源码](../../src/balanced_loss.py)、[数学检查](../../src/test_balanced_loss.py)、[重放记录](verification.json)、[全部指标](metrics.csv)、[实际训练预算](training_budget.csv)、[运行环境](runtime.json)、[作者资料来源与哈希](../../reports/literature_sources/BalancedMSE_provenance.json)。运行 powershell -NoProfile -File run_balanced_loss.ps1；已有完成模型不会重训。\n'
    report=OUTPUT/'全国BalancedMSE对照报告.md';report.write_text(text,encoding='utf-8')
    write_json(OUTPUT/'report_completion.json',dict(status='complete',report=str(report.relative_to(ROOT)),sha256=fingerprint(report),
        metrics_sha256=fingerprint(OUTPUT/'metrics.csv'),report_source_sha256=fingerprint(ROOT/'src/verify_report_balanced_loss.py')))
    print('BMC VERIFICATION AND REPORT COMPLETE',flush=True)


if __name__=='__main__':main()
