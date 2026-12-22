"""Frozen validation-only convex predictions with common overall-error budget."""
import ctypes
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from balanced_loss import ROOT, OUTPUT as BMC, METHODS as NEW, REFERENCES, SPLITS, SEEDS, OLD, INFO, BalancedStudy
from national_gan import fingerprint, write_json, stamp
from national_train import score
from report_national_comparison import ensemble, aligned
from night_report_common import analyse, report_tables
from night_alarm_calibration import calibration_cut, operating

OUTPUT=ROOT/'results/balanced_mix_v1'
SOURCES=NEW+['REGION_W2','REGION_LDS','EP_W2','NN_LABEL_W2','GAN_W2']
METHODS=['MIX_'+s for s in SOURCES]
BASELINE=['REGION','REGION_W2','REGION_LDS']
PAIRS=[('MIX_REGION_BMC',b) for b in ['REGION','REGION_W2','MIX_REGION_W2','MIX_REGION_LDS']]+[
    ('MIX_GAN_BMC',b) for b in ['MIX_EP_BMC','MIX_NN_LABEL_BMC','MIX_GAN_W2']]+[
    ('MIX_NN_LABEL_BMC',b) for b in ['MIX_EP_BMC','MIX_NN_LABEL_W2']]


def source_dir(method):
    return BMC if method in NEW else REFERENCES[method]


def load(method,seed,split):
    return pd.read_parquet(source_dir(method)/f'{method}_{seed}_{split}.parquet').reset_index(drop=True)


def mixture(anchor,source,alpha):
    aligned(anchor,source)
    assert 0<=alpha<=1
    f=anchor.copy()
    f['prediction']=(1-alpha)*anchor.prediction.to_numpy(dtype='float64')+alpha*source.prediction.to_numpy(dtype='float64')
    return f


def main():
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:run()
    finally:awake(0x80000000)


def run():
    assert json.loads((BMC/'verification.json').read_text())['status']=='passed'
    OUTPUT.mkdir(exist_ok=True)
    freeze=(BMC/'selection.json').stat().st_mtime
    assert (ROOT/'BALANCED_MIX_PROTOCOL.md').stat().st_mtime<freeze
    assert (__import__('pathlib').Path(__file__)).stat().st_mtime<freeze,'Do not present post-development edits as predeclared'
    lock=dict(sources={p:fingerprint(ROOT/p) for p in ['BALANCED_MIX_PROTOCOL.md','src/balanced_mix.py','src/night_report_common.py','src/night_alarm_calibration.py','src/report_national_comparison.py']},
        underlying_bmc_lock=fingerprint(BMC/'protocol_lock.json'),underlying_bmc_selection=fingerprint(BMC/'selection.json'),
        underlying_bmc_verification=fingerprint(BMC/'verification.json'),
        methods=METHODS,alpha_grid=np.arange(41).tolist(),alpha_grid_denominator=40,overall_budget_ugm3=.1,pairs=PAIRS)
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text())==lock
    else:write_json(path,lock)
    frames={};rows=[];candidate=[];choices=[]
    anchor=[load('REGION',seed,'validation') for seed in SEEDS];anchor_ensemble=ensemble(anchor)
    baseline_val=score(anchor_ensemble.y,anchor_ensemble.prediction);limit=baseline_val['RMSE']+.1
    # Freeze every alpha before loading any new BMC development prediction.
    for source in SOURCES:
        source_frames=[load(source,seed,'validation') for seed in SEEDS];source_ensemble=ensemble(source_frames)
        options=[]
        for alpha in np.arange(41)/40.:
            f=mixture(anchor_ensemble,source_ensemble,float(alpha));m=score(f.y,f.prediction)
            r=dict(kind='MIX_'+source,source=source,alpha=float(alpha),feasible=bool(m['RMSE']<=limit+1e-12),**m)
            candidate.append(r)
            if r['feasible']:options.append(r)
        chosen=min(options,key=lambda r:(r['selection_score'],r['alpha']))
        choices.append(dict(kind=chosen['kind'],source=source,alpha=chosen['alpha'],validation={k:chosen[k] for k in baseline_val}))
    pd.DataFrame(candidate).to_csv(OUTPUT/'all_validation_candidates.csv',index=False)
    selected=dict(status='all_alpha_frozen_before_loading_BMC_development_predictions',choices=choices,validation_overall_limit=limit,
        candidate_sha256=fingerprint(OUTPUT/'all_validation_candidates.csv'),protocol_sha256=fingerprint(path))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selected
    else:write_json(path,selected)
    for split in SPLITS:
        for method in BASELINE:
            for seed in SEEDS:
                f=load(method,seed,split);frames[(method,seed,split)]=f;rows.append(dict(kind=method,seed=str(seed),split=split,**score(f.y,f.prediction)))
        for c in choices:
            for seed in SEEDS:
                f=mixture(frames[('REGION',seed,split)],load(c['source'],seed,split),c['alpha'])
                frames[(c['kind'],seed,split)]=f;f.to_parquet(OUTPUT/f'{c["kind"]}_{seed}_{split}.parquet',index=False)
                rows.append(dict(kind=c['kind'],seed=str(seed),split=split,**score(f.y,f.prediction)))
        for method in BASELINE+METHODS:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            rows.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(rows);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    for c in choices:
        f=frames[(c['kind'],'ensemble','validation')];m=score(f.y,f.prediction)
        for k,v in m.items():np.testing.assert_allclose(v,c['validation'][k],rtol=1e-9)
        assert m['RMSE']<=limit+1e-12
    # Existing GPU helper loads fixed tensors for grouping only; no model fitting.
    study=BalancedStudy();hour=np.load(OLD/'hour_features.npy',mmap_mode='r')
    tables=analyse(OUTPUT,study,frames,BASELINE+METHODS,SPLITS[1:],PAIRS,hour)
    decisions=[];ci=tables['paired_intervals'];eff=tables['per_seed_effects']
    for a,b in PAIRS:
        comparison=a+' - '+b
        for group,col in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
            p=ci.loc[ci.comparison.eq(comparison)&ci.group.eq(group)];e=eff.loc[eff.comparison.eq(comparison)]
            assert len(p)==len(e)==6
            result='decrease' if p.ci_high.lt(0).all() and e[col].lt(0).all() else ('increase' if p.ci_low.gt(0).all() and e[col].gt(0).all() else 'not_established')
            decisions.append(dict(comparison=comparison,group=group,stable_both_development_periods=result))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUTPUT/'cross_period_decisions.csv',index=False)
    alarm=[];provenance=[]
    for method in BASELINE+METHODS:
        val=frames[(method,'ensemble','validation')]
        for q in [.01,.02,.05]:
            cut=calibration_cut(val.y,val.prediction,q)
            for split in SPLITS:
                f=frames[(method,'ensemble',split)];alarm.append(dict(kind=method,split=split,nominal_validation_FPR=q,cut=cut,**operating(f.y,f.prediction,cut)))
    alarm=pd.DataFrame(alarm);alarm.to_csv(OUTPUT/'validation_budget_alarm_metrics.csv',index=False)
    # Independent replay from the read-only original seed predictions for all 81 mixtures.
    replays=[]
    for c in choices:
        for seed in SEEDS:
            for split in SPLITS:
                a=load('REGION',seed,split);s=load(c['source'],seed,split)
                expected=a.prediction.to_numpy(dtype='float64')+c['alpha']*(s.prediction.to_numpy(dtype='float64')-a.prediction.to_numpy(dtype='float64'))
                stored=pd.read_parquet(OUTPUT/f'{c["kind"]}_{seed}_{split}.parquet');aligned(a,stored)
                np.testing.assert_allclose(expected,stored.prediction,rtol=1e-13,atol=1e-12)
                replays.append(dict(kind=c['kind'],seed=seed,split=split,n=len(stored),max_difference=float(np.max(abs(expected-stored.prediction.to_numpy())))))
    for method in ['REGION']+SOURCES:
        for seed in SEEDS:
            for split in SPLITS:
                path=source_dir(method)/f'{method}_{seed}_{split}.parquet'
                provenance.append(dict(source=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
    write_json(OUTPUT/'input_provenance.json',provenance)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    shown=['REGION','REGION_W2','MIX_REGION_W2','MIX_REGION_LDS','MIX_REGION_BMC','MIX_EP_BMC','MIX_NN_LABEL_BMC','MIX_GAN_BMC']
    colors=plt.get_cmap('tab10')
    for ax,split,title in zip(axes,SPLITS[1:],['2023 viewed development','2024 Jan-Oct viewed development']):
        for i,method in enumerate(shown):
            r=metrics.loc[metrics.seed.eq('ensemble')&metrics.kind.eq(method)&metrics.split.eq(split)].iloc[0]
            ax.scatter(r.RMSE,r.RMSE_high,color=colors(i),s=45,label=method)
        ax.set(xlabel='Overall RMSE (ug/m3)',ylabel='Target >75 RMSE (ug/m3)',title=title);ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('2022-selected blends: fixed overall error budget +0.1 ug/m3');fig.tight_layout(rect=(0,.17,1,.95))
    for ext in ['png','pdf','svg']:fig.savefig(OUTPUT/f'bounded_mix_tradeoff.{ext}',dpi=220)
    plt.close(fig)
    selected=pd.DataFrame([dict(kind=c['kind'],source=c['source'],alpha=c['alpha'],**c['validation']) for c in choices])
    selected.to_csv(OUTPUT/'selected_alpha.csv',index=False)
    costs=[]
    for split in SPLITS[1:]:
        base=metrics.loc[metrics.kind.eq('REGION')&metrics.seed.eq('ensemble')&metrics.split.eq(split)].iloc[0]
        for c in choices:
            r=metrics.loc[metrics.kind.eq(c['kind'])&metrics.seed.eq('ensemble')&metrics.split.eq(split)].iloc[0]
            costs.append(dict(kind=c['kind'],split=split,delta_overall_vs_REGION=float(r.RMSE-base.RMSE),
                delta_high_vs_REGION=float(r.RMSE_high-base.RMSE_high),future_overall_within_0p1=bool(r.RMSE<=base.RMSE+.1)))
    costs=pd.DataFrame(costs);costs.to_csv(OUTPUT/'development_budget_costs.csv',index=False)
    text='# 2022整体误差预算下的预测集成报告\n\n'
    text+='无新增训练。所有α只使用2022选择，同一方法三seed共用一个α；协议/源码在新BMC开发预测前已固定。BMC主体36份全量重放通过，本阶段81份混合预测独立等价公式重放通过。\n\n'
    text+='将REGION普通MSE与各方法预测做凸组合，2022整体RMSE最多增加0.1 μg/m³，然后最小化原定overall/high等权目标。这个预算不保证开发期仍达标。2023/2024均为已查看开发期，不能作盲测结论。2025未用。模型集成与Balanced MSE是已有方法，不能包装成原创机制。\n\n'
    text+='## 固定α与2022选择\n\n'+selected[['kind','alpha','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    text+='\n\nα=0表示原模型，无增强收益。完整41候选均保存在all_validation_candidates.csv，不根据开发误差换比例。\n\n'
    text+='## 跨期稳定性\n\n'+decisions.to_markdown(index=False)
    text+='\n\ndecrease/increase要求两期的集成7/14/28日块区间排除0且三个seed在两期的六个点估计同向；不把同一模型跨期结果当作独立训练。未校正多重比较，属于探索性证据。\n\n'
    text+='![集成误差权衡](bounded_mix_tradeoff.png)\n\n'
    text+='## 开发期预算实际费用\n\n'+costs.round(4).to_markdown(index=False)
    text+='\n\n## 2022负例2%告警预算\n\n'
    text+='以下阈值在2022拟合，实际未来误报可漂移；判断召回收益时必须连同实际FPR阅读。\n\n'
    text+=alarm.loc[alarm.kind.isin(shown)&alarm.nominal_validation_FPR.eq(.02)].round(4).to_markdown(index=False)
    for split in SPLITS[1:]:text+=report_tables(metrics,tables,split)
    text+='\n\n[协议](../../BALANCED_MIX_PROTOCOL.md)、[源码](../../src/balanced_mix.py)、[α冻结](selection.json)、[全部指标](metrics.csv)、[候选表](all_validation_candidates.csv)、[重放证据](verification.json)、[BMC主体报告](../balanced_loss_v1/全国BalancedMSE对照报告.md)。原数据与模型不可变，真实高峰不删、不截断；相同历史资格cohort与截至10月26日的2024开发范围保持不变。\n'
    report=OUTPUT/'全国预算约束集成报告.md';report.write_text(text,encoding='utf8')
    write_json(OUTPUT/'verification.json',dict(status='passed',finished_at=stamp(),independent_prediction_replays=replays,new_training=0,no_2025_access=True,
        alpha_validation_only=True,protocol_before_BMC_development=True,all_validation_budgets_passed=True))
    write_json(OUTPUT/'completion.json',dict(status='complete',mixtures=9,report=str(report.relative_to(ROOT)),report_sha256=fingerprint(report),
        protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'),finished_at=stamp()))
    print('BOUNDED BMC MIX COMPLETE',flush=True)


if __name__=='__main__':main()
