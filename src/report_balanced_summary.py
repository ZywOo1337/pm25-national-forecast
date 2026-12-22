"""Short, evidence-led interpretation; no training or tuning."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_gan import ROOT,fingerprint,write_json,stamp

LOSS=ROOT/'results/balanced_loss_v1'
MIX=ROOT/'results/balanced_mix_v1'


def main():
    assert json.loads((LOSS/'verification.json').read_text())['status']=='passed'
    assert json.loads((MIX/'verification.json').read_text())['status']=='passed'
    lm=pd.read_csv(LOSS/'metrics.csv');mm=pd.read_csv(MIX/'metrics.csv')
    ld=pd.read_csv(LOSS/'cross_period_decisions.csv');md=pd.read_csv(MIX/'cross_period_decisions.csv')
    ci=pd.read_csv(MIX/'paired_intervals.csv');alpha=pd.read_csv(MIX/'selected_alpha.csv')
    def row(table,method,split):
        return table.loc[table.kind.eq(method)&table.seed.eq('ensemble')&table.split.eq(split)].iloc[0]
    def state(table,comparison,group):
        return table.loc[table.comparison.eq(comparison)&table.group.eq(group),'stable_both_development_periods'].iloc[0]
    def wording(result):
        return {'decrease':'稳定下降','increase':'稳定上升','not_established':'尚无跨期稳定证据'}[result]
    shown=['REGION','REGION_W2','REGION_LDS','REGION_BMC','EP_BMC','NN_LABEL_BMC','GAN_BMC',
           'MIX_REGION_W2','MIX_REGION_LDS','MIX_REGION_BMC','MIX_EP_BMC','MIX_NN_LABEL_BMC','MIX_GAN_BMC',
           'MIX_EP_W2','MIX_NN_LABEL_W2','MIX_GAN_W2']
    records=[]
    for method in shown:
        table=mm if method.startswith('MIX_') else lm
        a=row(table,method,'development_test');b=row(table,method,'development_2024')
        records.append(dict(method=method,overall_2023=a.RMSE,high_2023=a.RMSE_high,overall_2024=b.RMSE,high_2024=b.RMSE_high))
    text='# Balanced MSE 与整体误差预算集成：阶段判断\n\n'
    text+='本轮实际完成12个新预测器、36份模型全量重放及9个固定规则集成的81份独立预测重放。使用199万真实训练窗口与相同全国REGION输入，本机4060即可完成。没有新GAN训练，没有删除真实高峰；2025仍未用于浓度分析、预测或选方案。\n\n'
    text+='此次学习的是[CVPR 2022 Oral 的 Balanced MSE](https://openaccess.thecvf.com/content/CVPR2022/html/Ren_Balanced_MSE_for_Imbalanced_Visual_Regression_CVPR_2022_paper.html)与[作者BMC实现](https://github.com/jiawei-ren/BalancedMSE)，不是原创损失。RankSim/Rank-N-Contrast/ConR的核查与未实现边界见[文献补充](顶会损失对照与创新路线_20261011.md)。\n\n'
    text+='## 可以直接读到的结果\n\n'+pd.DataFrame(records).round(4).to_markdown(index=False)
    text+='\n\n单位μg/m³；high为真实次日日均PM2.5>75。2024只覆盖1月1日至10月26日，两期都已用于开发，不能称作盲测。\n\n'
    text+='## 纯BMC的收益与费用\n\n'
    for group in ['overall','high']:
        text+='REGION_BMC − REGION 的'+('整体' if group=='overall' else '高污染')+'误差：'+wording(state(ld,'REGION_BMC - REGION',group))+'。\n\n'
    text+='仅降低high RMSE不足以决定替换主模型，还要检查整体误差、误报和2022选择目标。原始BMC的所有结果保留，避免只报告后处理的有利部分。\n\n'
    text+='## 相同2022预算下的集成\n\n'
    text+='所有方案共享REGION锚模型，α在0—1的41个候选中用2022选择：整体RMSE≤原模型+0.1，再最小化原定整体/高污染等权目标。同一α用于三个seed；没有依据2023/2024重新调比例。\n\n'
    text+=alpha[['kind','alpha','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    best_validation=alpha.sort_values('selection_score').iloc[0]
    text+='\n\n九个预算集成中2022分数最低的是'+best_validation['kind']+'（α='+str(best_validation['alpha'])+'）。这是验证集排名，不是根据2023/2024挑方法。不能只拿BMC集成与未集成W2比较；相同规则下的W2供体/GAN集成也必须保留。\n\n'
    text+='\n\n'+md.to_markdown(index=False)+'\n\n'
    text+='稳定方向要求两期集成7/14/28日区间排除0且三个seed在两期的六个点估计同向；六个点估计不是六次独立训练，日期块区间也不包含重新训练模型的不确定性。\n\n'
    complete_wins=[]
    for comparison in md.comparison.unique():
        p=md.loc[md.comparison.eq(comparison)]
        if p.stable_both_development_periods.eq('decrease').all():complete_wins.append(comparison)
    text+='两个开发期、全部seed和三种块长同时支持整体与高污染误差下降的预定比较：'+('；'.join(complete_wins) if complete_wins else '没有。现阶段不能宣称取得全面稳定优势')+'。\n\n'
    text+='![预算集成权衡](../results/balanced_mix_v1/bounded_mix_tradeoff.png)\n\n'
    primary=ci.loc[ci.comparison.isin(['MIX_REGION_BMC - REGION','MIX_REGION_BMC - REGION_W2','MIX_REGION_BMC - MIX_REGION_W2','MIX_GAN_BMC - MIX_NN_LABEL_BMC'])&ci.block_days.eq(14)]
    text+='14日配对日期块95%区间（左减右；负值改善）：\n\n'+primary.round(4).to_markdown(index=False)+'\n\n'
    costs=pd.read_csv(MIX/'development_budget_costs.csv')
    text+='2022的0.1预算是否延续到开发期（所有方案，不隐藏费用）：\n\n'+costs.round(4).to_markdown(index=False)+'\n\n'
    text+='更实用的折中来自既有W2方案的混合。MIX_NN_LABEL_W2虽在2022排名最低，其2024整体费用仍需与0.1预算对照；MIX_GAN_W2也有尾部收益，但不能因它在已查看开发期的费用较小，就越过验证选择或宣称GAN必要。\n\n'
    text+='## GAN是否多贡献了什么\n\n'
    for comparison in ['MIX_GAN_BMC - MIX_EP_BMC','MIX_GAN_BMC - MIX_NN_LABEL_BMC']:
        text+=comparison+'：整体'+wording(state(md,comparison,'overall'))+'，高污染'+wording(state(md,comparison,'high'))+'。\n\n'
    text+='如未同时可靠超过强非GAN供体，不应声称GAN必要。混合比例和加权损失都属于已知手段，可提高候选系统的实用性，但不能代替机制创新的论证。\n\n'
    alarm=pd.read_csv(MIX/'validation_budget_alarm_metrics.csv')
    text+='## 相同2022误报预算的诊断\n\n'
    text+='下表使用2022负例2%分位阈值，真实事件始终定义为y>75。未来实际FPR可能变化；召回差异不是严格相同未来FPR下的排序优势。\n\n'
    p=alarm.loc[alarm.nominal_validation_FPR.eq(.02)&alarm.kind.isin(['REGION','REGION_W2','MIX_REGION_BMC','MIX_EP_BMC','MIX_NN_LABEL_BMC','MIX_GAN_BMC','MIX_NN_LABEL_W2','MIX_GAN_W2'])&alarm.split.ne('validation')]
    text+=p[['kind','split','cut','recall','precision','false_positive_rate','F1']].round(4).to_markdown(index=False)+'\n\n'
    figdir=ROOT/'reports/balanced_figures';figdir.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    names=alpha['kind'].tolist()
    for ax,split,title in zip(axes,['development_test','development_2024'],['2023 viewed development','2024 Jan-Oct viewed development']):
        data=costs.loc[costs.split.eq(split)].set_index('kind')
        for i,name in enumerate(names):
            r=data.loc[name];marker='o' if name.endswith('BMC') else ('s' if name.endswith('LDS') else '^')
            ax.scatter(r.delta_overall_vs_REGION,r.delta_high_vs_REGION,s=50,color=plt.get_cmap('tab10')(i),marker=marker,label=name)
        ax.axvline(.1,color='black',linestyle='--',linewidth=1)
        ax.set(xlabel='Overall RMSE change vs REGION (ug/m3)',ylabel='High RMSE change vs REGION (ug/m3)',title=title)
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8)
    fig.suptitle('All 9 validation-selected blends; dashed line: +0.1 overall budget')
    fig.tight_layout(rect=(0,.20,1,.95))
    for ext in ['png','pdf','svg']:fig.savefig(figdir/f'all_budget_mixtures.{ext}',dpi=220)
    plt.close(fig)
    text+='![九个预算集成的实际费用与尾部收益](balanced_figures/all_budget_mixtures.png)\n\n'
    text+='## 下一步的边界\n\n'
    text+='先以这轮同信息强对照判断损失、集成和生成的独立贡献，暂不继续根据开发误差加一轮GAN约束网格。若预算集成保留为候选，就要把其原模型、来源模型、α和预处理一起固定；确认前还需统一更强预测基线与拟投稿所需消融。2025继续留给完整方案冻结后的独立时间确认，不能用于筛选创新方案。\n\n'
    text+='高峰突发、不同地区的相同日均浓度对应不同过程，是值得研究的任务假设；需可观测历史信息、清楚的数学定义与强控制来证明，不能把新增网络层或复制顶会损失作为新颖性。\n\n'
    text+='[BMC完整报告](../results/balanced_loss_v1/全国BalancedMSE对照报告.md)、[集成完整报告](../results/balanced_mix_v1/全国预算约束集成报告.md)、[训练协议](../BALANCED_LOSS_PROTOCOL.md)、[集成协议](../BALANCED_MIX_PROTOCOL.md)、[BMC全部指标](../results/balanced_loss_v1/metrics.csv)、[集成全部指标](../results/balanced_mix_v1/metrics.csv)。全部区间未经多重比较校正，探索性结论不等同发表级证明。\n'
    report=ROOT/'reports/BMC与预算集成阶段判断.md';report.write_text(text,encoding='utf8')
    write_json(MIX/'summary_completion.json',dict(status='complete',report=str(report.relative_to(ROOT)),report_sha256=fingerprint(report),
        source_sha256=fingerprint(__import__('pathlib').Path(__file__)),created_at=stamp(),stable_joint_comparisons=complete_wins))
    print(text[:950],flush=True);print('BALANCED SUMMARY COMPLETE',flush=True)


if __name__=='__main__':main()
