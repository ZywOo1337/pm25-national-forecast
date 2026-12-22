"""Outcome-led local report without model selection or new comparisons."""
import json
import pandas as pd
from national_gan import ROOT,fingerprint,write_json,stamp

OUTPUT=ROOT/'results/strong_baseline_v1'


def main():
    v=json.loads((OUTPUT/'verification.json').read_text(encoding='utf8'));assert v['status']=='passed'
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf8'))
    metrics=pd.read_csv(OUTPUT/'metrics.csv');decisions=pd.read_csv(OUTPUT/'cross_period_decisions.csv')
    ci=pd.read_csv(OUTPUT/'paired_intervals.csv');budget=pd.read_csv(OUTPUT/'training_budget.csv')
    rows=[]
    for method in ['LSTM_MSE','LSTM_W2','MLP_MSE','MLP_W2','TCN_MSE','TCN_W2','LGBM_MSE','LGBM_W2']:
        a=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq('development_test')].iloc[0]
        b=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq('development_2024')].iloc[0]
        rows.append(dict(method=method,overall_2023=a.RMSE,high_2023=a.RMSE_high,overall_2024=b.RMSE,high_2024=b.RMSE_high))
    wins=[]
    for comparison,p in decisions.groupby('comparison',sort=False):
        if p.stable_both_development_periods.eq('decrease').all():wins.append(comparison)
    text='# 全国同信息强预测器：阶段判断\n\n'
    text+='18个正式预测器完成：MLP/TCN/LightGBM × MSE/W2 × 3seed；原LSTM两种损失的6个参考只读复用。54份新模型全量预测独立缓存重放通过，100个窗口原始信息重构和六项语义检查通过。未使用2025浓度或模型误差，无新GAN训练。\n\n'
    text+='## 2022固定选择\n\n'
    text+='验证优先方法为 **'+selection['validation_priority']+'**。所有18个新模型及其2022预测都完成后才冻结选择，随后评价2023/2024，不能根据后者更换最优方法。\n\n'
    text+=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation'),['kind','RMSE','RMSE_high','selection_score']].sort_values('selection_score').round(4).to_markdown(index=False)
    text+='\n\n## 实际开发期表现\n\n'+pd.DataFrame(rows).round(4).to_markdown(index=False)
    text+='\n\n单位μg/m³；high是真实y>75。2024只到10月26日，两期均已查看，未作为独立盲测。\n\n![骨干和权重折中](../results/strong_baseline_v1/backbone_tradeoff.png)\n\n'
    text+='本轮判断：同信息下直接替换骨干没有获得全面稳定收益。TCN_W2的验证分数略好，不能据此忽略它在开发期未稳定超过LSTM_W2；两个开发期整体误差点估计均较高，高污染误差在2023略低、2024略高。当前LightGBM配置对同loss的LSTM在整体/高污染两项均跨期稳定变差。它只说明这个固定配方的结果，不证明树模型普遍不适用。原LSTM仍是重要参考，TCN可作为另一骨干控制，尚无根据把它称作明显更强的预测器。\n\n'
    text+='## 跨期稳定性\n\n'+decisions.to_markdown(index=False)
    text+='\n\n预定比较中同时支持整体与高污染RMSE跨两期下降：'+('；'.join(wins) if wins else '没有。不能宣称获得全面稳定优势')+'。\n\n'
    text+='稳定方向要求集成在两期的7/14/28日配对块区间排除零，且三seed在两期的六个点估计同向；并非六次独立训练。14对比较未做多重比较校正，仍属探索性开发证据。\n\n'
    text+=ci.loc[ci.block_days.eq(14)].round(4).to_markdown(index=False)+'\n\n'
    text+='## 实验是否公平\n\n'
    text+='相同1,992,472真实TRAIN窗口、相同7日监测历史、站点身份与季节/日均残差基数、相同TRAIN-only归一化。74维网络结构性零列去除后，树只有196个历史通道和4个元数据列。独立逐项重构通过，树站点是类别特征，验证bins来自TRAIN。没有通过加新信息或删难样本提高模型。\n\n'
    text+='算法预算和容量不同：MLP52,209参数，TCN42,993参数，旧LSTM42,017参数，树按实际轮数/叶数报告。固定配方未做全面超参搜索，因此结论只涉及这轮配置，不是所有模型类别最优性的证明。\n\n'
    text+=budget[['kind','seed','steps_run','best_step','unit','inference_parameters','tree_count','leaf_count','seconds']].round(3).to_markdown(index=False)+'\n\n'
    text+='训练前发现并修复JSON序列化比较与LightGBM Windows原生中文路径问题，初始源码、协议与修复差异保留；模型参数、数据没有因此改变。资源试测模型仅TRAIN十轮、没有验证选择、已经丢弃。分进程串行与磁盘缓存使本机可运行，不需要先申请服务器。\n\n'
    alarm=pd.read_csv(OUTPUT/'validation_budget_alarm_metrics.csv')
    text+='## 告警误报预算\n\n'
    text+='2022负例2%预算阈值的次级诊断，未来实际FPR可以漂移；不能只比较召回，也不能宣称未来误报保证。\n\n'
    text+=alarm.loc[alarm.seed.eq('ensemble')&alarm.nominal_validation_FPR.eq(.02)&alarm.split.ne('validation'),
        ['kind','split','cut','recall','precision','false_positive_rate','F1']].round(4).to_markdown(index=False)+'\n\n'
    text+='## 下一阶段如何接续\n\n'
    text+='本轮只解决骨干基准，尚未在新骨干上验证生成增强。若2022选出的骨干获得合理开发结果，下一独立协议在该骨干内比较无增强、同剂量真实高值重复、最近供体、原始GAN；相同输入/参数/随机性/训练样本预算，检验GAN是否超过强供体。若优先方法仍是原LSTM或强模型无法改善关键突发组，则先研究可观测小时和邻站过程，避免继续以同一历史重新标注标签来代替缺失预测信息。\n\n'
    text+='另外完成了[同输入标签增强的归因核验](标签增强归因检查_20261011.md)：24个TRAIN-only加权平方损失恒等式检查说明，当前同历史多标签可分解为权重与目标均值变化加常数。它不是新定理，不证明随机训练轨迹或效果等价，但提示下一阶段补权重/目标平滑控制。没有额外预测模型拟合或新开发期评价。\n\n'
    text+='结合本轮负结果，下一优先问题是输入的过程信息是否丢失：现阶段主要是日均及末次小时/区域摘要，先在保持同一cohort和标签的条件下，比较这些摘要与真实完整历史小时过程。只使用目标日前已观测的小时值，不能加入目标日污染或尚不明确可用时点的气象；要同时保留缺失/时间信息、相同容量与普通/W2控制。若小时过程也无稳定收益，再审查外部信息和不确定性；现有结果还不足以证明信息不足是唯一原因。正式小时实验须新协议，当前未运行。\n\n'
    text+='MLP/TCN/LightGBM是标准方法，不作为创新。[NeurIPS表格基准](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html)支持增加树对照的理由，其约万样本结论不直接外推本站约200万时序窗口。历史cohort仍继承天气资格筛选，不能宣称全部原始全国站点窗口。完整方案固定后才开启2025确认。\n\n'
    text+='[完整报告](../results/strong_baseline_v1/全国强预测器对照报告.md)、[全部指标](../results/strong_baseline_v1/metrics.csv)、[协议](../STRONG_BASELINE_PROTOCOL.md)、[重放核验](../results/strong_baseline_v1/verification.json)、[实际预算](../results/strong_baseline_v1/training_budget.csv)。VSCode任务 PM25: matched strong forecasting baselines；运行 run_strong_baseline.ps1 可保留完成checkpoint并复核。\n'
    report=ROOT/'reports/强预测器基线阶段判断.md';report.write_text(text,encoding='utf8')
    write_json(OUTPUT/'summary_completion.json',dict(status='complete',report=str(report.relative_to(ROOT)),report_sha256=fingerprint(report),
        source_sha256=fingerprint(ROOT/'src/report_strong_summary.py'),created_at=stamp(),stable_joint_comparisons=wins,
        validation_priority=selection['validation_priority']))
    print('STRONG BASELINE SUMMARY COMPLETE; validation_priority='+selection['validation_priority'],flush=True)


if __name__=='__main__':main()
