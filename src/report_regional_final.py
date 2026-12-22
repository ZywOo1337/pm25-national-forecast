"""Joint conclusion only after core, pure OOF and same-dose sham verification pass."""
import json
import time
import pandas as pd
from national_gan import ROOT,fingerprint,write_json,stamp

CORE=ROOT/'results/regional_generation_v2'
DOSE=ROOT/'results/regional_gate_dose_v1'
OOF=ROOT/'results/pure_monitor_oof_v1'


def main():
    while not (DOSE/'verification.json').exists():time.sleep(20)
    verified={p:json.loads((p/'verification.json').read_text()) for p in [CORE,DOSE,OOF]}
    for v in verified.values():assert v['status']=='passed'
    total=sum(len(v['full_prediction_reload']) for v in verified.values());assert total==123
    metrics=pd.read_csv(DOSE/'metrics.csv');summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high','bias_high']]
    main_evidence=pd.read_csv(CORE/'mechanism_evidence.csv')
    dose_ci=pd.read_csv(DOSE/'paired_intervals.csv');dose_seeds=pd.read_csv(DOSE/'per_seed_effects.csv');extra=[]
    for split in ['development_test','development_2024']:
        for comparison in ['GAN_GATE_MSE - GAN_SHAM_MSE','DONOR_GATE_MSE - DONOR_SHAM_MSE']:
            for group,key in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
                ci=dose_ci.loc[dose_ci.split.eq(split)&dose_ci.comparison.eq(comparison)&dose_ci.group.eq(group)]
                seeds=dose_seeds.loc[dose_seeds.split.eq(split)&dose_seeds.comparison.eq(comparison)];mid=ci.loc[ci.block_days.eq(14)].iloc[0]
                extra.append(dict(split=split,comparison=comparison,group=group,delta_RMSE=mid.delta_RMSE,ci_low=mid.ci_low,ci_high=mid.ci_high,
                    all_seeds_and_blocks_support_decrease=bool(ci.ci_high.lt(0).all() and seeds[key].lt(0).all())))
    extra=pd.DataFrame(extra);extra.to_csv(DOSE/'dose_evidence.csv',index=False)
    targets=['GAN_MSE - DONOR_MSE','GAN_W2 - DONOR_W2','GAN_GATE_MSE - DONOR_GATE_MSE','GAN_GATE_MSE - GAN_MSE']
    relevant=pd.concat([main_evidence.loc[main_evidence.comparison.isin(targets)],extra],ignore_index=True)
    stable=[]
    for (comparison,group),part in relevant.groupby(['comparison','group']):
        if len(part)==2 and part.all_seeds_and_blocks_support_decrease.all():stable.append(comparison+' / '+group)
    statement=('在两个开发时期、全部三种子与7/14/28日块中支持下降的核心比较：'+'；'.join(stable)+'。') if stable else '核心生成必要性和残差筛选质量比较尚未获得跨两个开发时期、全部种子与块长度的稳定下降证据。'
    text='# 全国邻站生成与支持筛选：本轮完整结论\n\n'+f'报告时间：{stamp()}。完成42次新预测器拟合（30主批、6纯监测OOF教师、6同剂量随机筛选）、3组新G/D；复用3个REGION基线。45个有效检查点，共123组全量预测重载通过。v1中止记录未计入有效实验。\n\n'
    text+=statement+' 全部区间逐项95%未作多重校正；2023/2024都已查看，是开发结果。\n\n'
    text+='本轮明确的正结果是GAN相对真实过程重复的高值改善：普通MSE高值RMSE在2023由40.380降到39.849（差−0.531，14日区间[−0.740,−0.320]），2024年1月1日至10月26日由41.406降到41.009（差−0.396，区间[−0.650,−0.115]）；全部三种子和7/14/28日块支持下降。整体误差相对真实重复差值区间跨零。\n\n'
    text+='这还不能证明神经生成器必要：GAN相对非GAN供体的普通MSE高值差为−0.150/−0.109，两个时期14日区间都跨零。W2下2024整体误差比供体下降0.182并通过全部种子/块检查，但2023稳定性不足，高值也无跨年可靠优势；不概括为GAN在所有指标无效或全面胜出。无扩充REGION仍有更低整体误差，完整代价见下表和告警/恢复结果。\n\n'
    text+='本版残差筛选不作为已成立的创新：GAN_GATE比未筛选GAN的高值误差在两时期增加0.405/0.315，全部三种子方向为增加且三个块区间都在零以上。同接受剂量随机选择消融中，2023 GAN_GATE比GAN_SHAM高值误差增加0.282（14日区间[0.111,0.477]）；2024增加0.086但区间[−0.073,0.251]跨零。没有证据支持该残差规则稳定优于随机选择。这一结论限于当前弱信息教师和固定分位规则，不否定所有OOF或所有生成方法。\n\n'
    text+='![核心机制配对区间](regional_figures/core_mechanism_intervals.png)\n\n'
    text+='研究问题依次是：新增邻站信息后的同输入强基线如何；GAN是否超过真实重复与非GAN供体；支持筛选是否超过同接受剂量的随机回退。REGION信息选择仅用此前2022普通MSE验证评分，不按2023/2024挑信息；推理只用过去七日。全部1992472真实训练行保留，增强各有199248同锚点额外行，实际早停/总步数有差异。\n\n'
    text+=summary.round(4).to_markdown(index=False)
    text+='\n\n![整体与高值误差代价](regional_figures/error_tradeoffs.png)\n\n'
    text+='\n\n生成必要性与筛选增量（负值为改善，显示14日区间，最后列同时检查另外两块和所有种子）：\n\n'+relevant.round(4).to_markdown(index=False)
    coverage=pd.read_csv(CORE/'gate_coverage.csv').groupby('kind')[['n','missing','rejected','accepted']].sum();coverage['accepted_fraction']=coverage.accepted/coverage.n
    text+='\n\n真实回退与接受剂量（重复锚点按出现次数计）：\n\n'+coverage.round(4).to_markdown()
    masks=verified[DOSE]['mask_checks'];text+='\n\n随机筛选每个类别/原点状态/纯监测簇/OOF年份的接受次数和缺失回退位置与实际筛选相同，独立分组计数核验通过。仅随机改变是否保留哪个候选；六组mask重放一致，位置变化见[消融完整报告](../results/regional_gate_dose_v1/同剂量筛选消融报告.md)。没有稳定的GATE−SHAM改善时，不能把GATE相对未筛选的效果单独解释为残差质量判别的收益。\n\n'
    alarms=pd.read_csv(CORE/'validation_cut_alarm_metrics.csv');more=pd.read_csv(DOSE/'validation_cut_alarm_metrics.csv');alarms=pd.concat([alarms,more],ignore_index=True)
    q=alarms.loc[alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)]
    text+='验证负类2%目标切点下的点估计（开发FPR不保证等于2%，不作概率校准或显著性结论）：\n\n'+q[['kind','split','recall','false_positive_rate','precision']].round(4).to_markdown(index=False)
    stages=pd.read_csv(DOSE/'stage_metrics.csv');s=stages.loc[stages.group.isin(['recovery','onset_above150_origin_last_low'])]
    text+='\n\n恢复及原点末次小时仍低的严重日均起涨：\n\n'+s.round(4).to_markdown(index=False)
    text+='\n\n流程核查修正：旧LAST OOF教师实际含气象，被代码审查发现后，v1在下游训练前中止，日志和源保持。重新拟合六折纯监测教师，气象26位置严格零且代码不读气象数值；v2 GAN/AP/预测器也只用监测信息。样本资格仍是历史匹配队列，不概括为全部2030站；教师仅seed42、无邻站信息，缺失支持明确回退真实标签。接受区间是训练外折残差分位启发式，无conformal覆盖或因果保证。生成只改变标签，不增加独立历史场景；LDS扩充、TCN以及HDAY各约束单项消融尚未做。\n\n'
    text+='2025的372原始文件只完成收集和元数据核验，本轮没有读取其浓度分布或预测误差。整个最终方法与对照冻结后再确认。近期残差增强并非空白，见[查新补充](残差增强查新补充_20261010.md)及[CRDA原文](https://proceedings.mlr.press/v306/mohebbi26a.html)；未复现其基线，不保证原创或优于该论文。\n\n'
    text+='完整材料：[主批图表与核验](../results/regional_generation_v2/全国同邻站生成支持实验报告.md)、[同剂量消融](../results/regional_gate_dose_v1/同剂量筛选消融报告.md)、[纯监测OOF](../results/pure_monitor_oof_v1/纯监测OOF支持报告.md)。各目录metrics.csv、paired_intervals.csv、per_seed_effects.csv、verification.json可逐项复核。\n'
    report=ROOT/'reports/全国邻站生成与支持筛选完整结论.md';report.write_text(text,encoding='utf-8')
    readme=ROOT/'README.md';old=readme.read_text(encoding='utf-8');start='<!-- REGIONAL_JOINT_START -->';end='<!-- REGIONAL_JOINT_END -->'
    block=start+'\n\n2026-10-10全国同邻站信息生成/筛选及同剂量消融全部完成：42新预测器（含6纯监测OOF）、3新G/D、3复用基线、123组完整预测重载。GAN相对真实重复有跨年高值改善，但尚未可靠超过非GAN供体；当前OOF筛选高值误差增加，随机同剂量消融没有支持该规则稳定更优。'+statement+' 先看[本轮完整结论](reports/全国邻站生成与支持筛选完整结论.md)。2023/2024是开发，2025尚未评估。\n\n'+end
    if start in old:
        a=old.index(start);b=old.index(end,a)+len(end);old=old[:a]+block+old[b:]
    else:
        title,rest=old.split('\n',1);old=title+'\n\n'+block+'\n'+rest
    readme.write_text(old,encoding='utf-8')
    write_json(DOSE/'joint_completion.json',dict(status='complete',new_forecasters=42,new_generators=3,reused_forecasters=3,total_full_replays=total,
        stable_core_comparisons=stable,report_sha256=fingerprint(report),source_sha256=fingerprint(__file__)))
    print(statement,flush=True);print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
