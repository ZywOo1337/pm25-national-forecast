"""Summarize verified mechanism effects without selecting on development errors."""
import json
import time
import numpy as np
import pandas as pd
from regional_generation_v2 import ROOT,OUTPUT,OOF
from national_gan import fingerprint,write_json,stamp


def main():
    while not (OUTPUT/'verification.json').exists():time.sleep(20)
    verification=json.loads((OUTPUT/'verification.json').read_text());assert verification['status']=='passed'
    metrics=pd.read_csv(OUTPUT/'metrics.csv');evidence=pd.read_csv(OUTPUT/'mechanism_evidence.csv')
    coverage=pd.read_csv(OUTPUT/'gate_coverage.csv').groupby('kind')[['n','missing','rejected','accepted']].sum().reset_index()
    coverage['acceptance_fraction']=coverage.accepted/coverage.n
    summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high','bias_high']]
    comparisons=['GAN_MSE - DONOR_MSE','GAN_W2 - DONOR_W2','GAN_GATE_MSE - DONOR_GATE_MSE',
        'GAN_GATE_MSE - GAN_MSE','DONOR_GATE_MSE - DONOR_MSE','GAN_GATE_MSE - EP_MSE']
    primary=evidence.loc[evidence.comparison.isin(comparisons)]
    stable=[]
    for (comparison,group),part in primary.groupby(['comparison','group']):
        if len(part)==2 and part.all_seeds_and_blocks_support_decrease.all():stable.append(comparison+' / '+group)
    statement=('以下比较在两个已查看开发时期、三个种子与7/14/28日块中都支持下降：'+ '；'.join(stable)+'。') if stable else '核心生成/筛选比较没有在两个开发时期、全部种子和块长度上同时获得稳定下降证据。'
    text='# 同邻站信息生成与OOF支持：本轮判断\n\n'+f'报告时间：{stamp()}。新增30个下游预测器、6个纯监测OOF教师、3组新G/D；复用3个REGION基线。六个外折与33个下游模型共105组全量预测重载通过。所有预测器相同74位置与初始化、REGION信息；该信息组按上一轮2022普通MSE验证选择。全部1992472真实训练行保留，扩充方法每轮199248同锚点额外行。\n\n'
    text+=statement+' 逐项95%区间未多重校正，2023/2024都已查看，属于开发结果。\n\n'
    text+=summary.round(4).to_markdown(index=False)
    text+='\n\n核心机制比较（左减右，负为改善；区间为14日块，最后列还要求另外两块及所有种子）：\n\n'+primary.round(4).to_markdown(index=False)
    text+='\n\nOOF筛选覆盖（重复锚点按出现次数计）：\n\n'+coverage.round(4).to_markdown(index=False)
    alarms=pd.read_csv(OUTPUT/'validation_cut_alarm_metrics.csv')
    alarms=alarms.loc[alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)]
    text+='\n\n2022负类2%目标固定切点下的点估计：\n\n'+alarms[['kind','split','recall','false_positive_rate','precision']].round(4).to_markdown(index=False)
    stages=pd.read_csv(OUTPUT/'stage_metrics.csv');stages=stages.loc[stages.group.isin(['recovery','onset_above150_origin_last_low'])]
    text+='\n\n恢复与严重低原点起涨：\n\n'+stages.round(4).to_markdown(index=False)
    text+='\n\n支持使用本轮重跑的纯监测LAST六折教师，缺少REGION信息，仅seed42固定10轮；缺失或越界回退真实接收标签，供体和GAN同筛选规则。不声称conformal覆盖、概率校准或独立历史场景增强。旧含气象教师在代码核查中被发现，因此v1在下游训练前中止，v2重新建立纯监测链路，旧记录保留。G/D、纯AP和下游预测器全部不使用气象数值；样本资格仍继承历史匹配队列。\n\n'
    text+='下一步由这些固定对照判断生成是否必要；若没有超过非GAN供体，应保留负结果并收缩方法主张。当前没有同信息HBASE/HDAY单项约束消融、LDS扩充或TCN支持筛选实验。2025继续留待整个最终方法与对照冻结后确认，本轮没有查看其浓度分布或模型误差。\n\n'
    text+='[完整图表与核验](../results/regional_generation_v2/全国同邻站生成支持实验报告.md)；[纯监测OOF支持](../results/pure_monitor_oof_v1/纯监测OOF支持报告.md)。[CRDA 2026](https://proceedings.mlr.press/v306/mohebbi26a.html)已研究残差与特征扰动回归增强，本组合尚需逐式查新，未实现CRDA基线，不保证原创或优于该论文。\n'
    report=ROOT/'reports/邻站生成支持阶段判断.md';report.write_text(text,encoding='utf-8')
    readme=ROOT/'README.md';old=readme.read_text(encoding='utf-8');start='<!-- REGIONAL_GENERATION_START -->';end='<!-- REGIONAL_GENERATION_END -->'
    block=start+'\n\n2026-10-10同邻站信息生成/筛选对照完成：30新下游预测器、6纯监测OOF教师、3新G/D、3复用基线，105组全量预测重载通过。'+statement+' 见[阶段判断](reports/邻站生成支持阶段判断.md)、[完整报告](results/regional_generation_v2/全国同邻站生成支持实验报告.md)。2023/2024是开发，2025尚未评估。\n\n'+end
    if start in old:
        a=old.index(start);b=old.index(end,a)+len(end);old=old[:a]+block+old[b:]
    else:
        title,rest=old.split('\n',1);old=title+'\n\n'+block+'\n'+rest
    readme.write_text(old,encoding='utf-8')
    write_json(OUTPUT/'judgment_completion.json',dict(status='complete',stable_core_comparisons=stable,report_sha256=fingerprint(report),source_sha256=fingerprint(__file__)))
    print(statement,flush=True);print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
