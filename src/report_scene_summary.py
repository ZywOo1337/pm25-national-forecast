"""Evidence-led interpretation after scene dependence verification."""
import json
import time
import pandas as pd
from scene_dependence import ROOT,OUTPUT
from national_gan import fingerprint,write_json,stamp


def main():
    while not (OUTPUT/'verification.json').exists():time.sleep(20)
    v=json.loads((OUTPUT/'verification.json').read_text());assert v['status']=='passed' and len(v['full_prediction_reload'])==72
    metrics=pd.read_csv(OUTPUT/'metrics.csv');evidence=pd.read_csv(OUTPUT/'mechanism_evidence.csv')
    summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high','bias_high']]
    stable=[]
    for (comparison,group),part in evidence.groupby(['comparison','group']):
        if len(part)==2 and part.all_seeds_and_blocks_support_decrease.all():stable.append(comparison+' / '+group)
    statement=('两个开发时期、三种子及7/14/28日块均支持下降的比较：'+'；'.join(stable)+'。') if stable else '本轮没有比较在两个开发时期、全部种子和块长度上同时得到稳定下降证据。'
    text='# 历史场景供体与可观测依赖：本轮判断\n\n'+f'报告时间：{stamp()}。新增24预测器、6组G/D，72组完整预测重载通过。全1,992,472真实行保留，各增强每轮199,248同锚点额外行；输入统一REGION、74位置，气象和自身新增PM10为零，标准化/初始化/验证选择规则相同。\n\n'
    text+=statement+' 2023及2024年1月1日至10月26日均为已查看开发时期；逐项95%区间未多重校正。\n\n'
    text+='最明确的局部正结果来自非GAN近邻标签供体：W2下整体RMSE在2023由15.360降到15.240（差−0.120，14日区间[−0.190,−0.056]），2024由15.450降到15.301（差−0.149，区间[−0.210,−0.094]），全部种子和7/14/28日块支持下降。但高值RMSE分别增加0.163/0.090，2023的14日区间[0.008,0.318]在零以上，因此不是整体/高值全面改进。普通MSE近邻标签没有稳定超过旧供体。\n\n'
    text+='小时增量转移未得到支持：普通MSE相对同供体标签转移的整体RMSE增加0.197/0.141；2023区间[0.088,0.309]支持变差，2024区间跨零。约28%的合成标签被投影回类别范围，说明可迁移假设与类别支撑之间存在较多冲突，不能把转移当作有效新机制；真实数据和峰值完全未改写。\n\n'
    text+='新增协方差项尚未增强极端预测。RCOV普通MSE比原GAN高值RMSE在2023/2024增加0.179/0.259，两个14日区间[0.062,0.297]/[0.032,0.428]都在零以上，三个种子方向也都为增加。2023整体误差下降0.037并通过种子/块检查，但2024整体差区间跨零。RCOV与强近邻标签供体的高值差区间在两时期均跨零。HCOV也未显示可靠跨年优势。RCOV优于较差的NN_HOUR整体误差不构成神经生成必要性的证据。\n\n'
    text+='训练诊断中，加入区域项降低了末次PM10协方差误差，但末次PM2.5与区域差值的误差反而增大，约束没有均衡恢复所有统计依赖。这些诊断仅来自训练期2048行，不是未来预测成绩；低阶统计匹配与下游高污染精度需分开检验。本轮保留原GAN和强非GAN供体，新增转移/协方差项暂不作为已成立创新。\n\n'
    text+='![机制配对区间](scene_figures/scene_mechanism_intervals.png)\n\n'
    text+=summary.round(4).to_markdown(index=False)
    text+='\n\n固定主要比较（14日区间；最后列还要求另外两块与所有种子）：\n\n'+evidence.round(4).to_markdown(index=False)
    text+='\n\nNN_LABEL与NN_HOUR同供体，对比直接标签转移与末次小时增量转移；代表银行每组最多4096，排除自身/同代理过程/诊断供体，近邻最多32，不称全池精确搜索。仅合成标签的类别支撑投影率见下表，真实峰值保留。\n\n'+pd.read_csv(OUTPUT/'nearest_transfer_diagnostics.csv').to_markdown(index=False)
    text+='\n\nHCOV在原GAN上加入末次小时协方差；RCOV保持该项并增加区域三字段约束，构成分步消融。它们均保留日均分布项，所有新增约束固定0.1。协方差体现统计依赖，缺失值不参与；区域差值可能来自不同邻站集合，不是风向、同站物理趋势或因果规律。训练期生成协方差诊断不能代替下游表现。\n\n'
    stages=pd.read_csv(OUTPUT/'stage_metrics.csv');stages=stages.loc[stages.group.isin(['recovery','onset_above150_origin_last_low'])]
    text+='恢复/严重低原点起涨代价：\n\n'+stages.round(4).to_markdown(index=False)
    text+='\n\n[完整图表与核验](../results/scene_dependence_v1/全国场景供体与协方差生成报告.md)。相对强场景供体的增量与单项约束结果须稳定，才支持有限生成贡献。保留负结果和代价。当前仅生成标签，尚无独立历史场景、完整气象、PDE/DI/RI、未见站或新时期确认。2025仍未查看浓度/模型误差，保留给整个方法冻结后的确认。\n\n'
    text+='[McGan原文2017](https://proceedings.mlr.press/v70/mroueh17a.html)已研究均值/协方差匹配；本组合不保证原创，也未复现McGan/COT-GAN/CRDA进行头对头比较。创新定位须结合具体机制、强控制及新时期证据。\n'
    report=ROOT/'reports/场景供体与依赖生成阶段判断.md';report.write_text(text,encoding='utf-8')
    readme=ROOT/'README.md';old=readme.read_text(encoding='utf-8');start='<!-- SCENE_DEPENDENCE_START -->';end='<!-- SCENE_DEPENDENCE_END -->'
    block=start+'\n\n历史场景供体/末次小时及区域协方差消融完成24新预测器、6新G/D、72组完整预测重载。近邻标签W2有跨年整体收益但高值代价；小时增量转移和新增协方差没有稳定增强高污染预测。'+statement+' 见[阶段判断](reports/场景供体与依赖生成阶段判断.md)和[完整报告](results/scene_dependence_v1/全国场景供体与协方差生成报告.md)。2023/2024是开发，2025未评估。\n\n'+end
    if start in old:
        a=old.index(start);b=old.index(end,a)+len(end);old=old[:a]+block+old[b:]
    else:
        title,rest=old.split('\n',1);old=title+'\n\n'+block+'\n'+rest
    readme.write_text(old,encoding='utf-8')
    write_json(OUTPUT/'judgment_completion.json',dict(status='complete',stable_comparisons=stable,new_forecasters=24,new_generators=6,full_replays=72,report_sha256=fingerprint(report),source_sha256=fingerprint(__file__)))
    print(statement,flush=True);print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
