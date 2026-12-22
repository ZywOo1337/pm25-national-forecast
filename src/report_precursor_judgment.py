"""Compact evidence-led interpretation after independent precursor verification."""
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import time
import pandas as pd
from national_gan import ROOT,fingerprint,write_json
from precursor_train import OUTPUT


def main():
    while not (OUTPUT/'verification.json').exists():time.sleep(20)
    verification=json.loads((OUTPUT/'verification.json').read_text(encoding='utf-8'));assert verification['status']=='passed'
    metrics=pd.read_csv(OUTPUT/'metrics.csv');evidence=pd.read_csv(OUTPUT/'information_evidence.csv')
    summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high','bias_high']]
    supported=[]
    for comparison,part in evidence.groupby('comparison'):
        if len(part)==4 and part.all_block_lengths_and_seeds_support_decrease.all():supported.append(comparison)
    statement=('以下信息比较在两个已查看开发时期的整体和高值、全部种子与块长度中均支持下降：'+', '.join(supported)+'。') if supported else '没有信息比较同时通过两个开发时期的整体/高值、全部种子和块长度检查；局部改善与代价应分别解释。'
    text='# PM10 与邻站前驱信息：本轮判断\n\n'+f'完成时间：{datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d %H:%M:%S}。24个新增预测器、72组全量检查点重载通过，全部训练行保留，没有训练新GAN。\n\n'
    text+=statement+' 这是开发稳定性检查，不是独立确认；逐项95%区间没有多重校正。\n\n'
    text+='邻站信息是本轮最明确的整体误差改进：REGION相对BASE在2023/2024整体RMSE分别下降0.376/0.293，两个时期均通过三种子及7/14/28日块检查。高值RMSE分别下降1.154/0.975，但2024的14日区间跨零，因此高值跨年稳定性仍不足。PM10单独加入的收益较小；BOTH相对REGION的整体与高值14日区间在两年均跨零，尚未证明PM10在邻站信息之上有可靠增量。\n\n'
    text+='同信息下加强高值损失仍有代价。以2024三种子集成为例，BOTH→BOTH_LDS整体RMSE14.283→15.659，高值RMSE42.406→40.864；预测浓度>75时召回率68.03%→78.64%，负类误报率1.85%→3.32%，恢复期RMSE31.356→39.924。按2022负类误报目标2%冻结预测切点后，两者2024召回率为69.25%/68.44%，实际误报率1.96%/2.07%；固定浓度切点下的召回增幅不能直接当成同误报水平的优势。这里的告警数值仅作点估计描述，未证明差异显著。\n\n'
    text+='原点末次小时PM2.5仍≤75、次日日均起涨且>150的2024子组有90条，BOTH的RMSE274.700、预测>75比例10.00%；BOTH_LDS为267.604、23.33%。即使加入这些前驱信息，大部分这类严重突升仍未被提前识别，不能写成已解决极端事件预测。\n\n'
    text+=summary.round(4).to_markdown(index=False)
    text+='\n\n信息主比较：\n\n'+evidence.round(4).to_markdown(index=False)
    text+='\n\n所有方法同74输入宽度、同初始化，只有新信息启用方式不同；BASE/BOTH另补W2和LDS。信息收益与损失收益分开，生成尚未进入本批；模型能力、同信息强基线和误报/恢复代价均须保留。数据队列沿用原匹配资格，当前模型完全不使用气象。不同宽度旧50列模型不是本批容量控制，不能借跨版本数值直接归因信息。\n\n'
    text+='训练期已有粗颗粒/区域信号的关联证据，但观察关联不能替代预测效用。源3401日期两种日均、参考解析、邻站自身排除与顺序/缺失、训练期统计和模型信息掩码核验通过。邻站并非上风向，静态坐标历史版本与归档可得时点限制保留。\n\n'
    raw=ROOT/'data/air_2025_raw_v1'
    if (raw/'metadata_verification.json').exists():
        q=json.loads((raw/'metadata_verification.json').read_text(encoding='utf-8'));s=json.loads((raw/'collection_status.json').read_text(encoding='utf-8'))
        text+=f'后续未使用时期已准备{q["files_checked"]}个原始文件（2025全年及2024年末7天），{s["raw_bytes"]:,}字节，元数据状态{q["status"]}。仅下载/指纹/表头和日期小时类型核验，没有观测浓度分析或2025模型误差查看。[提供者说明](https://quotsoft.net/air/)载明单日监测点CSV格式与发布限制，来源仍是第三方归档。未检查逐站有效观测覆盖，不能将文件齐全写成逐站无缺测。\n\n'
    text+='下一阶段先按2022规则固定同信息强基线与少量候选，补齐相同信息下真实重采样/非GAN供体，再研究训练期OOF支持校准的生成增量。若本批信息无稳定收益，保留负结果并核查时序、邻站覆盖与窗口支持，不凭开发误差反复更换半径或阈值。2025用于完整机制最终冻结后的确认，避免先用来挑信息、再宣称同一时期对后续GAN仍未见。\n\n'
    text+='完整图表、告警/恢复/严重起涨、全部种子与区间见[本轮完整报告](../results/precursor_information_v1/全国前驱信息对照报告.md)。当前贡献尚需方法消融和新时期结果支撑，信息增加本身不保证算法原创。\n'
    report=ROOT/'reports/前驱信息阶段判断.md';report.write_text(text,encoding='utf-8')
    readme=ROOT/'README.md';old=readme.read_text(encoding='utf-8');start='<!-- PRECURSOR_REPORT_START -->';end='<!-- PRECURSOR_REPORT_END -->'
    intro='2026-10-10前驱信息消融已完成24模型、72组完整预测重载，所有方法同74位置、同初始化、纯监测，无新GAN。邻站信息在2023/2024的整体RMSE分别改善0.376/0.293，跨年高值稳定性仍不足，PM10在邻站之上的增量未得到可靠支持；LDS改善高值伴随整体/误报/恢复代价。'+statement+' 先看[阶段判断](reports/前驱信息阶段判断.md)和[完整报告](results/precursor_information_v1/全国前驱信息对照报告.md)。2023/2024仍开发；2025原始文件已准备，尚未查看预测误差。'
    block=start+'\n\n'+intro+'\n\n'+end
    if start in old:
        a=old.index(start);b=old.index(end,a)+len(end);new=old[:a]+block+old[b:]
    else:
        title,rest=old.split('\n',1);new=title+'\n\n'+block+'\n'+rest
    readme.write_text(new,encoding='utf-8')
    write_json(OUTPUT/'judgment_completion.json',dict(status='complete',new_forecasters=24,full_prediction_replays=len(verification['full_prediction_reload']),
        comparisons_supported_for_all_groups_years_blocks_seeds=supported,report_sha256=fingerprint(report),source_sha256=fingerprint(__file__)))
    print(statement,flush=True);print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
