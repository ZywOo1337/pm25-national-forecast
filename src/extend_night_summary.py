"""Complete the primary report with non-neural controls, alarm calibration and source audits."""
from datetime import datetime
import json
import time
import pandas as pd
from national_gan import ROOT,fingerprint,write_json

OUTPUT=ROOT/'results/night_finalize_v1'
DONOR=ROOT/'results/night_label_donor_v1'
ALARM=ROOT/'results/night_alarm_calibration_v1'
AUDIT=ROOT/'results/night_low_origin_source_audit_v1'


def main():
    deadline=datetime.now().replace(hour=5,minute=42,second=0,microsecond=0)
    while not ((OUTPUT/'summary_completion.json').exists() and all((p/'verification.json').exists() for p in [DONOR,ALARM,AUDIT])):
        if datetime.now()>=deadline:raise RuntimeError('Complete report withheld: some independent verification or primary summary missing')
        time.sleep(20)
    for p in [DONOR,ALARM,AUDIT]:assert json.loads((p/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    original=OUTPUT/'夜间全国实验推进报告.md'
    parent=json.loads((OUTPUT/'summary_completion.json').read_text(encoding='utf-8'));assert fingerprint(original)==parent['report_sha256']
    text=original.read_text(encoding='utf-8').replace('# 夜间全国实验推进与结论报告','# 夜间全国实验推进与结论完整报告',1)
    text=text.replace('本机完成108次新增预测器拟合','本机完成120次新增预测器拟合（108次主批、12次非GAN补充）',1)
    metrics=pd.read_csv(DONOR/'metrics.csv');ci=pd.read_csv(DONOR/'paired_intervals.csv')
    selected=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('development_test')&metrics.kind.str.contains('DONOR')]
    comparisons=['GROUP_DONOR_MSE - EPISODE_ROS','HDAY_MSE - CLASS_DONOR_MSE','HDAY_MSE - GROUP_DONOR_MSE',
                 'HPULSE_W2 - CLASS_DONOR_W2','HPULSE_W2 - GROUP_DONOR_W2']
    focused=ci.loc[ci.comparison.isin(comparisons)&ci.block_days.eq(14)]
    text+='\n\n## 非GAN强对照改变了贡献定位\n\n'+selected[['kind','RMSE','RMSE_high','bias_high']].round(4).to_markdown(index=False)
    text+='\n\n与真实过程重复及学习生成器的14日块差值：\n\n'+focused.round(4).to_markdown(index=False)
    text+='\n\n简单条件标签重采样也有高值收益；当前HDAY_MSE减GROUP_DONOR_MSE高值仅−0.0983，区间跨零；HPULSE_W2对GROUP_DONOR_W2也没有可靠优势。主批“比真实复制好”不能解释成“必须依赖GAN”，更不能保证原创性。12次补充是在root读取新增GAN开发指标前固定规则，但2023始终已用于开发，不追溯称盲测。没有TCN供体、跨年供体或分组/收缩独立消融。[完整供体报告](../night_label_donor_v1/非GAN标签供体对照报告.md)。\n\n'
    operating=pd.read_csv(ALARM/'operating_metrics.csv');ranking=pd.read_csv(ALARM/'ranking_metrics.csv')
    q=operating.loc[operating.study.eq('monitor_confirmation_v1')&operating.seed.eq('ensemble')&operating.split.eq('confirmation')&operating.nominal_validation_FPR.eq(.02)]
    text+='## 告警排序与决策切点\n\n2024纯监测：预测切点只从2022验证负例按2%目标误报率推导，真实事件保持y>75。实际确认误报率并不必然等于2%，必须同时报告：\n\n'+q[['kind','prediction_cut','recall','precision','false_positive_rate']].round(4).to_markdown(index=False)
    r=ranking.loc[ranking.study.eq('monitor_confirmation_v1')&ranking.seed.eq('ensemble')&ranking.split.eq('confirmation')]
    text+='\n\n连续预测的风险排序诊断：\n\n'+r[['kind','ROC_AUC','average_precision']].round(4).to_markdown(index=False)
    text+='\n\n验证期2%切点下，LAST/WEIGHT2的确认召回约67.16%/67.41%，实际FPR约1.85%/1.91%；原固定75切点下约66.32%/73.72%，实际FPR约1.78%/2.53%。标定后大幅召回差缩小，提示固定切点的提高与预测整体上移有关，不能等同于排序能力已大幅提高。LDS的相应召回约66.87%、实际FPR约2.05%。这些是点估计，不是显著性或概率校准证明，也不是完全相同的测试FPR比较。1%/2%/5%均完整保留，没有按确认表现选阈值；不同场景的事件比例不同，不以AP绝对值跨场景排名。全部原固定75告警指标保留。[标定报告](../night_alarm_calibration_v1/验证期误报率标定报告.md)。\n\n'
    text+='## 脉冲项与整体代价的例外要分别保留\n\n普通损失下HDAY/HPULSE相对真实过程重复的高值收益通过两种预测器、三种子及三种日期块检查，但TCN的HDAY整体误差增加0.179，14日区间[+0.059,+0.294]支持上升。脉冲项相对已有日均增量项尚无跨架构稳定的额外高值收益；TCN加权设置的整体差−0.141，14日区间[−0.219,−0.063]支持下降，LSTM加权整体差+0.061，区间[+0.008,+0.118]支持上升。不能把一个设置的改善扩大成所有设置没有收益或全面胜出。\n\n'
    concentration=pd.read_csv(AUDIT/'extreme_error_concentration.csv')
    text+='## 严重起涨来源与后续信息假说\n\n'+concentration.round(4).to_markdown(index=False)
    text+='\n\n两年272例、108个不同源日期的六污染物日均与原点末次数据回算通过，未删峰值。2024原点末次仍低的90例里，两个相关邻站高峰占57.17%子组平方误差，不能看成两个独立事件。PM10部分高峰缺少20小时，日均保持缺失，小时曲线与邻站只作事后审计。[原始小时审计](../night_low_origin_source_audit_v1/严重起涨来源审计报告.md)。\n\n'
    text+='[克州气象局天气记录](https://xj.weather.com.cn/xjsy/tqyw/3689794.shtml)支持2024-02-18当地存在强沙尘天气。案例日期/地区重合是沙尘相关线索，不是单站测量质量或预测输入可得性的证明；目标日06:44预警未作为前日输入。后续候选为原点前PM10/PM2.5小时变化、区域或上风向历史及真实可得天气预报，仍须信息消融、近邻文献查新与新的独立确认。[机制判断](../../reports/跨年严重起涨的后续机制判断.md)。\n\n'
    text+='## 补充核验\n\n非GAN12模型24组完整预测和供体重放通过；告警标定输入预测指纹与验证期负例切点复算通过；源审计没有改变任何评估队列。原59项全量协议/语义测试通过，新增2项告警阈值语义测试通过，共61个不同测试。图表已人工检查主要日期块、生成偏差、OOF与原始事件图，保留PNG/PDF/SVG。\n'
    full=OUTPUT/'夜间全国实验推进报告_完整版.md';full.write_text(text,encoding='utf-8')
    stable=parent['stable_high_generation_methods_across_architectures']
    statement=('主批 '+', '.join(stable)+' 的高值增量通过两架构/种子/块长度检查，但尚未可靠超过简单非GAN供体。') if stable else '生成收益依赖损失/预测器与控制，尚无通过全部跨架构检查的高值优势，也未可靠超过简单非GAN供体。'
    brief='# 夜间实验一页结论\n\n'+f'完成：{datetime.now():%Y-%m-%d %H:%M:%S}（北京时间）。本机120次新增预测器拟合、9组G/D训练；全部批次独立核验通过。\n\n'
    brief+='2024纯监测确认中，末次小时信息使整体/高值RMSE从17.519/53.596降至14.533/43.419；固定加权高值进一步到42.051，但整体升至14.916，误报和恢复代价也增加。这确认真实信息的价值，不确认完整气象GAN。\n\n'
    brief+=statement+' 新脉冲项尚无跨架构稳定的额外高值收益；TCN加权整体误差有改善，LSTM加权整体误差反而增加，分别保留，当前创新性尚未验证。\n\n'
    brief+='普通损失LSTM中，HDAY对真实复制高值差−0.462得到三种子与三种日期块支持；对非GAN条件供体仅−0.098，14日区间跨零。过程单位相对同组成行策略也未稳定占优。不能把信息收益、额外更新或便宜的标签正则化归于GAN。\n\n'
    brief+='验证期2%误报率标定后，2024 LAST/WEIGHT2召回约67.16%/67.41%，实际误报率约1.85%/1.91%；原固定75切点较大的召回差缩小。回归高值误差下降不等于告警排序能力已改善，这里的排序与标定值仍是诊断点估计。\n\n'
    brief+='六年过去OOF覆盖88.20%主训练、81.20%高值，缺少支持不伪造。严重起涨源审计保留272例与108源日期；2024最难子组误差集中于相关邻站峰值，沙尘相关线索提示下一轮优先真实粗细颗粒/输送信息和独立确认。2024已经查看，后续调参不能复用其“未见”身份。\n\n'
    brief+='详细结果、所有负结果、图表、来源与复现见[完整夜间报告](../results/night_finalize_v1/夜间全国实验推进报告_完整版.md)。无需继续在同一2023/2024上刷损失系数；论文贡献应根据强对照与导师目标重新定位。\n'
    (ROOT/'reports/夜间实验一页结论.md').write_text(brief,encoding='utf-8')
    readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8');start='<!-- NIGHT_REPORT_START -->';end='<!-- NIGHT_REPORT_END -->'
    a=s.index(start);b=s.index(end,a)+len(end)
    intro='2026-10-10夜间全部批次完成并通过独立核验：本机新增120个预测器、9组G/D，包含同LAST强对照、六年OOF、三种GAN/两种损失、TCN迁移、非GAN供体及2024纯监测确认。'+statement+' 先看[一页结论](reports/夜间实验一页结论.md)或[完整夜间报告](results/night_finalize_v1/夜间全国实验推进报告_完整版.md)。'
    s=s[:a]+start+'\n\n'+intro+'\n\n'+end+s[b:];readme.write_text(s,encoding='utf-8')
    write_json(OUTPUT/'full_summary_completion.json',dict(status='complete',at=datetime.now().isoformat(),new_forecasters=120,new_generator_discriminator_pairs=9,
        parent_summary_sha256=fingerprint(original),full_report_sha256=fingerprint(full),reporter_sha256=fingerprint(__file__),
        supplemental_verification_sha256={str(p.relative_to(ROOT)):fingerprint(p/'verification.json') for p in [DONOR,ALARM,AUDIT]}))
    print('FULL NIGHT REPORT COMPLETE',flush=True)
    print(statement,flush=True)


if __name__=='__main__':main()
