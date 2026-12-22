"""Current stage interpretation with all predeclared controls and costs."""
import json
from pathlib import Path
import pandas as pd
from national_gan import ROOT, fingerprint, write_json, stamp

OUTPUT = ROOT / "results/hourly_process_v1"
REPORT = ROOT / "reports/真实小时过程信息阶段判断.md"
PERIODS = ["development_test", "development_2024"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def main():
    marker = OUTPUT / "summary_completion.json"
    if marker.exists():
        value = read(marker)
        assert fingerprint(ROOT / value["report"]) == value["report_sha256"]
        assert fingerprint(Path(__file__)) == value["source_sha256"]
        for name, expected in value["inputs"].items():
            assert fingerprint(ROOT / name) == expected, name
        print("READ-ONLY completed hourly summary integrity passed", flush=True)
        return
    verification = read(OUTPUT / "verification.json")
    assert verification["status"] == "passed"
    completion = read(OUTPUT / "report_completion.json")
    assert fingerprint(ROOT / completion["report"]) == completion["report_sha256"]
    metrics = pd.read_csv(OUTPUT / "metrics.csv")
    decisions = pd.read_csv(OUTPUT / "cross_period_decisions.csv")
    selection = read(OUTPUT / "selection.json")
    feature = read(ROOT / "data/hourly_process_v1/normalizer.json")
    inputs = {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in [
        OUTPUT / "verification.json", OUTPUT / "report_completion.json", OUTPUT / "metrics.csv",
        OUTPUT / "cross_period_decisions.csv", OUTPUT / "selection.json", OUTPUT / "paired_intervals.csv",
        OUTPUT / "training_budget.csv", ROOT / "data/hourly_process_v1/verification.json",
        OUTPUT / "macro_correction/completion.json",
        OUTPUT / "macro_correction/station_macro_metrics_current.csv",
        ROOT / "CONFIRMATION_BOUNDARY_AMENDMENT.md"]}
    write_json(OUTPUT / "summary_lock.json", dict(source_sha256=fingerprint(Path(__file__)),
               inputs=inputs, locked_at=stamp()))
    ensembles = metrics.loc[metrics.seed.eq("ensemble")].set_index(["kind", "split"])
    rows = []
    for a, b in [("ORDERLESS", "PAD"), ("ORDERED", "PAD"), ("ORDERED", "ORDERLESS"), ("PAD", "LSTM_OLD")]:
        row = {"比较": a + " − " + b}
        for period, label in zip(PERIODS, ["2023", "2024年1—10月"]):
            for column, metric in [("RMSE", "整体"), ("RMSE_high", "高值")]:
                row[label + metric + "差"] = float(ensembles.loc[(a, period), column] -
                                                  ensembles.loc[(b, period), column])
        rows.append(row)
    stable_joint = [name for name, frame in decisions.groupby("comparison", sort=False)
                    if len(frame) == 2 and frame.stable_both_development_periods.eq("decrease").all()]
    text = "# 真实过去小时过程信息阶段判断\n\n"
    text += ("本轮完成9个正式预测器与36份完整独立预测重放，"
             "包括27份新预测和9份旧74列LSTM参考。队列、日均标签和原REGION输入不变，"
             "没有新GAN、生成标签、气象、PM10小时或加权损失。2023/2024仍为已查看开发资料。\n\n")
    major = decisions.loc[decisions.comparison.eq("ORDERED - ORDERLESS")]
    if len(major) == 2 and major.stable_both_development_periods.eq("decrease").all():
        text += ("真实小时次序相对相同分布、相同缺测标记的排序控制，"
                 "获得两期整体/高值共同下降的有限开发证据。不是业务24小时预报确认或原创性证明。\n\n")
    elif len(major) == 2 and major.loc[major.group.eq("overall"), "stable_both_development_periods"].eq("decrease").all():
        text += ("真实小时次序相对日内排序控制，获得两期整体误差稳定下降的有限开发证据；"
                 "高值误差尚未建立跨期稳定改善。这说明本编码下保留真实次序有用，"
                 "仍没有整体与尾部同时稳定改进的结论。\n\n")
    else:
        text += ("当前真实小时次序相对日内排序控制，没有同时建立两期整体/高值稳定改善。"
                 "按指标分别保留增益、代价与未建立的方向；不能由此推断小时信息普遍无效。\n\n")
    text += "## 数据与控制已经核验\n\n"
    text += ("恢复3401个原始源日，独立CSV读取器复核50日与100个过去七日窗口，"
             "全部日均、有效小时及末次/年龄关联通过；186,110,400个标准化槽逐值核验。"
             "统计仅使用TRAIN的2,490,982个唯一历史站点日、58,634,106个有效小时，"
             f"global mean={feature['mean']:.10g}、std={feature['std']:.8f}，"
             "最晚历史输入日期2021-12-30，没有展开重叠窗口重复计权。\n\n")
    text += ("三组均为小时48→16→8共享MLP接原hidden48 LSTM，名义参数44,473。"
             "PAD新增值为零但保留真实mask；ORDERLESS只排序有效新增残差，再放回原有效clock槽；"
             "ORDERED保留真实clock次序。所有组共享原日际信息、LAST、邻站摘要和小时缺测模式。\n\n"
             "原42,017参数LSTM只作历史背景。PAD新增mask、容量与初始化改变，"
             "所以PAD−旧LSTM不能称为纯小时值信息效果；PAD中置零输入也导致活跃自由度不同。"
             "8维编码瓶颈和排序控制的表达难度限制了对无增益结果的解释。\n\n")
    text += "## 2022选择和全部开发分数\n\n"
    text += "固定规则下本轮三个新组中的2022优先方法是**" + selection["validation_priority"] + "**，开发期没有重新挑选；这不是全部历史方法的最优声明。\n\n"
    table = metrics.loc[metrics.seed.eq("ensemble"),
                        ["kind", "split", "RMSE", "RMSE_high", "MAE", "bias_high"]]
    text += table.round(4).to_markdown(index=False) + "\n\n"
    text += "## 预先固定差值\n\n左减右，负值为左侧误差较低，单位µg/m³。\n\n"
    text += pd.DataFrame(rows).round(5).to_markdown(index=False) + "\n\n"
    text += decisions.to_markdown(index=False) + "\n\n"
    text += ("稳定方向要求两个时期三个种子点估计一致，以及集成7/14/28日块区间均排除0。"
             "区间没有整轮多重比较校正，三种子两年份不是六次独立拟合。"
             "整体、高值、误报和恢复误差须一起判断，不删除峰值或按困难日期重新筛队列。\n\n")
    text += "整体与高值同时通过稳定下降要求：" + ("、".join(stable_joint) if stable_joint else "没有") + "。\n\n"
    text += "## 可以怎样解释\n\n"
    text += ("ORDERLESS−PAD检验日内分布信息，ORDERED−ORDERLESS检验该编码下新增残差值的真实次序。"
             "LAST、年龄、跨日顺序与mask仍存在，不能写成全部输入无序。"
             "三组共同mask控制的结果属于观测信息与训练程序证据，不是GAN收益。"
             "小时、残差分支、MLP/LSTM与多尺度都有既有工作，不能单独作为新算法。\n\n")
    text += ("辅助站点宏平均表的原“有高值站数”存在分类列未观测类别计数问题："
             "2023应为960而非1088，2024应为931而非1069；总站数1088/1069正确。"
             "当前更正见[站点宏平均计数修复](../results/hourly_process_v1/macro_correction/高值站点计数更正.md)"
             "及[更正CSV](../results/hourly_process_v1/macro_correction/station_macro_metrics_current.csv)。"
             "原表与SHA留存，主预测指标保持原值；24项宏平均复算最大差仅7.11×10⁻¹⁵，属于浮点求和精度。\n\n")
    text += ("第三方归档完整前日通常次日约02时后提供，实际历史发布日志缺失；"
             "此处是资料可得后的回顾性整日日均预测，不能宣称目标日00时发布或提前完整24小时。"
             "2025年1—2月旧城市结果已曝光；3—12月只固定日期边界，完整最终方案仍须先冻结，"
             "当前没有解析新全国2025浓度。\n\n")
    text += "## 后续边界\n\n"
    text += ("根据固定比较判断新增信息是否值得保留；保留所有负结果和费用。"
             "不在已看开发数据上追加一圈小时/生成架构网格。"
             "若真实小时信息有稳定增量，再在同信息、同容量、同目标/权重控制下研究有限机制；"
             "若没有，需收缩主张并检查表达与可得信息，而不是把确认数据用于挑方案。\n\n")
    full = Path(completion["report"]).as_posix()
    text += ("[完整报告](../" + full + ") · [独立数据核验](../data/hourly_process_v1/verification.json) · "
             "[完整指标](../results/hourly_process_v1/metrics.csv) · "
             "[配对区间](../results/hourly_process_v1/paired_intervals.csv) · "
             "[实际预算](../results/hourly_process_v1/training_budget.csv) · "
             "[固定协议](../HOURLY_PROCESS_PROTOCOL.md)\n")
    REPORT.write_text(text, encoding="utf8")
    write_json(marker, dict(status="complete", created_at=stamp(), report=REPORT.relative_to(ROOT).as_posix(),
               report_sha256=fingerprint(REPORT), source_sha256=fingerprint(Path(__file__)),
               inputs=inputs, stable_joint_comparisons=stable_joint, validation_priority=selection["validation_priority"]))
    print("HOURLY SUMMARY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
