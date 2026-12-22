"""Concise interpretation of fixed attribution comparisons; no fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from national_gan import ROOT, fingerprint, write_json, stamp

OUTPUT = ROOT / "results/label_attribution_v1"
REPORT = ROOT / "reports/同历史标签增强归因阶段判断.md"
PERIODS = ["development_test", "development_2024"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    done = OUTPUT / "summary_completion.json"
    if done.exists():
        value = read(done)
        assert fingerprint(ROOT / value["report"]) == value["report_sha256"]
        assert fingerprint(Path(__file__)) == value["source_sha256"]
        for name, expected in value["inputs"].items():
            assert fingerprint(ROOT / name) == expected
        print("PASS completed attribution summary; read-only", flush=True)
        return
    verification = read(OUTPUT / "verification.json")
    assert verification["status"] == "passed" and verification["replay_count"] == 99
    completion = read(OUTPUT / "report_completion.json")
    assert fingerprint(ROOT / completion["report"]) == completion["sha256"]
    metrics = pd.read_csv(OUTPUT / "metrics.csv")
    decisions = pd.read_csv(OUTPUT / "cross_period_decisions.csv")
    selection = read(OUTPUT / "selection.json")
    lock = read(OUTPUT / "protocol_lock.json")
    inputs = {p.relative_to(ROOT).as_posix(): fingerprint(p) for p in [
        OUTPUT / "verification.json", OUTPUT / "report_completion.json", OUTPUT / "metrics.csv",
        OUTPUT / "cross_period_decisions.csv", OUTPUT / "selection.json",
        OUTPUT / "training_budget.csv", OUTPUT / "exploratory_MSE_interaction.csv",
        OUTPUT / "date_influence.csv", ROOT / "CONFIRMATION_BOUNDARY_AMENDMENT.md",
        ROOT / "reports/标签增强归因检查_20261011.md"]}
    write_json(OUTPUT / "summary_lock.json",
               dict(source_sha256=fingerprint(Path(__file__)), inputs=inputs, locked_at=stamp()))
    ensemble = metrics.loc[metrics.seed.eq("ensemble")].set_index(["kind", "split"])
    rows = []
    for a, b in lock["pairs"]:
        row = {"比较": a + " − " + b}
        for split, label in zip(PERIODS, ["2023", "2024年1—10月"]):
            for column, metric in [("RMSE", "整体"), ("RMSE_high", "高值")]:
                row[label + metric + "差"] = float(ensemble.loc[(a, split), column] - ensemble.loc[(b, split), column])
        rows.append(row)
    deltas = pd.DataFrame(rows)
    joint = [comparison for comparison, frame in decisions.groupby("comparison", sort=False)
             if len(frame) == 2 and frame.stable_both_development_periods.eq("decrease").all()]
    gen_pairs = ["GAN_BOTH - DONOR_BOTH", "GAN_BOTH - NN_BOTH"]
    gen_status = decisions.loc[decisions.comparison.isin(gen_pairs)]
    confirmed_generation = (len(gen_status) == 4 and
                            gen_status.stable_both_development_periods.eq("decrease").all())
    text = "# 同历史标签增强归因阶段判断\n\n"
    text += ("本轮实际完成18个正式预测器与99份完整预测独立重放。六组使用同一缓存训练器、"
             "约199万原始TRAIN历史、同74位REGION信息、相同每轮973次更新；没有新生成器、"
             "没有新历史输入、没有改动旧模型或峰值。2023/2024仍是已查看开发期。\n\n")
    if confirmed_generation:
        text += ("GAN均值目标相对同权重、同行数和同早停规则的两种非GAN供体，获得两个开发时期整体/高值共同下降的"
                 "有限证据。区间未做整轮多重比较调整，仍不能替代新时期确认或证明原创性。\n\n")
    else:
        text += ("固定GAN标签池的累计权重与加权均值控制已经补齐。GAN相对同每轮更新数及早停规则的两种非GAN供体"
                 "**没有同时建立跨两个时期的整体/高值稳定优势**，不能把局部提升写成GAN必要性。\n\n")
    text += "## 六组实际做了什么\n\n"
    text += ("BASE保持原始W2权重与真实标签；WEIGHT增加重复anchor的累计权重，但保持真实标签；"
             "MEAN保持原W2权重，把标签改成GAN加权均值；GAN_BOTH同时改变权重和均值。"
             "DONOR_BOTH/NN_BOTH使用相同累计权重，均值来自既有普通/近邻真实供体。"
             "三种子各199,248条增强槽位有重复，独立anchor约10.4万个，不等于新增独立历史。\n\n"
             "所有均值在TRAIN中固定，原始标签决定权重，不能按均值重新分类。"
             "平方损失恒等式不是新理论：它说明完整确定性目标如何聚合，不保证mini-batch训练轨迹一致。\n\n")
    text += "## 验证选择与开发分数\n\n"
    text += "2022事先固定的选择规则给出的本轮优先方法为**" + selection["validation_priority"] + "**，之后未按开发排名改选。\n\n"
    display = metrics.loc[metrics.seed.eq("ensemble") & metrics.kind.isin(lock["methods"]),
                          ["kind", "split", "RMSE", "RMSE_high", "bias_high"]]
    text += display.round(4).to_markdown(index=False) + "\n\n"
    text += "## 固定比较与作用拆分\n\n差值为左减右，负值表示左侧误差较低，单位µg/m³。\n\n"
    text += deltas.round(5).to_markdown(index=False) + "\n\n"
    text += decisions.to_markdown(index=False) + "\n\n"
    text += ("稳定方向需两个开发时期的三种子点估计均一致，并且集成7/14/28日块区间全部排除0。"
             "每种子在两个年份评估不是六次独立训练；全部区间是未校正的探索性证据。"
             "整体下降与高值下降分别解释，并报告报警和恢复代价。\n\n")
    text += "整体与高值同时通过稳定下降要求的固定比较：" + ("、".join(joint) if joint else "没有") + "。\n\n"
    text += ("GAN_BOTH−WEIGHT检验在累计权重下改变GAN均值目标的作用；"
             "GAN_BOTH−MEAN检验在同GAN均值下增加累计权重的作用。"
             "MEAN−BASE与WEIGHT−BASE分别检查两种干预。训练损失数值不能直接跨组比较，"
             "因为目标不同、标签方差常数被省略；解释依赖真实验证/开发标签的预测指标。\n\n")
    text += "## 实现与预算的敏感性\n\n"
    matching = []
    for seed in [42, 123, 2026]:
        new = pd.read_csv(OUTPUT / f"BASE_{seed}_history.csv")
        old = pd.read_csv(ROOT / "results/regional_generation_v2" / f"REGION_W2_{seed}_history.csv")
        columns = ["train_normalized_loss", "RMSE", "RMSE_high", "selection_score"]
        identical = len(new) == len(old) and np.array_equal(new[columns].to_numpy(), old[columns].to_numpy())
        matching.append(dict(seed=seed, epochs_new=len(new), epochs_old=len(old), history_exact=identical))
    text += pd.DataFrame(matching).to_markdown(index=False) + "\n\n"
    text += ("旧expanded重复/GAN/供体每轮有2,191,720行与1071次更新，"
             "新unique对照只有原始1,992,472行与973次更新。旧与新比较包含重复行dropout、"
             "batch分母、更新次数和早停差异，不能称为单一随机噪声。"
             "本轮重新训练BASE，六组内部因素比较使用同一训练器和停止规则，"
             "不意味着实际早停轮数、总更新次数或耗时完全相同；这些预算逐模型披露。\n\n")
    text += "## 结论边界与后续\n\n"
    text += ("若GAN未可靠超过同unique供体，保留全部负结果，收缩生成收益主张。"
             "后续优先检验过去小时过程信息的增量，固定队列、标签与容量，区分信息收益和算法收益；"
             "不根据开发误差追加GAN约束网格。本轮的均值/权重拆分是归因控制，"
             "不能单独作为原创算法。2025年1—2月旧城市结果已曝光，"
             "最终主确认日期是3—12月；完整方法与对照仍须先冻结，当前没有解析新全国2025浓度。\n\n")
    full = Path(completion["report"]).as_posix()
    text += ("[完整报告](../" + full + ") · [全部指标](../results/label_attribution_v1/metrics.csv) · "
             "[配对区间](../results/label_attribution_v1/paired_intervals.csv) · "
             "[逐日影响](../results/label_attribution_v1/date_influence.csv) · "
             "[独立核验](../results/label_attribution_v1/verification.json) · "
             "[固定协议](../LABEL_ATTRIBUTION_PROTOCOL.md)\n")
    REPORT.write_text(text, encoding="utf8")
    write_json(done, dict(status="complete", created_at=stamp(), report=REPORT.relative_to(ROOT).as_posix(),
               report_sha256=fingerprint(REPORT), source_sha256=fingerprint(Path(__file__)),
               inputs=inputs, stable_joint_comparisons=joint,
               stable_generation_vs_both_unique_donors=bool(confirmed_generation),
               validation_priority=selection["validation_priority"], baseline_history_reproduction=matching))
    print("ATTRIBUTION SUMMARY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
