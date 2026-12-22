"""Publish v2 diagnostics/downstream results alongside v1 and the target-loss ablation."""
import argparse
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_train import ROOT
from report_national_comparison import paired_blocks,aligned
from report_national_gan import main as base_report,quality
from national_gan import write_json

def run_base_report(run_name):
    original=sys.argv
    sys.argv=[original[0],'--run-name',run_name]
    try:base_report()
    finally:sys.argv=original

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_gan_v2');args=parser.parse_args()
    output=ROOT/'results'/args.run_name;old=ROOT/'results/national_gan_v1';abl=ROOT/'results/national_gan_v2_no_target_loss'
    assert json.loads((abl/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    run_base_report(args.run_name)
    ablation=quality(abl,42)
    rows=[]
    for version,directory,seeds in [('v1',old,[42,123,2026]),('v2',output,[42,123,2026]),('v2_no_target_loss',abl,[42])]:
        for seed in seeds:
            q=json.loads((directory/f'quality_{seed}.json').read_text(encoding='utf-8'))
            rows.append(dict(version=version,seed=seed,real_target_std=q['real_target_std'],generated_target_std=q['generated_target_std'],
                real_target_q99=q['real_target_q99'],generated_target_q99=q['generated_target_q99'],
                mmd_real_fake=q['mmd_real_fake'],diagnostic_classifier_auc=q['diagnostic_classifier_auc']))
    quality_table=pd.DataFrame(rows);quality_table.to_csv(output/'v1_v2_quality_comparison.csv',index=False)
    selected=[]
    for version,directory in [('v1',old),('v2',output)]:
        table=pd.read_csv(directory/'metrics.csv')
        selected.append(table.loc[table.seed.eq('ensemble')&table.split.eq('development_test')&table.method.eq('GAN_selected')].assign(version=version))
    performance=pd.concat(selected,ignore_index=True);performance.to_csv(output/'v1_v2_forecast_comparison.csv',index=False)
    comparisons=[]
    for split in ['validation','development_test']:
        a=pd.read_parquet(output/f'GAN_selected_ensemble_{split}.parquet').reset_index(drop=True)
        b=pd.read_parquet(old/f'GAN_selected_ensemble_{split}.parquet').reset_index(drop=True)
        aligned(a,b)
        if split=='development_test':
            for result in paired_blocks(a,b):comparisons.append(dict(comparison='v2 GAN - v1 GAN',**result))
    differences=pd.DataFrame(comparisons);differences.to_csv(output/'v2_minus_v1_intervals.csv',index=False)
    # Original ROS controls and anchors must be byte-for-byte reused rather than loosely matched.
    from national_gan import fingerprint
    for seed in [42,123,2026]:
        np.testing.assert_array_equal(np.load(output/f'synthetic_{seed}_anchor_ids.npy'),np.load(old/f'synthetic_{seed}_anchor_ids.npy'))
        for ratio in ['05','10']:
            for split in ['validation','development_test']:
                name=f'ROS_{ratio}_{seed}_{split}.parquet';assert fingerprint(output/name)==fingerprint(old/name)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,column,title in zip(axes,['generated_target_std','generated_target_q99'],['Generated target SD','Generated target 99th percentile']):
        for version,color in [('v1','#4477aa'),('v2','#cc8844')]:
            subset=quality_table.loc[quality_table.version.eq(version)]
            ax.plot(subset.seed.astype(str),subset[column],'o-',label=version,color=color)
        ax.axhline(quality_table.iloc[0]['real_target_std' if column.endswith('std') else 'real_target_q99'],color='black',ls='--',label='Real diagnostic')
        main_values=quality_table.loc[quality_table.version.isin(['v1','v2']),column].to_numpy()
        reference=float(quality_table.iloc[0]['real_target_std' if column.endswith('std') else 'real_target_q99'])
        lower=min(float(main_values.min()),reference);upper=max(float(main_values.max()),reference)
        padding=max((upper-lower)*.12,1.)
        ax.set_ylim(lower-padding,upper+padding)
        ax.set_title(title);ax.set_xlabel('Seed');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(output/'tail_distribution_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for version,directory in [('v2',output),('no target loss',abl)]:
        h=pd.read_csv(directory/'gan_42_history.csv')
        axes[0].plot(h.epoch,h.target_penalty,label=version)
        axes[1].plot(h.epoch,h.generator_loss,label=version)
    axes[0].set_title('Seed42 target distribution penalty');axes[1].set_title('Objectives with different loss terms')
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(output/'target_loss_ablation.png',dpi=180);plt.close(fig)
    report=(output/'全国序列GAN实验报告.md').read_text(encoding='utf-8')
    report=report.replace('# 全国条件序列 GAN 与扩充对照报告','# 全国条件序列GAN改进版实验报告')
    report=report.replace('GAN采用非饱和BCE对抗损失及0.1统计稳定项、60轮',
        '改进版GAN采用非饱和BCE对抗损失、0.1轨迹统计稳定项与1.0按类别标签分布损失、60轮；标签有独立输出头及训练期条件尺度，判别器同时读取均值和最后状态')
    report=report.replace('模型重载、合成数据来源与指标核验见 verification.json。',
        '本轮新增3组改进GAN与6个GAN扩充候选预测器，另有seed42的一组无目标损失生成器消融。6个ROS候选从v1逐字节复用，没有重复训练。模型重载、合成数据来源与指标核验见 verification.json。')
    header='\n## v1与改进版的直接比较\n\n'
    introduction='独立标签头和按类别尺度修正旧版线性超阈值标签参数化；最后状态判别增强标签关注；额外匹配标签均值、标准差、分位数和前一日PM2.5协方差。这些是经验统计约束，没有宣称DI/RI物理先验。数据、聚类、生成锚点、预测器与验证规则保持相同，2023年属于已参与方法开发的年份。\n\n'
    section=header+introduction+'生成质量的同条件对比：\n\n'+quality_table.round(4).to_markdown(index=False)
    section+='\n\n目标损失消融只跑seed42、只检查生成质量，不能据此称为三种子或下游预测消融。它与v2共享标签头、尺度和判别器结构，只有目标损失系数0/1不同。\n\n'
    section+='v1/v2所选GAN的三种子集成预测：\n\n'+performance.round(4).to_markdown(index=False)
    section+='\n\n改进版减首轮的配对差值，负数表示改进版误差更低：\n\n'+differences.round(4).to_markdown(index=False)
    section+='\n\n真实参照和生成分布来自相同诊断抽样设置，标准差/99%分位数更接近只表示这些统计特征改善，不保证完整条件分布或预测改善。所有预测结果都保留，不以2023年挑选种子或扩充量。\n'
    insertion=report.index('\n## 下游结果')
    report=report[:insertion]+section+report[insertion:]
    (output/'全国序列GAN改进实验报告.md').write_text(report,encoding='utf-8')
    write_json(output/'comparison_verification.json',dict(status='passed',anchors_identical_to_v1=True,ROS_predictions_identical_to_v1=True,
        main_seeds=[42,123,2026],target_loss_ablation_seeds=[42],ablation_scope='generation diagnosis only',development_year='2023 previously used in development'))
    print(quality_table.to_string(index=False));print(performance.to_string(index=False));print(differences.to_string(index=False))

if __name__=='__main__':main()
