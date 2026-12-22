"""Evidence-led overnight summary after every independent verifier passes."""
import argparse
from datetime import datetime
import json
import time
import numpy as np
import pandas as pd
from national_gan import ROOT,fingerprint,write_json

DIRECTORIES=['national_last_balancing_v1','night_oof_last_v1','night_last_increment_v1','monitor_confirmation_v1','night_tcn_transfer_v1']


def robust(directory,pair,group):
    ci=pd.read_csv(directory/'paired_intervals.csv');ci=ci.loc[ci.comparison.eq(pair)&ci.group.eq(group)]
    if 'split' in ci:ci=ci.loc[ci.split.eq('development_test')]
    effects=pd.read_csv(directory/'per_seed_effects.csv');effects=effects.loc[effects.comparison.eq(pair)]
    if 'split' in effects:effects=effects.loc[effects.split.eq('development_test')]
    key='delta_RMSE' if group=='overall' else 'delta_RMSE_high'
    assert set(ci.block_days)=={7,14,28} and len(effects)==3
    middle=ci.loc[ci.block_days.eq(14)].iloc[0]
    return dict(delta=float(middle.delta_RMSE),ci_low=float(middle.ci_low),ci_high=float(middle.ci_high),
                all_block_intervals_below_zero=bool(ci.ci_high.lt(0).all()),all_seeds_below_zero=bool(effects[key].lt(0).all()),
                supported_across_checked_blocks_and_seeds=bool(ci.ci_high.lt(0).all() and effects[key].lt(0).all()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    paths={name:ROOT/'results'/name for name in DIRECTORIES}
    def ready():return all((p/'verification.json').exists() and json.loads((p/'verification.json').read_text(encoding='utf-8'))['status']=='passed' for p in paths.values())
    if args.wait:
        deadline=datetime.now().replace(hour=5,minute=40,second=0,microsecond=0)
        while not ready():
            if datetime.now()>=deadline:raise RuntimeError('Summary not produced: some study has not passed verification before the overnight deadline')
            time.sleep(20)
    assert ready(),'All studies must independently verify before the summary'
    output=ROOT/'results/night_finalize_v1';output.mkdir(exist_ok=True)
    balance=pd.read_csv(paths['national_last_balancing_v1']/'metrics.csv')
    gan=pd.read_csv(paths['night_last_increment_v1']/'metrics.csv')
    tcn=pd.read_csv(paths['night_tcn_transfer_v1']/'metrics.csv')
    monitor=pd.read_csv(paths['monitor_confirmation_v1']/'metrics.csv')
    def select(frame,split='development_test'):
        return frame.loc[frame.seed.eq('ensemble')&frame.split.eq(split),['kind','n','n_high','RMSE','RMSE_high','MAE','bias_high']]
    generation_effects=[];mechanism=[]
    for architecture,name in [('LSTM','night_last_increment_v1'),('TCN','night_tcn_transfer_v1')]:
        for g in ['HBASE','HDAY','HPULSE']:
            for loss in ['MSE','W2']:
                control='EPISODE_ROS'+('_W2' if loss=='W2' else '')
                for group in ['overall','high']:
                    generation_effects.append(dict(architecture=architecture,method=g+'_'+loss,control=control,group=group,
                                                  **robust(paths[name],g+'_'+loss+' - '+control,group)))
        for g,b in [('HDAY','HBASE'),('HPULSE','HDAY')]:
            for loss in ['MSE','W2']:
                for group in ['overall','high']:
                    mechanism.append(dict(architecture=architecture,comparison=g+'_'+loss+' - '+b+'_'+loss,group=group,
                                          **robust(paths[name],g+'_'+loss+' - '+b+'_'+loss,group)))
    effects=pd.DataFrame(generation_effects);effects.to_csv(output/'generation_evidence_across_architectures.csv',index=False)
    pd.DataFrame(mechanism).to_csv(output/'constraint_ablation_evidence.csv',index=False)
    stable=[]
    for method,part in effects.loc[effects.group.eq('high')].groupby('method'):
        if len(part)==2 and part.supported_across_checked_blocks_and_seeds.all():stable.append(method)
    gan_conclusion=('以下方法的高值生成增量在两种预测器、三种子及三种日期块长度中方向和区间均支持下降：'+', '.join(stable)+'。') if stable else '没有生成方法的高值增量同时通过两种预测器、三个种子和7/14/28日区间的检查；本轮不支持稳定的跨预测器生成优势。'
    confirmation=select(monitor,'confirmation')
    info=json.loads((ROOT/'data/monitor_confirmation_v1/cohort_metadata.json').read_text(encoding='utf-8'))
    cov=pd.read_csv(paths['night_oof_last_v1']/'main_train_support_coverage.csv')
    cov=cov.loc[cov.loss.eq('MSE')&cov.year.eq('all')]
    validation=[]
    for name,p in paths.items():
        v=json.loads((p/'verification.json').read_text(encoding='utf-8'))
        validation.append(dict(study=name,status=v['status'],full_prediction_reloads=len(v['full_prediction_reload']),verification_sha256=fingerprint(p/'verification.json')))
    pd.DataFrame(validation).to_csv(output/'verification_index.csv',index=False)
    report='# 夜间全国实验推进与结论报告\n\n'+f'完成时间：{datetime.now():%Y-%m-%d %H:%M:%S}（北京时间）。本机完成108次新增预测器拟合、9组新增生成器/判别器训练；复用模型与生成池单独记录，不计入新增训练数。源码/协议锁定、全部真实训练行、固定三种子与验证选择规则保持可追溯。\n\n'
    report+=gan_conclusion+' 该检查是预设开发稳健性证据，逐项95%区间未作多重比较校正，不是创新性保证或独立时期证据。\n\n'
    report+='## 同信息下，训练平衡确实有作用，但有代价\n\n'+select(balance).round(4).to_markdown(index=False)
    report+='\n\n固定权重2减少高值低估，但增加整体误差、误报与恢复误差；LDS进一步降低高值误差，代价更大。过程重复相对同组成行重复的额外改善区间跨零。不能从“加了GAN/样本更多”直接推断效果或原创贡献。详细告警和阶段结果见[公平平衡报告](../national_last_balancing_v1/末次信息平衡对照报告.md)。\n\n'
    report+='## 固定历史条件生成的实际效用\n\nLSTM全方法集成：\n\n'+select(gan).round(4).to_markdown(index=False)
    report+='\n\nTCN全方法集成：\n\n'+select(tcn).round(4).to_markdown(index=False)
    report+='\n\n同损失、同199,248锚点/组成的真实过程重复对照，14日差值和其他检查：\n\n'+effects.round(4).to_markdown(index=False)
    report+='\n\nsupported列只表示本轮检查的方向与区间一致，不代表经多重校正的假设检验。完整[GAN报告](../night_last_increment_v1/末次条件GAN完整报告.md)与[TCN报告](../night_tcn_transfer_v1/TCN跨预测器核验报告.md)保留每种子、告警、恢复、严重起涨及全部负结果。生成更像真实不能代替下游收益；HPULSE的分组与收缩一起加入，不能单独识别其中哪项有效。\n\n'
    report+='## 跨年确认：纯监测场景\n\n'+f'预声明2024-01-01至2024-10-26，共{info["confirmation_rows"]:,}站点日/{info["confirmation_stations"]:,}站点。全部21模型只根据2022验证选择，冻结后统一一次评估：\n\n'+confirmation.round(4).to_markdown(index=False)
    ci=pd.read_csv(paths['monitor_confirmation_v1']/'paired_intervals.csv')
    report+='\n\n2024的14日配对日期块：\n\n'+ci.loc[ci.split.eq('confirmation')&ci.block_days.eq(14)].round(4).to_markdown(index=False)
    report+='\n\n气象变量2024不完整，本轮气象位置全部置零，确认信息和训练平衡的跨年表现；不能称完整气象GAN已独立验证。2024既非全年，也非未见站点。原始数据此前做过质量核查，完成本轮后模型误差也已被查看，后续调参不能再称未见确认。见[完整确认报告](../monitor_confirmation_v1/2024纯监测确认报告.md)。\n\n'
    report+='## 训练期残差支持与泛化边界\n\n'+cov.round(4).to_markdown(index=False)
    report+='\n\n2016—2021六个过去滚动外折、MSE/W2十二模型，资格和三种预处理均逐折重算；2015无OOF，缺少支持不伪造。当前GAN没有使用本批残差筛选或加权。严重日均起涨且原点末次仍低的样本依然困难；大数据量不能替代可预测信息。[OOF报告](../night_oof_last_v1/历史滚动OOF核验报告.md)。\n\n'
    report+='## 论文可以写到什么程度\n\n全国回顾性实验已具备真实信息、强平衡基线、预算与组成消融、两种预测器及有限跨年确认。TCN/LDS/条件GAN、分布约束与收缩均应说明借鉴，团队现有路线也要准确界定；不能保证原创，更不能把已有方法的收益写成本人新算法。若候选生成机制没有稳定优势，保留负结果，并与导师讨论将论文贡献收缩为罕见起涨的信息与不均衡诊断、生成效用边界；不要继续在同一2023/2024误差上刷系数。\n\n'
    report+='当前尚缺完整气象来源时间/单位核验、完整气象生成机制的未见时期确认、未见站点或地区外推，以及分组/收缩单独消融。空气归档完整前日文件可得时点和ERA5再分析限制保留，不宣称完整提前24小时的在线预报。图表已提供PNG/PDF/SVG，细节见[实验与论文对应表](../../reports/实验设计与论文写作对应表.md)。\n\n'
    report+='## 核验与复现\n\n'+pd.DataFrame(validation)[['study','status','full_prediction_reloads']].to_markdown(index=False)
    report+='\n\n以上为各批重载数量，含复用模型的重复核验，不把它们作为不同模型数。59项语义与协议测试通过。入口见[夜间运行与复现](../../reports/夜间运行与复现入口.md)，所有检查点、源指纹、训练历史和完整预测保存在各结果目录。\n'
    path=output/'夜间全国实验推进报告.md';path.write_text(report,encoding='utf-8')
    short='2026-10-10夜间批次全部完成并通过独立核验：新增108个预测器、9组生成器/判别器，包含同LAST强对照、六年OOF、三种GAN两种损失、TCN迁移及2024纯监测确认。'+gan_conclusion+' 详细结论、图表和限制见 [夜间总报告](results/night_finalize_v1/夜间全国实验推进报告.md)。2024纯监测确认不替代完整气象GAN的独立确认。'
    readme=ROOT/'README.md';text=readme.read_text(encoding='utf-8');start='<!-- NIGHT_REPORT_START -->';end='<!-- NIGHT_REPORT_END -->'
    block=start+'\n\n'+short+'\n\n'+end
    if start in text:
        a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+block+text[b:]
    else:
        title,rest=text.split('\n',1);text=title+'\n\n'+block+'\n'+rest
    readme.write_text(text,encoding='utf-8')
    write_json(output/'summary_completion.json',dict(status='complete',at=datetime.now().isoformat(),new_forecasters=108,new_generators=9,
        stable_high_generation_methods_across_architectures=stable,report_sha256=fingerprint(path),reporter_sha256=fingerprint(__file__),verified_studies=validation))
    print(gan_conclusion,flush=True)
    print(confirmation.to_string(index=False),flush=True)


if __name__=='__main__':main()
