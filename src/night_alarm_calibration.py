"""Fixed validation-negative calibration: keep truth threshold separate from decision cut."""
import argparse
from datetime import datetime
import json
import shutil
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_gan import ROOT,SEEDS,fingerprint,write_json

OUTPUT=ROOT/'results/night_alarm_calibration_v1'
JOBS=['national_last_balancing_v1','night_last_increment_v1','night_tcn_transfer_v1','monitor_confirmation_v1']
RATES=[.01,.02,.05]


def operating(y,p,cut):
    true=np.asarray(y)>75;pred=np.asarray(p)>cut
    tp=int((true&pred).sum());fp=int((~true&pred).sum());fn=int((true&~pred).sum());tn=int((~true&~pred).sum())
    def divide(a,b):return a/b if b else np.nan
    return dict(n=len(true),n_high=int(true.sum()),TP=tp,FP=fp,FN=fn,TN=tn,recall=divide(tp,tp+fn),precision=divide(tp,tp+fp),
                false_positive_rate=divide(fp,fp+tn),F1=divide(2*tp,2*tp+fp+fn))


def calibration_cut(y,p,rate):
    negative=np.asarray(y)<=75;assert negative.any()
    cut=float(np.quantile(np.asarray(p)[negative],1-rate,method='higher'))
    assert np.mean(np.asarray(p)[negative]>cut)<=rate+1e-12
    return cut


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    sources=['src/night_alarm_calibration.py','ALARM_CALIBRATION_PROTOCOL.md']
    lock=dict(rates=RATES,true_event_threshold=75,quantile_method='higher',strict_prediction_comparison=True,
              validation_year=2022,studies=JOBS,sources={p:fingerprint(ROOT/p) for p in sources})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        assert not (ROOT/'results/monitor_confirmation_v1/confirmation_exposure.json').exists(),'New protocol cannot retrospectively be called pre-confirmation'
        write_json(path,lock);write_json(OUTPUT/'declaration_time.json',dict(at=datetime.now().isoformat(),confirmation_model_errors_unviewed=True))
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args();prepare()
    def ready():return all((ROOT/'results'/j/'verification.json').exists() for j in JOBS)
    if args.wait:
        deadline=datetime.now().replace(hour=5,minute=40,second=0,microsecond=0)
        while not ready():
            if datetime.now()>=deadline:raise RuntimeError('Waiting for all independently verified predictions exceeded overnight deadline')
            time.sleep(20)
    assert ready()
    rows=[];ranks=[];provenance=[]
    for job in JOBS:
        directory=ROOT/'results'/job
        assert json.loads((directory/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
        methods=pd.read_csv(directory/'metrics.csv').kind.drop_duplicates().tolist()
        splits=['validation','development_test']+(['confirmation'] if job=='monitor_confirmation_v1' else [])
        for method in methods:
            for seed in SEEDS+['ensemble']:
                val=pd.read_parquet(directory/f'{method}_{seed}_validation.parquet')
                cuts={rate:calibration_cut(val.y,val.prediction,rate) for rate in RATES}
                for split in splits:
                    path=directory/f'{method}_{seed}_{split}.parquet';f=pd.read_parquet(path)
                    assert np.isfinite(f.y).all() and np.isfinite(f.prediction).all()
                    provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
                    ranks.append(dict(study=job,kind=method,seed=str(seed),split=split,n=len(f),n_high=int(f.y.gt(75).sum()),
                        ROC_AUC=float(roc_auc_score(f.y>75,f.prediction)),average_precision=float(average_precision_score(f.y>75,f.prediction))))
                    for rule,rate,cut in [('fixed_75',np.nan,75.)]+[('validation_negative_quantile',rate,cut) for rate,cut in cuts.items()]:
                        rows.append(dict(study=job,kind=method,seed=str(seed),split=split,rule=rule,nominal_validation_FPR=rate,
                                         prediction_cut=cut,**operating(f.y,f.prediction,cut)))
        print('PASS validation-only alarm diagnostics',job,flush=True)
    table=pd.DataFrame(rows);table.to_csv(OUTPUT/'operating_metrics.csv',index=False)
    rank=pd.DataFrame(ranks);rank.to_csv(OUTPUT/'ranking_metrics.csv',index=False)
    calibrated=table.loc[table.seed.eq('ensemble')&table.nominal_validation_FPR.eq(.02)&table.split.ne('validation')]
    report='# 验证期标定误报率的告警诊断\n\n真实事件始终为目标PM2.5>75；统计决策切点与真实事件阈值分开。规则在2024确认误差查看前固定，阈值只从2022验证负例推导，原始模型与固定75判定没有改变。1%/2%/5%全部保存，不依开发或确认结果选最佳目标率。下表主展示2%的验证期标定；跨年实际误报率可能不同，因此不称等测试误报率。\n\n'
    for job in JOBS:
        report+='## '+job+'\n\n'
        part=calibrated.loc[calibrated.study.eq(job)]
        report+=part[['kind','split','prediction_cut','n_high','recall','precision','false_positive_rate','F1']].round(4).to_markdown(index=False)
        r=rank.loc[rank.study.eq(job)&rank.seed.eq('ensemble')&rank.split.ne('validation')]
        report+='\n\n连续浓度风险排序（点估计，不是概率校准）：\n\n'+r[['kind','split','ROC_AUC','average_precision']].round(4).to_markdown(index=False)
        for split in part.split.unique():
            fig,ax=plt.subplots(figsize=(9,5));p=part.loc[part.split.eq(split)]
            for row in p.itertuples(index=False):ax.scatter(row.false_positive_rate,row.recall,label=row.kind,s=40)
            ax.set(xlabel='Actual evaluation FPR',ylabel='Recall',title=job+' / '+split+' / validation target FPR 2%')
            ax.grid(alpha=.2);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8);fig.tight_layout()
            stem=f'{job}_{split}_validation_fpr'
            for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'{stem}.{extension}',dpi=220)
            plt.close(fig);report+='\n\n![验证期切点的评估表现]('+stem+'.png)\n'
        report+='\n\n'
    report+='不同样本集的事件比例不同，不比较AP绝对值来排名场景。此处为诊断点估计，不能凭AUC小差宣称显著。阈值基于参与过检查点选择的验证集，其验证成绩不作为独立证据；2023仍开发，2024仅纯监测部分年份且已见站点。全部阈值复算与输入预测来源指纹保存。\n'
    path=OUTPUT/'验证期误报率标定报告.md';path.write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',validation_only_thresholds=True,truth_and_prediction_cut_separated=True,
        declared_before_confirmation=json.loads((OUTPUT/'declaration_time.json').read_text(encoding='utf-8')),input_predictions=provenance,
        operating_rows=len(table),ranking_rows=len(rank),source_sha256=fingerprint(__file__),report_sha256=fingerprint(path)))


if __name__=='__main__':main()
