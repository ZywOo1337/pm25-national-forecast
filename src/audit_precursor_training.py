"""Training-only precursor associations and feature coverage; no development-error tuning."""
import json
import numpy as np
import pandas as pd
from precursor_features import OUTPUT as FEATURES,OLD,PM_FEATURES,REG_FEATURES
from national_gan import ROOT,DATA,fingerprint,write_json
from audit_pollution_events import stages

OUTPUT=ROOT/'results/precursor_training_audit_v1'


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    meta=json.loads((FEATURES/'completion.json').read_text(encoding='utf-8'));assert meta['status']=='complete'
    index=pd.read_parquet(FEATURES/'cohort.parquet');train=index.loc[index.split.eq('train')].copy()
    assert train.target_date.max()<=pd.Timestamp('2021-12-31')
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');p10=np.load(FEATURES/'pm10_features.npy',mmap_mode='r')
    region=np.load(FEATURES/'regional_features.npy',mmap_mode='r');p25=np.load(OLD/'hour_features.npy',mmap_mode='r')
    d=train.target_date_index.to_numpy()-1;s=train.station_index.to_numpy()
    own=p10[d,s];near=region[d,s];last=p25[d,s,0];prev=raw[d,s,0];y=train.label_pm25.to_numpy()
    threshold=float(np.quantile(own[np.isfinite(own[:,0]),0],.95));severity=(prev<=75)&(y>150)
    table=[]
    for last_group,origin_mask in [('last_low',last<=75),('last_high',last>75)]:
        for signal,positive,known in [('own_PM10_q95',own[:,0]>=threshold,np.isfinite(own[:,0])),
                                      ('neighbor_last_PM25_above75',near[:,2]>75,np.isfinite(near[:,2]))]:
            for level,mask in [('signal',origin_mask&known&positive),('no_signal',origin_mask&known&~positive),('missing',origin_mask&~known)]:
                n=int(mask.sum());table.append(dict(origin=last_group,signal=signal,level=level,n=n,n_target_above75=int((mask&(y>75)).sum()),
                    n_severe_daily_onset=int((mask&severity).sum()),target_above75_fraction=float(np.mean(y[mask]>75)) if n else np.nan,
                    severe_onset_fraction=float(np.mean(severity[mask])) if n else np.nan))
    table=pd.DataFrame(table);table.to_csv(OUTPUT/'training_signal_associations.csv',index=False)
    coverage=[]
    for split,f in index.groupby('split',sort=False):
        day=f.target_date_index.to_numpy()-1;station=f.station_index.to_numpy()
        for family,tensor,names in [('PM10',p10,PM_FEATURES),('REGION',region,REG_FEATURES)]:
            values=tensor[day,station]
            for column,name in enumerate(names):coverage.append(dict(split=split,family=family,feature=name,n=len(f),known_fraction=float(np.isfinite(values[:,column]).mean())))
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUTPUT/'origin_feature_coverage.csv',index=False)
    report='# 训练期前驱信号与覆盖诊断\n\n只用2015—2021真实训练目标分析关联；两个开发时期仅统计输入覆盖，未读取它们的模型误差定义规则。PM10“高信号”切点仅为训练原点末值的95%分位，诊断用途，不进入预测器的手工分组或告警切点。\n\n'
    report+=f'训练原点PM10末值95%分位：{threshold:.4f}。表中“严重日均起涨”为前日日均≤75而目标>150，不等于独立物理事件。\n\n'+table.round(6).to_markdown(index=False)
    report+='\n\n原点输入覆盖：\n\n'+coverage.round(5).to_markdown(index=False)
    report+='\n\n这是观察关联，不能当作因果关系或新增信息的预测效用。源信号和邻站缺失保留，正式同尺寸/同样本模型消融才能检验收益。低原点严重起涨的部分前驱可能存在于粗颗粒与区域记录，也可能仍未被当前历史窗口观测。全量训练输入标准化在预测器中另外核验，所有2023/2024仍是开发。\n'
    (OUTPUT/'训练期前驱信号诊断.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'completion.json',dict(status='complete',training_rows=len(train),train_last_date=str(train.target_date.max()),
        training_pm10_q95=threshold,feature_completion_sha256=fingerprint(FEATURES/'completion.json'),
        associations_training_only=True,development_used_only_for_input_coverage=True,source_sha256=fingerprint(__file__)))
    print(table.to_string(index=False))


if __name__=='__main__':main()
