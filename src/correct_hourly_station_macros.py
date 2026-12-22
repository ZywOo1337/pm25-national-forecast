"""Additive categorical-group count correction; never overwrite locked outputs.

The original helper keeps unused categorical station levels in a high-target
subset. NaN means do not affect macro averages, but len(groups) overcounts the
stations that actually have a high observation. This module recomputes observed
groups and records original/current counts and machine-precision differences.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'results/hourly_process_v1'
OUTPUT=STAGE/'macro_correction'
METHODS=['PAD','ORDERLESS','ORDERED','LSTM_OLD']
SPLITS=['development_test','development_2024']
FLOAT_COLUMNS=['mean_station_RMSE','mean_station_MAE','mean_high_station_RMSE']


def fingerprint(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')


def recompute(frame):
    y=frame.y.to_numpy(dtype='float64');p=frame.prediction.to_numpy(dtype='float64')
    assert np.isfinite(y).all() and np.isfinite(p).all()
    error=p-y
    data=pd.DataFrame(dict(station=frame.station,square=error**2,absolute=abs(error),high=y>75))
    groups=data.groupby('station',observed=True,sort=True)[['square','absolute']].mean()
    high=data.loc[data.high].groupby('station',observed=True,sort=True).square.mean()
    assert len(groups)==frame.station.nunique()
    assert len(high)==frame.loc[frame.y.gt(75),'station'].nunique()
    assert np.isfinite(groups.to_numpy()).all() and np.isfinite(high.to_numpy()).all()
    return dict(stations=len(groups),stations_with_high=len(high),
        mean_station_RMSE=float(np.sqrt(groups.square).mean()),
        mean_station_MAE=float(groups.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(high).mean()))


def semantic_check():
    frame=pd.DataFrame(dict(station=pd.Categorical(['high','ordinary','ordinary'],
        categories=['high','ordinary','unused']),y=[120.,75.,20.],prediction=[110.,70.,24.]))
    result=recompute(frame)
    assert result['stations']==2 and result['stations_with_high']==1
    assert result['mean_high_station_RMSE']==10.
    # The old default has three categories, including an entirely absent station.
    old=frame.loc[frame.y.gt(75)].groupby('station',observed=False).prediction.mean()
    assert len(old)==3 and old.notna().sum()==1


def main():
    original=STAGE/'station_macro_metrics.csv'
    report_complete=read_json(STAGE/'report_completion.json')
    original_report=ROOT/report_complete['report']
    sources=[original,STAGE/'metrics.csv',STAGE/'verification.json',
        STAGE/'report_completion.json',original_report]
    sources += [STAGE/f'{method}_ensemble_{split}.parquet' for split in SPLITS for method in METHODS]
    input_hashes={p.relative_to(ROOT).as_posix():fingerprint(p) for p in sources}
    source_sha=fingerprint(Path(__file__))
    marker=OUTPUT/'completion.json'
    if marker.exists():
        value=read_json(marker)
        assert value['status']=='passed' and value['input_sha256']==input_hashes
        assert value['source_sha256']==source_sha
        for name,digest in value['output_sha256'].items():assert fingerprint(OUTPUT/name)==digest,name
        print('READ-ONLY: completed station macro correction verified',flush=True)
        return
    assert fingerprint(original_report)==report_complete['report_sha256']
    assert fingerprint(STAGE/'metrics.csv')==report_complete['metrics_sha256']
    semantic_check()
    old=pd.read_csv(original)
    assert len(old)==len(METHODS)*len(SPLITS)
    current=[];counts=[];differences=[]
    for split in SPLITS:
        for method in METHODS:
            f=pd.read_parquet(STAGE/f'{method}_ensemble_{split}.parquet')
            selected=old.loc[old.kind.eq(method)&old.split.eq(split)]
            assert len(selected)==1
            prior=selected.iloc[0];new=recompute(f)
            current.append(dict(kind=method,split=split,**new))
            counts.append(dict(kind=method,split=split,original_stations=int(prior.stations),
                current_stations=new['stations'],original_stations_with_high=int(prior.stations_with_high),
                current_stations_with_high=new['stations_with_high'],
                overcount=int(prior.stations_with_high)-new['stations_with_high']))
            for name in FLOAT_COLUMNS:
                delta=float(new[name]-prior[name])
                differences.append(dict(kind=method,split=split,metric=name,
                    original=float(prior[name]),recomputed=new[name],signed_difference=delta,
                    absolute_difference=abs(delta)))
                np.testing.assert_allclose(new[name],prior[name],rtol=0,atol=1e-12)
    current=pd.DataFrame(current);counts=pd.DataFrame(counts);differences=pd.DataFrame(differences)
    assert counts.current_stations.tolist()==[1088]*4+[1069]*4
    assert counts.current_stations_with_high.tolist()==[960]*4+[931]*4
    assert counts.overcount.tolist()==[128]*4+[138]*4
    OUTPUT.mkdir(parents=True,exist_ok=True)
    current_path=OUTPUT/'station_macro_metrics_current.csv';current.to_csv(current_path,index=False)
    counts.to_csv(OUTPUT/'station_count_changes.csv',index=False)
    differences.to_csv(OUTPUT/'macro_float_comparison.csv',index=False)
    maximum=float(differences.absolute_difference.max())
    correction=dict(status='passed',reason='Categorical groupby observed=False preserves unused levels in high-target subsets',
        change='Recompute with observed=True; current high-station counts 960 for2023 and931 for2024',
        primary_observations_deleted=0,station_grouping_rule='actual observed station levels; high truth y>75',
        semantic_edge_case_passed=True,float_comparisons=24,maximum_absolute_float_difference=maximum,
        float_mean_equality_absolute_tolerance=1e-12,float_macro_means_unchanged_within_tolerance=True,
        input_sha256=input_hashes,source_sha256=source_sha)
    write_json(OUTPUT/'correction.json',correction)
    text='# 真实小时过程实验：高值站点计数更正\n\n'
    text+='原报告采用 categorical 站点列。旧通用辅助函数对 y>75 子集执行 groupby 时默认 observed=False，因此保留没有高值观测的站点类别；len(group) 将这些 NaN 类别也计入“有高值站点数”。\n\n'
    text+='2023 年实际有高值观测的站点为 **960**，原表误记为 1088；2024 年 1—10 月为 **931**，原表误记为 1069。总评估站点数 1088、1069 正确。四个方法使用相同观测，均受同一计数问题影响。\n\n'
    text+='本更正从已保存集成预测独立复算，以 observed=True 仅统计实际出现的分组。普通站点 RMSE 宏平均、MAE 宏平均、高值站点 RMSE 宏平均原本会跳过 NaN，所以这三项的科学数值结论不变。24 项复算与原 CSV 的最大绝对差为 '+format(maximum,'.17g')+'，均不超过 1e-12；这些机器精度差异逐项记录，未宣称位级相同。\n\n'
    text+='## 计数证据\n\n'+counts.to_markdown(index=False)
    text+='\n\n## 当前更正后的宏平均表\n\n'+current.round(8).to_markdown(index=False)
    text+='\n\n[当前 CSV](station_macro_metrics_current.csv)、[计数对比](station_count_changes.csv)、[三项数值逐项对比](macro_float_comparison.csv)、[更正核验](correction.json)。\n\n'
    text+='训练器、通用辅助函数、已冻结报告源码、原报告、原宏平均 CSV、主指标和全部预测均保持原文件 SHA。未重新训练、未剔除站点或高峰、未读取 2025 浓度。本目录作为原报告的追加更正；阅读当前宏平均表时使用上方 current CSV。\n'
    report=OUTPUT/'高值站点计数更正.md';report.write_text(text,encoding='utf8')
    for name,digest in input_hashes.items():assert fingerprint(ROOT/name)==digest,name
    names=[current_path.name,'station_count_changes.csv','macro_float_comparison.csv','correction.json',report.name]
    write_json(marker,dict(status='passed',finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        input_sha256=input_hashes,source_sha256=source_sha,
        output_sha256={name:fingerprint(OUTPUT/name) for name in names},
        all_primary_score_and_prediction_artifacts_unchanged=True,current_macro_csv=current_path.name,
        report=report.name,maximum_absolute_float_difference=maximum))
    print(counts.to_string(index=False),flush=True)
    print('PASS observed-only station macro correction; maximum float difference='+repr(maximum),flush=True)


if __name__=='__main__':main()
