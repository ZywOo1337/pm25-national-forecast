"""Source-verified hourly origin signals for TRAIN-period OOF daily-threshold crossings."""
import json
import hashlib
import numpy as np
import pandas as pd
from national_preprocess import ROOT, SOURCE, OUT, parse_source


def main():
    output=ROOT/'results/national_onset_hour_audit_v1';output.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(ROOT/'results/national_oof_support_v1/main_training_oof_overlap.parquet')
    raw=np.load(OUT/'pollutant_daily.npy',mmap_mode='r')
    previous=raw[f.target_date_index.to_numpy()-1,f.station_index.to_numpy(),0]
    f=f.loc[(previous<=75)&f.label_pm25.gt(150)].copy()
    f['previous_daily']=raw[f.target_date_index.to_numpy()-1,f.station_index.to_numpy(),0]
    f['origin_date']=f.target_date-pd.Timedelta(days=1)
    assert f.target_date.dt.year.isin([2020,2021]).all()
    manifest=pd.read_csv(OUT/'source_manifest.csv');manifest['date']=pd.to_datetime(manifest.date)
    manifest=manifest.set_index('date');records=[];checks=[]
    for date,group in f.groupby('origin_date'):
        entry=manifest.loc[date];assert entry.status=='ok'
        path=SOURCE/entry.source;content=path.read_bytes()
        digest=hashlib.sha256(content).hexdigest();assert digest==entry.sha256
        frame,stations,qc=parse_source(content)
        h=pd.to_numeric(frame.hour,errors='coerce');d=pd.to_numeric(frame.date,errors='coerce')
        keep=frame.type.eq('PM2.5')&d.eq(int(date.strftime('%Y%m%d')))&h.between(0,23)&h.mod(1).eq(0)
        pm=frame.loc[keep,['hour']+group.station.unique().tolist()].set_index('hour')
        for r in group.itertuples(index=False):
            series=pd.to_numeric(pm[r.station],errors='coerce')
            series=series.where(np.isfinite(series)&series.ge(0))
            if series.index.duplicated().any():
                grouped=series.groupby(level=0);series=grouped.first().mask(grouped.nunique().gt(1))
            values=series.reindex(range(24)).to_numpy(dtype='float32')
            valid=np.isfinite(values);assert valid.sum()>=20
            recovered=np.float32(np.nanmean(values,dtype='float64'))
            np.testing.assert_equal(recovered,np.float32(r.previous_daily))
            hours=np.flatnonzero(valid);last=int(hours[-1]);late=values[18:24]
            late_valid=int(np.isfinite(late).sum())
            records.append(dict(station=r.station,target_date=r.target_date,origin_date=date,year=r.target_date.year,
                previous_daily=float(r.previous_daily),target_daily=float(r.label_pm25),oof_prediction=float(r.prediction),
                origin_valid_hours=int(valid.sum()),last_observed_hour=last,last_observed_pm25=float(values[last]),
                last6_valid_hours=late_valid,last6_mean=float(np.nanmean(late,dtype='float64')) if late_valid>=4 else np.nan,
                origin_hourly_max=float(np.nanmax(values)),source=str(path.relative_to(SOURCE)),source_sha256=digest))
        checks.append(dict(date=str(date.date()),cases=len(group),source_sha256=digest,
            duplicate_column_conflicts=qc['duplicate_column_conflicts']))
    table=pd.DataFrame(records);table.to_parquet(output/'training_onset_origin_hour_signals.parquet',index=False)
    summary=[]
    for year,group in table.groupby('year'):
        available=group.last6_mean.notna()
        summary.append(dict(year=int(year),daily_onset_above150_rows=len(group),last6_available_rows=int(available.sum()),
            last_observation_above75_fraction=float(group.last_observed_pm25.gt(75).mean()),
            last6_mean_above75_fraction_when_available=float(group.loc[available,'last6_mean'].gt(75).mean()),
            origin_any_hour_above75_fraction=float(group.origin_hourly_max.gt(75).mean()),
            last_observation_above150_fraction=float(group.last_observed_pm25.gt(150).mean())))
    summary=pd.DataFrame(summary);summary.to_csv(output/'training_origin_hour_summary.csv',index=False)
    report='# 训练期日均上穿的小时起点核对\n\n'
    report+='选取已覆盖OOF的2020/2021训练期样本，前日PM2.5日均≤75而目标日均>150，共537条。逐源核验前日小时记录SHA256，重复小时冲突处理与原预处理相同，回算≥20小时日均与现有张量一致。晚间6小时均值要求至少4个有效小时；末次观测可能早于23时，小时位置单独记录。\n\n'
    report+=summary.round(4).to_markdown(index=False)
    report+='\n\n日均阈值上穿不必然等于在预测原点之后才开始的物理污染过程。如果前日末段已升高，晚间均值、末次浓度及小时趋势可能提供日均输入丢失的信号。本核对只是训练期、有OOF覆盖且>150的子集诊断，不代表所有全国事件，不证明这些特征加入后一定改善；小时观测发布时间尚未确认，需先明确数据可得原点。未改变当前已锁定条件GAN实验，也未读取2022/2023标签。后续新增小时特征需全训练期提取、因果验证及同样本预测器对照，不能把信息增益归于GAN。\n'
    (output/'训练期小时起点诊断.md').write_text(report,encoding='utf-8')
    with (output/'verification.json').open('w',encoding='utf-8') as stream:
        json.dump(dict(status='passed',cases=len(table),source_days=len(checks),source_checks=checks,
            daily_values_recovered=True,train_only=True),stream,ensure_ascii=False,indent=2)
    print(summary.to_string(index=False))


if __name__=='__main__':main()
