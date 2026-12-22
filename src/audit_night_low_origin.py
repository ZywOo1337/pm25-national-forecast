"""Post-evaluation source replay for all low-origin severe-onset cases; no exclusions."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_gan import ROOT,DATA,BASE,fingerprint,write_json
from national_preprocess import SOURCE,AIR,parse_source,summarize_day
from national_evening_features import extract_frame

OUTPUT=ROOT/'results/night_low_origin_source_audit_v1'


def hourly(frame,station,date,variable):
    valid=frame.date.eq(int(date.strftime('%Y%m%d')))&frame.hour.between(0,23)&frame.hour.mod(1).eq(0)&frame['type'].eq(variable)
    part=frame.loc[valid,['hour',station]].copy();part[station]=pd.to_numeric(part[station],errors='coerce')
    part.loc[(~np.isfinite(part[station]))|part[station].lt(0),station]=np.nan
    group=part.groupby('hour')[station];values=group.first().mask(group.nunique().gt(1)).reindex(range(24))
    return values.to_numpy(dtype='float32')


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((ROOT/'results/monitor_confirmation_v1/verification.json').read_text(encoding='utf-8'))['status']=='passed'
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    catalog=pd.read_csv(DATA/'tensor_stations.csv');codes=pd.Index(catalog.station);mapping=np.load(DATA/'station_to_weather_grid.npy')
    old_hour=np.load(ROOT/'data/national_evening_v1/hour_features.npy',mmap_mode='r')
    new_hour=np.load(ROOT/'data/monitor_confirmation_v1/hour_features.npy',mmap_mode='r')
    sources=pd.read_csv(DATA/'source_manifest.csv');sources['date']=pd.to_datetime(sources.date);sources=sources.set_index('date')
    cohorts=[('2023_development',pd.read_parquet(BASE/'cohort.parquet'),'development_test',old_hour,ROOT/'results/national_last_balancing_v1/PLAIN_ensemble_development_test.parquet'),
             ('2024_confirmation',pd.read_parquet(ROOT/'data/monitor_confirmation_v1/cohort.parquet'),'confirmation',new_hour,ROOT/'results/monitor_confirmation_v1/LAST_ensemble_confirmation.parquet')]
    cases=[];pred_provenance=[]
    for label,index,split,hour,path in cohorts:
        index=index.loc[index.split.eq(split)].reset_index(drop=True);prediction=pd.read_parquet(path).reset_index(drop=True)
        assert index[['station','target_date']].equals(prediction[['station','target_date']])
        np.testing.assert_array_equal(index.label_pm25,prediction.y)
        day=index.target_date_index.to_numpy();station=index.station_index.to_numpy()
        prev=raw[day-1,station,0];last=hour[day-1,station,0]
        mask=(index.label_pm25.to_numpy()>150)&(prev<=75)&(last<=75)
        f=index.loc[mask].copy();f['scope']=label;f['previous_daily']=prev[mask];f['origin_last']=last[mask]
        f['prediction']=prediction.prediction.to_numpy()[mask];f['square_error']=(f.prediction.astype('float64')-f.label_pm25.astype('float64'))**2
        f['city']=catalog.city.to_numpy()[f.station_index.to_numpy()]
        f['target_PM10']=raw[f.target_date_index.to_numpy(),f.station_index.to_numpy(),1]
        f['PM25_to_PM10_daily_ratio']=f.label_pm25/f.target_PM10
        cases.append(f);pred_provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
    cases=pd.concat(cases,ignore_index=True)
    need=set(cases.target_date_index.astype(int))|set(cases.target_date_index.astype(int)-1)
    records=[];counts={};last_hour={};hourly_cases={}
    for number,day in enumerate(sorted(need),1):
        date=dates[day];entry=sources.loc[date];assert entry.status=='ok'
        path=SOURCE/entry.source;assert fingerprint(path)==entry.sha256
        frame,stations,flags=parse_source(path.read_bytes());summary,qc=summarize_day(frame,stations,date)
        positions=codes.get_indexer(stations);assert (positions>=0).all()
        np.testing.assert_array_equal(summary[AIR].to_numpy(dtype='float32'),raw[day,positions,:])
        features,daily,count,extra=extract_frame(frame,stations,date);np.testing.assert_array_equal(daily,raw[day,positions,0])
        records.append(dict(date=str(date.date()),source=entry.source,sha256=entry.sha256,all_pollutants_recovered=True))
        for row in cases.loc[cases.target_date_index.eq(day)].itertuples(index=False):
            pos=stations.index(row.station);counts[(row.scope,row.station,day)]=int(count[pos])
            pm=hourly(frame,row.station,date,'PM2.5');pm10=hourly(frame,row.station,date,'PM10')
            hourly_cases[(row.scope,row.station,day,'target')]=(pm,pm10)
        for row in cases.loc[cases.target_date_index.eq(day+1)].itertuples(index=False):
            pos=stations.index(row.station);np.testing.assert_array_equal(features[pos,0],row.origin_last)
            last_hour[(row.scope,row.station,day+1)]=int(23-features[pos,4])
            hourly_cases[(row.scope,row.station,day+1,'origin')]=(hourly(frame,row.station,date,'PM2.5'),hourly(frame,row.station,date,'PM10'))
        if number%25==0:print(f'PASS source-day {number}/{len(need)}',flush=True)
    cases['valid_target_pm25_hours']=[counts[(r.scope,r.station,r.target_date_index)] for r in cases.itertuples(index=False)]
    cases['origin_last_hour']=[last_hour[(r.scope,r.station,r.target_date_index)] for r in cases.itertuples(index=False)]
    lat=np.deg2rad(catalog.lat.to_numpy(dtype='float64'));lon=np.deg2rad(catalog.lon.to_numpy(dtype='float64'))
    peers=[]
    for row in cases.itertuples(index=False):
        i=row.station_index;a=np.sin((lat-lat[i])/2)**2+np.cos(lat)*np.cos(lat[i])*np.sin((lon-lon[i])/2)**2
        distance=6371.*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
        mask=(distance<=50)&(np.arange(len(lat))!=i)&np.isfinite(raw[row.target_date_index,:,0])
        values=raw[row.target_date_index,mask,0]
        peers.append(dict(peers_within50km=int(mask.sum()),neighbor_pm25_median=float(np.median(values)) if len(values) else np.nan,
                          neighbor_fraction_above150=float(np.mean(values>150)) if len(values) else np.nan))
    cases=pd.concat([cases,pd.DataFrame(peers)],axis=1);assert cases.valid_target_pm25_hours.ge(20).all()
    cases.to_csv(OUTPUT/'all_low_origin_severe_cases.csv',index=False)
    pd.DataFrame(records).to_csv(OUTPUT/'source_replay_checks.csv',index=False)
    dominance=[]
    for label,f in cases.groupby('scope'):
        ordered=f.sort_values('square_error',ascending=False)
        for n in [1,2,5,10]:dominance.append(dict(scope=label,top_rows=n,total_rows=len(f),fraction_of_subgroup_SSE=float(ordered.head(n).square_error.sum()/f.square_error.sum())))
    dominance=pd.DataFrame(dominance);dominance.to_csv(OUTPUT/'extreme_error_concentration.csv',index=False)
    chosen=cases.loc[cases.scope.eq('2024_confirmation')].sort_values('label_pm25',ascending=False).drop_duplicates('target_date').head(4)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,row in zip(axes.flat,chosen.itertuples(index=False)):
        pm,pm10=hourly_cases[(row.scope,row.station,row.target_date_index,'target')]
        previous,previous10=hourly_cases[(row.scope,row.station,row.target_date_index,'origin')]
        ax.plot(np.arange(-24,24),np.r_[previous,pm],label='PM2.5');ax.plot(np.arange(-24,24),np.r_[previous10,pm10],label='PM10',alpha=.75)
        ax.axvline(-.5,color='gray',linestyle='--');ax.axhline(75,color='black',linewidth=.6)
        ax.set(title=f'{row.station} / {row.target_date:%Y-%m-%d}',xlabel='Hour relative to target midnight',ylabel='Recorded concentration (ug/m3)');ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Largest low-origin severe days: raw hourly replay, no data removed',fontsize=11);fig.tight_layout()
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'largest_events_hourly.{extension}',dpi=220)
    plt.close(fig)
    display=cases.sort_values(['scope','label_pm25'],ascending=[True,False]).groupby('scope',group_keys=False).head(10)
    columns=['scope','station','city','target_date','label_pm25','target_PM10','PM25_to_PM10_daily_ratio','previous_daily','origin_last','valid_target_pm25_hours','peers_within50km','neighbor_pm25_median','prediction']
    report='# 原点末次仍低的严重起涨：来源与区域信号审计\n\n这是已评估后的诊断，不用于训练筛选、删样本、调权重或重报更好成绩。2023开发182条、2024纯监测确认90条，均为前日日均≤75、末次小时≤75而目标日均>150；所有案例及其目标/前日源文件都保留。\n\n'
    report+=f'回放{len(records)}个不同日期的原始源文件：SHA256符合原清单，所有六种污染物日均与张量完整回算一致，原点末次PM2.5也与输入一致，目标日有效PM2.5小时≥20。回算一致证明派生数据可追溯，不自动证明仪器测量或事件成因正确。\n\n前十高值案例：\n\n'+display[columns].round(4).to_markdown(index=False)
    report+='\n\n子组误差集中度（相关邻站行仍可能属于同一事件，不当成独立样本）：\n\n'+dominance.round(4).to_markdown(index=False)
    report+='\n\n![原始小时过程](largest_events_hourly.png)\n\n邻站仅作事后来源/空间一致性诊断，使用50km内有坐标和当日记录的其他站，未进入模型预测。PM2.5/PM10比值仅是测量一致性线索，不据此删除高峰或自动判定沙尘、燃烧、仪器异常。成因需要独立气象/监测质量记录确认；本审计没有创建新的独立确认集。两个年份的LSTM信息/气象不同，案例预测不作为跨场景公平模型排名。\n'
    (OUTPUT/'严重起涨来源审计报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_days=len(records),case_rows=len(cases),all_six_daily_pollutants_replayed=True,
        all_origin_last_replayed=True,no_cohort_changes=True,prediction_provenance=pred_provenance,script_sha256=fingerprint(__file__)))
    print(display[columns].to_string(index=False))
    print(dominance.to_string(index=False))


if __name__=='__main__':main()
