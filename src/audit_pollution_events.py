"""Training-only episode proxy and descriptive onset/transition prediction audit."""
import json
import warnings
import numpy as np
import pandas as pd
from national_train import ROOT,DATA
from national_gan import BASE,write_json,fingerprint

def segments(values,threshold=75.):
    high=np.isfinite(values)&(np.asarray(values)>threshold)
    changes=np.diff(np.r_[False,high,False].astype('int8'))
    return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))

def stages(y,previous):
    y=np.asarray(y);previous=np.asarray(previous)
    return np.where(y>75,np.where(previous<=75,'onset','persistent_high'),
                    np.where(previous>75,'recovery','ordinary'))

def metric(y,p):
    error=np.asarray(p,dtype='float64')-np.asarray(y,dtype='float64')
    return dict(n=len(y),RMSE=float(np.sqrt(np.mean(error**2))),MAE=float(np.mean(abs(error))),bias=float(error.mean()),
                detected_high_fraction=float(np.mean(np.asarray(p)>75)))

def main():
    output=ROOT/'results/national_event_audit_v1';output.mkdir(parents=True,exist_ok=True)
    index=pd.read_parquet(BASE/'cohort.parquet')
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    date_axis=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    mapping=np.load(DATA/'station_to_weather_grid.npy')
    training=index.loc[index.split.eq('train')]
    previous=raw[training.target_date_index.to_numpy()-1,training.station_index.to_numpy(),0].astype('float64')
    truth=training.label_pm25.to_numpy(dtype='float64');delta=truth-previous
    jump_threshold=float(np.quantile(delta[delta>0],.95))
    period=(date_axis>='2015-01-01')&(date_axis<='2021-12-31')
    days=date_axis[period];station_ids=np.sort(training.station_index.unique())
    assert (mapping[station_ids]>=0).all()
    air=np.asarray(raw[period][:,station_ids,0])
    episodes=[];grid_records=[];episode_count=0;grid_high_days=0
    for grid in np.unique(mapping[station_ids]):
        columns=mapping[station_ids]==grid;values=air[:,columns]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(values,axis=1)
        boundaries=segments(median)
        grid_records.append(dict(grid_index=int(grid),station_count=int(columns.sum()),valid_days=int(np.isfinite(median).sum()),
                                 high_days=int((median>75).sum()),episodes=len(boundaries)))
        grid_high_days+=int((median>75).sum())
        for start,end in boundaries:
            episodes.append(dict(episode_id=episode_count,grid_index=int(grid),start_date=days[start],end_date=days[end-1],
                                 days=end-start,peak_grid_median=float(np.nanmax(median[start:end])),
                                 valid_station_days=int(np.isfinite(values[start:end]).sum()),
                                 high_station_days=int((values[start:end]>75).sum())))
            episode_count+=1
    pd.DataFrame(episodes).to_parquet(output/'training_grid_episodes.parquet',index=False)
    pd.DataFrame(grid_records).to_csv(output/'training_grid_episode_counts.csv',index=False)
    train_stage=stages(truth,previous)
    training_groups=pd.DataFrame({'stage':train_stage,'extreme':truth>150,'rapid_rise':(truth>75)&(delta>jump_threshold)})
    train_counts=training_groups.groupby(['stage','extreme','rapid_rise']).size().rename('samples').reset_index()
    train_counts.to_csv(output/'training_stage_counts.csv',index=False)
    evaluation=index.loc[index.split.eq('development_test')].reset_index(drop=True)
    np.testing.assert_array_equal(raw[evaluation.target_date_index.to_numpy(),evaluation.station_index.to_numpy(),0],evaluation.label_pm25)
    previous=raw[evaluation.target_date_index.to_numpy()-1,evaluation.station_index.to_numpy(),0].astype('float64')
    truth=evaluation.label_pm25.to_numpy(dtype='float64');delta=truth-previous;stage=stages(truth,previous)
    frames={
        'Ordinary':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_development_test_ensemble.parquet',
        'Fixed_weighted':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_weighted_development_test_ensemble.parquet',
        'ROS':ROOT/'results/national_gan_v1/ROS_selected_ensemble_development_test.parquet',
        'GAN_v1':ROOT/'results/national_gan_v1/GAN_selected_ensemble_development_test.parquet',
        'GAN_v2':ROOT/'results/national_gan_v2/GAN_selected_ensemble_development_test.parquet',
        'LDS':ROOT/'results/national_lds_v1/LDS_ensemble_development_test.parquet'}
    records=[]
    for name,path in frames.items():
        if not path.exists():continue
        frame=pd.read_parquet(path).reset_index(drop=True)
        assert frame[['station','target_date']].equals(evaluation[['station','target_date']])
        np.testing.assert_array_equal(frame.y,truth)
        prediction=frame.prediction.to_numpy(dtype='float64')
        for group in ['onset','persistent_high','recovery','ordinary']:
            mask=stage==group
            records.append(dict(method=name,group=group,**metric(truth[mask],prediction[mask])))
        for group,mask in [('onset_above150',(stage=='onset')&(truth>150)),('persistent_above150',(stage=='persistent_high')&(truth>150)),
                           ('rapid_rise_high',(truth>75)&(delta>jump_threshold))]:
            if mask.any():records.append(dict(method=name,group=group,**metric(truth[mask],prediction[mask])))
    metrics=pd.DataFrame(records);metrics.to_csv(output/'stage_metrics.csv',index=False)
    metadata=dict(status='complete',cohort_sha256=fingerprint(BASE/'cohort.parquet'),train_cutoff='2021-12-31',
        training_stations=len(station_ids),training_raw_valid_station_days=int(np.isfinite(air).sum()),
        training_raw_high_station_days=int((air>75).sum()),training_grid_high_days=grid_high_days,training_grid_episodes=episode_count,
        grids=len(grid_records),positive_training_increment_q95=jump_threshold,
        event_proxy='same ERA5 grid, median of observed qualified training stations, consecutive calendar days>75; missing days split',
        event_limitations='Proxy grouping only; different grids can share physical events. Not an independent nationwide event count.',
        leakage_guard='Episode counts and increment threshold derived only from 2015-2021; target-defined stages are diagnostic/train labels, never predictor inputs.',
        evaluation='2023 previously viewed development data; stage errors must not be used directly as training sampling weights.')
    write_json(output/'metadata.json',metadata)
    report='# 全国污染阶段与事件计数诊断\n\n'
    report+=f'训练期原始有效站点日中，>75标签为{metadata["training_raw_high_station_days"]:,}条；同网格中位数>75的日数为{grid_high_days:,}，连续网格级episode为{episode_count:,}个。它们是不同计数单位，不能把站点行数当作独立污染过程数，也不能把本代理episode当作全国独立物理事件。\n\n'
    report+=f'快速上升门槛来自2015–2021年正增量的95%分位数：{jump_threshold:.3f}。起涨定义为前日≤75、目标日>75；持续高值为前日与目标日都>75。未来目标标签只用于训练样本归类和事后诊断，不作为预测输入。\n\n'
    report+='训练候选阶段计数：\n\n'+train_counts.to_markdown(index=False)+'\n\n2023年开发性阶段误差（偏差=预测−真实）：\n\n'+metrics.round(4).to_markdown(index=False)
    report+='\n\n起涨组中的 detected_high_fraction 可理解为该组>75检测召回，其他组含义不同，不作统一分类准确率。此诊断用于提出假说，2023年误差不用于新训练预算或条件支持范围。难度估计需下一轮训练内按时间交叉拟合，且另找独立时期/地区确认。\n'
    (output/'污染阶段诊断.md').write_text(report,encoding='utf-8')
    print(json.dumps(metadata,ensure_ascii=False,indent=2));print(metrics.loc[metrics.group.str.contains('onset|rapid')].to_string(index=False))

if __name__=='__main__':main()
