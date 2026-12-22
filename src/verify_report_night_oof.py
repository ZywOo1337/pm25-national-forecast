"""Recompute past-only qualification/statistics and replay all twelve OOF models."""
import gc
import json
import numpy as np
import pandas as pd
import torch
from night_oof_last import OUTPUT, EXT, YEARS, LOSSES, LastFold, OLD_HOUR
from national_gan import ROOT, DATA, BASE, fingerprint, write_json
from national_preprocess import SOURCE
from national_train import score
from national_matched_train import MatchedForecast
from audit_pollution_events import stages, metric


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    paths={'old_hour_sha256':OLD_HOUR/'hour_features.npy','manifest_sha256':DATA/'source_manifest.csv',
           'air_sha256':DATA/'pollutant_daily.npy','weather_sha256':DATA/'weather_daily_provisional.npy',
           'dates_sha256':DATA/'tensor_dates.parquet','station_map_sha256':DATA/'station_to_weather_grid.npy'}
    for key,path in paths.items():assert fingerprint(path)==lock[key]
    for year,digest in lock['annual_sha256'].items():assert fingerprint(DATA/f'sample_index_{year}_with_met.parquet')==digest
    extension=json.loads((EXT/'completion.json').read_text(encoding='utf-8'));assert fingerprint(EXT/'hour_features.npy')==extension['feature_sha256']
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    known=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(OLD_HOUR/'source_manifest.csv').date))
    old=np.load(OLD_HOUR/'hour_features.npy',mmap_mode='r');hour=np.load(EXT/'hour_features.npy',mmap_mode='r')
    np.testing.assert_array_equal(old[dates.isin(known)],hour[dates.isin(known)])
    source_checks=pd.read_csv(EXT/'extra_source_checks.csv')
    for row in source_checks.itertuples(index=False):assert fingerprint(SOURCE/row.source)==row.sha256
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');mapping=np.load(DATA/'station_to_weather_grid.npy')
    records=[];checks=[];all_frames={loss:[] for loss in LOSSES};past_checks=[]
    for year in YEARS:
        directory=OUTPUT/f'fold_{year}';cohort=pd.read_parquet(directory/'cohort.parquet')
        fit=cohort.loc[cohort.split.eq('fit')];outer=cohort.loc[cohort.split.eq('oof')]
        cutoff=pd.Timestamp(year-1,12,24);period=(dates>='2015-01-01')&(dates<=cutoff)
        coverage=np.isfinite(raw[period,:,0]).mean(0);eligible=(coverage>=.70)&(mapping>=0)
        table=pd.read_csv(directory/'past_eligibility.csv')
        np.testing.assert_allclose(coverage,table.past_coverage,rtol=1e-14,atol=1e-14)
        np.testing.assert_array_equal(eligible,table.eligible)
        expected_fit=pd.concat([pd.read_parquet(DATA/f'sample_index_{y}_with_met.parquet') for y in range(2015,year)],ignore_index=True)
        expected_fit=expected_fit.loc[(expected_fit.target_date<=cutoff)&eligible[expected_fit.station_index.to_numpy()]&expected_fit.weather_history_complete_provisional]
        assert fit[['station','target_date']].reset_index(drop=True).equals(expected_fit[['station','target_date']].reset_index(drop=True))
        seen=np.zeros(raw.shape[1],dtype=bool);seen[fit.station_index.unique()]=True;np.testing.assert_array_equal(seen,table.seen)
        expected_outer=pd.read_parquet(DATA/f'sample_index_{year}_with_met.parquet')
        expected_outer=expected_outer.loc[eligible[expected_outer.station_index.to_numpy()]&seen[expected_outer.station_index.to_numpy()]&expected_outer.weather_history_complete_provisional]
        assert outer[['station','target_date']].reset_index(drop=True).equals(expected_outer[['station','target_date']].reset_index(drop=True))
        assert fit.target_date_index.max()<outer.target_date_index.min()-7
        # fit_stats=True recalculates all three preprocessors and asserts every stored value.
        study=LastFold(year,True)
        past_checks.append(dict(year=year,qualification_recomputed=True,statistics_recomputed=True,fit_last_date=str(fit.target_date.max()),outer_first_date=str(outer.target_date.min())))
        previous=raw[outer.target_date_index.to_numpy()-1,outer.station_index.to_numpy(),0]
        last=hour[outer.target_date_index.to_numpy()-1,outer.station_index.to_numpy(),0]
        for loss in LOSSES:
            info=json.loads((directory/f'{loss}_completion.json').read_text(encoding='utf-8'))
            assert fingerprint(directory/f'{loss}_model.pt')==info['checkpoint_sha256']
            state=torch.load(directory/f'{loss}_model.pt',map_location='cuda',weights_only=True)
            assert state['year']==year and state['loss']==loss and state['epoch']==10 and state['seed']==42
            history=pd.read_csv(directory/f'{loss}_history.csv');assert history.epoch.tolist()==list(range(1,11))
            assert 'selection_score' not in history.columns
            model=MatchedForecast(raw.shape[1],50).cuda();model.load_state_dict(state['state_dict'])
            f=pd.read_parquet(directory/f'{loss}_predictions.parquet')
            assert f[['station','target_date']].reset_index(drop=True).equals(outer[['station','target_date']].reset_index(drop=True))
            np.testing.assert_array_equal(f.y,outer.label_pm25)
            p=study.predict(model);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
            for key,value in score(f.y,f.prediction).items():np.testing.assert_allclose(value,info['metrics'][key],rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(f.underprediction,f.y-f.prediction,rtol=1e-7,atol=1e-6)
            for method,pred in [(loss,f.prediction.to_numpy()),('Persistence',previous),('OriginLast',last)]:
                records.append(dict(year=year,method=method,**score(f.y,pred)))
            f=f.copy();f['fold_year']=year;f['loss']=loss;f['previous']=previous;f['origin_last']=last
            all_frames[loss].append(f)
            checks.append(dict(year=year,loss=loss,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            del model;torch.cuda.empty_cache();print(f'PASS OOF {year} {loss}',flush=True)
        del study;gc.collect();torch.cuda.empty_cache()
    metrics=pd.DataFrame(records).drop_duplicates(['year','method']);metrics.to_csv(OUTPUT/'fold_metrics.csv',index=False)
    main=pd.read_parquet(BASE/'cohort.parquet');main=main.loc[main.split.eq('train')].copy();coverage_rows=[];stage_rows=[]
    for loss,parts in all_frames.items():
        f=pd.concat(parts,ignore_index=True);assert not f.duplicated(['station','target_date']).any()
        f.to_parquet(OUTPUT/f'{loss}_oof_predictions.parquet',index=False)
        merge=main.merge(f[['station','target_date','y','prediction','underprediction','fold_year']],on=['station','target_date'],how='left',validate='one_to_one')
        covered=merge.prediction.notna();np.testing.assert_array_equal(merge.loc[covered,'label_pm25'],merge.loc[covered,'y'])
        merge.to_parquet(OUTPUT/f'{loss}_main_train_support.parquet',index=False)
        for year in list(range(2015,2022))+['all']:
            mask=np.ones(len(merge),bool) if year=='all' else pd.DatetimeIndex(merge.target_date).year==year
            for label,group in [('all',mask),('above75',mask&(merge.label_pm25.to_numpy()>75)),('above150',mask&(merge.label_pm25.to_numpy()>150))]:
                n=int(group.sum());c=int((group&covered).sum());coverage_rows.append(dict(loss=loss,year=year,group=label,total=n,covered=c,fraction=c/n if n else np.nan))
        stage=stages(f.y.to_numpy(),f.previous.to_numpy());y=f.y.to_numpy();last=f.origin_last.to_numpy()
        for label,mask in [('all',np.ones(len(f),bool)),('onset',stage=='onset'),('recovery',stage=='recovery'),('onset_above150',(stage=='onset')&(y>150)),
                           ('onset_above150_last_low',(stage=='onset')&(y>150)&(last<=75)),('onset_above150_last_high',(stage=='onset')&(y>150)&(last>75))]:
            stage_rows.append(dict(loss=loss,group=label,**metric(y[mask],f.prediction.to_numpy()[mask])))
    cov=pd.DataFrame(coverage_rows);cov.to_csv(OUTPUT/'main_train_support_coverage.csv',index=False)
    stage=pd.DataFrame(stage_rows);stage.to_csv(OUTPUT/'oof_stage_metrics.csv',index=False)
    report='# 末次小时信息的过去滚动 OOF 核验\n\n2016—2021 六个外推年份，MSE/W2 各六个模型。每折仅使用外推年之前的历史，按过去覆盖率重新选站；训练截止上一年 12 月 24 日，保留七天间隔。固定十轮、种子 42，不用外推误差选轮次、权重或站点。每折空气、气象、小时标准化均只拟合该折真实训练输入。\n\n'
    report+='逐折结果（不是最终 2023/2024 实验成绩）：\n\n'+metrics.round(4).to_markdown(index=False)
    report+='\n\n最终训练队列的可用残差覆盖：\n\n'+cov.loc[cov.loss.eq('MSE')].round(4).to_markdown(index=False)
    report+='\n\n污染阶段诊断：\n\n'+stage.round(4).to_markdown(index=False)
    report+='\n\n2015 年没有更早的完整训练窗口，因此没有 OOF 残差。后来达到全国主队列资格、但早期覆盖不足的站点也不会获得伪造残差。缺失支持必须显式回退，不能填成零误差。当前 GAN 未使用本批残差；这批数据为后续可靠性策略提供训练期证据，不构成已验证的原创算法。十二个完整预测已从检查点重算；原小时数据未改写，补齐日期源文件指纹通过。OOF 只有一个种子，不把种子稳定性或小样本阶段结果解释为确定性证明。\n'
    (OUTPUT/'历史滚动OOF核验报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,old_hour_unchanged=True,new_source_days=len(source_checks),
        past_only_fold_checks=past_checks,full_prediction_reload=checks,verifier_sha256=fingerprint(__file__)))
    print(cov.loc[cov.year.eq('all')].to_string(index=False))


if __name__=='__main__':main()
