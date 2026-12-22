"""Recompute past-only statistics and verify temporal OOF predictions and main-cohort coverage."""
import gc
import json
import numpy as np
import pandas as pd
import torch
from national_oof_support import ROOT, DATA, BASE, OUTPUT, YEARS, SEED, EPOCHS, FoldStudy
from national_gan import fingerprint, write_json
from national_train import fit_transform, score
from national_matched_train import MatchedForecast
from audit_pollution_events import stages, metric


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['sources'].items():assert fingerprint(ROOT/p)==digest
    for p,digest in lock['inputs'].items():assert fingerprint(DATA/p)==digest
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    dates=pd.DatetimeIndex(pd.read_parquet(DATA/'tensor_dates.parquet').date)
    raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r');met=np.load(DATA/'weather_daily_provisional.npy',mmap_mode='r')
    mapping=np.load(DATA/'station_to_weather_grid.npy')
    checks,frames,metrics=[] ,[],[]
    eligibility={}
    for year in YEARS:
        directory=OUTPUT/f'fold_{year}';cohort=pd.read_parquet(directory/'cohort.parquet')
        meta=json.loads((directory/'cohort_metadata.json').read_text(encoding='utf-8'))
        assert meta['cohort_sha256']==fingerprint(directory/'cohort.parquet')
        fit=cohort.loc[cohort.split.eq('fit')];oof=cohort.loc[cohort.split.eq('oof')]
        cutoff=pd.Timestamp(year-1,12,24)
        assert fit.target_date.max()<=cutoff and oof.target_date.dt.year.eq(year).all()
        assert fit.target_date_index.max()<oof.target_date_index.min()-7
        # Independent raw qualification and direct-history completeness check.
        period=(dates>='2015-01-01')&(dates<=cutoff)
        coverage=np.isfinite(raw[period,:,0]).mean(axis=0)
        allowed=(coverage>=.70)&(mapping>=0)
        saved=pd.read_csv(directory/'past_station_eligibility.csv')
        np.testing.assert_allclose(saved.training_label_coverage,coverage,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(saved.eligible,allowed)
        seen=np.zeros(raw.shape[1],dtype=bool);seen[fit.station_index.unique()]=True
        np.testing.assert_array_equal(saved.seen_in_fit,seen)
        assert allowed[cohort.station_index.to_numpy()].all() and seen[oof.station_index.to_numpy()].all()
        np.testing.assert_array_equal(cohort.weather_grid_index,mapping[cohort.station_index.to_numpy()])
        np.testing.assert_array_equal(raw[cohort.target_date_index.to_numpy(),cohort.station_index.to_numpy(),0],cohort.label_pm25)
        for part in np.array_split(np.arange(len(cohort)),20):
            d=cohort.target_date_index.to_numpy()[part,None]-np.arange(7,0,-1)
            s=cohort.station_index.to_numpy()[part,None];g=cohort.weather_grid_index.to_numpy()[part,None]
            assert np.isfinite(raw[d,s,0]).all() and np.isfinite(met[d,g]).all()
        end=int(cohort.target_date_index.max())+1
        for data,train,filename in [(raw[:end],fit,'preprocessor_air.npz'),
            (met[:end],fit[['target_date_index','weather_grid_index']].rename(columns={'weather_grid_index':'station_index'}),'preprocessor_weather.npz')]:
            normalized,stats=fit_transform(data,train);del normalized;gc.collect()
            saved_stats=np.load(directory/filename)
            for key,value in stats.items():np.testing.assert_array_equal(saved_stats[key],value)
        scale=float(fit.label_pm25.std(ddof=0))
        np.testing.assert_equal(scale,float(np.load(directory/'preprocessor_air.npz')['target_scale']))
        info=json.loads((directory/'completion.json').read_text(encoding='utf-8'))
        assert info['status']=='complete' and info['epochs']==EPOCHS and info['seed']==SEED
        for filename,key in [('fixed_epoch_model.pt','checkpoint_sha256'),('preprocessor_air.npz','air_stats_sha256'),('preprocessor_weather.npz','met_stats_sha256')]:
            assert fingerprint(directory/filename)==info[key]
        h=pd.read_csv(directory/'training_history.csv');np.testing.assert_array_equal(h.epoch,np.arange(1,EPOCHS+1))
        assert not any(c in h.columns for c in ['RMSE','RMSE_high','selection_score'])
        study=FoldStudy(year)
        state=torch.load(directory/'fixed_epoch_model.pt',map_location='cuda',weights_only=True)
        assert state['epoch']==EPOCHS and state['seed']==SEED and state['year']==year
        model=MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
        p=study.predict(model);f=pd.read_parquet(directory/'oof_predictions.parquet')
        assert f[['station','target_date']].reset_index(drop=True).equals(oof[['station','target_date']].reset_index(drop=True))
        np.testing.assert_array_equal(f.y,oof.label_pm25)
        np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
        np.testing.assert_allclose(f.error_prediction_minus_y,f.prediction-f.y,rtol=1e-6,atol=1e-5)
        np.testing.assert_allclose(f.underprediction_y_minus_prediction,f.y-f.prediction,rtol=1e-6,atol=1e-5)
        for key,value in score(f.y,f.prediction).items():np.testing.assert_allclose(value,info['metrics'][key],rtol=1e-9,atol=1e-9)
        previous=raw[f.target_date_index.to_numpy()-1,f.station_index.to_numpy(),0]
        metrics.append(dict(year=year,method='Fixed10_LSTM',**score(f.y,f.prediction)))
        metrics.append(dict(year=year,method='Persistence',**score(f.y,previous)))
        f['fold_year']=year;frames.append(f)
        eligibility[year]=saved
        checks.append(dict(year=year,n=len(f),max_prediction_difference=float(np.max(abs(p-f.prediction.to_numpy()))),
            past_preprocessors_recomputed=True,past_station_eligibility_recomputed=True,purge_verified=True))
        del model,study;gc.collect();torch.cuda.empty_cache();print(f'PASS OOF fold {year}',flush=True)
    combined=pd.concat(frames,ignore_index=True)
    assert not combined.duplicated(['station','target_date']).any()
    combined.to_parquet(OUTPUT/'oof_predictions_all.parquet',index=False)
    main=pd.read_parquet(BASE/'cohort.parquet')
    main=main.loc[main.split.eq('train'),['station','station_index','target_date','target_date_index','label_pm25']].reset_index(drop=True)
    overlap=main.merge(combined[['station','target_date','y','prediction','fold_year']],on=['station','target_date'],how='left',validate='one_to_one')
    covered=overlap.prediction.notna()
    np.testing.assert_array_equal(overlap.loc[covered,'label_pm25'],overlap.loc[covered,'y'])
    reasons=np.full(len(overlap),'before_oof_years',dtype=object)
    reasons[covered]='covered'
    years=overlap.target_date.dt.year.to_numpy()
    for year in YEARS:
        missing=(years==year)&~covered.to_numpy()
        s=overlap.loc[missing,'station_index'].to_numpy()
        records=eligibility[year].set_index('station_index').loc[s]
        assert (~records.eligible|~records.seen_in_fit).all(),'Unexplained OOF coverage gap'
        reasons[missing]=np.where(~records.eligible,'past_station_ineligible','no_fit_history')
    overlap['coverage_reason']=reasons
    overlap.loc[covered].to_parquet(OUTPUT/'main_training_oof_overlap.parquet',index=False)
    coverage_table=overlap.assign(year=years,high=overlap.label_pm25.gt(75)).groupby(['year','coverage_reason']).agg(rows=('station','size'),high_rows=('high','sum')).reset_index()
    coverage_table.to_csv(OUTPUT/'main_cohort_coverage.csv',index=False)
    supported=overlap.loc[covered].copy()
    supported['underprediction']=supported.label_pm25-supported.prediction
    previous=raw[supported.target_date_index.to_numpy()-1,supported.station_index.to_numpy(),0]
    supported['stage']=stages(supported.label_pm25,previous)
    supported['severity']=np.where(supported.label_pm25>150,'above150',np.where(supported.label_pm25>75,'75to150','at_most75'))
    support_rows=[]
    for (year,stage,severity),f in supported.groupby([supported.target_date.dt.year,'stage','severity']):
        values=f.underprediction.to_numpy(dtype='float64')
        support_rows.append(dict(year=int(year),stage=stage,severity=severity,
            residual_mean=float(values.mean()),residual_std=float(values.std()),
            residual_q05=float(np.quantile(values,.05)),residual_q50=float(np.quantile(values,.5)),
            residual_q95=float(np.quantile(values,.95)),**metric(f.label_pm25,f.prediction)))
    supports=pd.DataFrame(support_rows);supports.to_csv(OUTPUT/'training_oof_residual_stage_statistics.csv',index=False)
    table=pd.DataFrame(metrics);table.to_csv(OUTPUT/'metrics.csv',index=False)
    report='# 训练期时间交叉拟合残差准备\n\n'
    report+='完成两个单种子固定10轮模型，每折仅用外折前年12月24日及之前的过去数据选择站点和拟合预处理。边界7日purge，外折标签只在训练完成后计算残差，不选模型。预处理和资格全部重算、两个模型的完整外折预测重载通过。\n\n'
    report+='折规模：\n\n'+pd.read_csv(OUTPUT/'fold_counts.csv').drop(columns=['cohort_sha256']).to_markdown(index=False)
    report+='\n\n相同外折队列上的参考误差：\n\n'+table.round(4).to_markdown(index=False)
    report+=f'\n\n主训练队列共有{len(main):,}行，其中{int(covered.sum()):,}行有严格过去拟合的OOF预测，占{covered.mean():.2%}；未覆盖行明确保留原因，未用训练内误差补齐。外折全部预测有{len(combined):,}行，部分属于当时合格、但未进入当前全期主队列的站点，因此两个数量不同。\n\n'
    report+=coverage_table.to_markdown(index=False)
    report+='\n\n主训练队列被覆盖行的阶段残差（真实−预测；正值为低估）：\n\n'+supports.round(4).to_markdown(index=False)
    report+='\n\n这些是训练期支持准备，不是2023新模型效果，也不是独立盲测。固定10轮模型可能有拟合偏差，残差同时含真实难度与该模型局限，单种子两折不足以证明难度稳定。2015–2019和未覆盖站点日没有逐行OOF残差；若将组级支持外推到这些行，须另行声明并验证。OOF原始预测不输入实际预测器的未来标签；目标定义阶段仅用于训练统计。后续生成筛选应校准条件分布而非强迫生成标签接近教师点预测，避免删掉真实突升。当前未应用这些残差选择扩充配额或训练新GAN，ERA5来源与单位仍待核验。\n'
    (OUTPUT/'训练期OOF支持准备报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',fold_checks=checks,full_oof_rows=len(combined),
        main_training_rows=len(main),main_training_covered_rows=int(covered.sum()),main_training_coverage=float(covered.mean()),
        source_and_input_locks_verified=True,verifier_sha256=fingerprint(__file__)))
    print(table[['year','method','RMSE','RMSE_high']].to_string(index=False));print(coverage_table.to_string(index=False))


if __name__=='__main__':main()
