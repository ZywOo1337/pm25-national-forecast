"""Independent count/missing checks and full replay for the dose sham ablation."""
import json
import numpy as np
import pandas as pd
import torch
import regional_generation_v2 as primary
from regional_gate_dose import ROOT,SOURCE,OUTPUT,METHODS,SEEDS,shuffled_mask
from national_gan import fingerprint,write_json
from national_matched_train import MatchedForecast
from national_evening_train import initial_hash
from national_train import score
from night_alarm_calibration import calibration_cut,operating
from report_national_comparison import ensemble,aligned
from night_report_common import analyse,report_tables

PAIRS=[('GAN_GATE_MSE','GAN_SHAM_MSE'),('DONOR_GATE_MSE','DONOR_SHAM_MSE'),('GAN_SHAM_MSE','DONOR_SHAM_MSE')]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text())['new_forecasters']==6
    assert json.loads((SOURCE/'verification.json').read_text())['status']=='passed'
    declaration=(ROOT/'REGIONAL_GATE_DOSE_PROTOCOL.md').stat().st_mtime
    development_paths=list(SOURCE.glob('*_development_test.parquet'))+list(SOURCE.glob('*_development_2024.parquet'))
    assert development_paths and declaration<min(p.stat().st_mtime for p in development_paths)
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text())
    for p,h in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/p)==h
    for row in json.loads((OUTPUT/'reuse_provenance.json').read_text()):assert fingerprint(ROOT/row['source'])==fingerprint(OUTPUT/row['destination'])==row['sha256']
    pool=pd.read_parquet(SOURCE/'cache/high_context.parquet');index=pd.read_parquet(primary.FEATURES/'cohort.parquet');hour=np.load(primary.OLD/'hour_features.npy',mmap_mode='r')
    teacher=pd.read_parquet(primary.OOF/'MSE_main_train_support.parquet');year=np.full(len(index),-1,dtype='int64');year[np.flatnonzero(index.split.eq('train'))]=teacher.fold_year.fillna(-1).to_numpy(dtype='int64')
    mask_checks=[]
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'anchors_{seed}.npy');np.testing.assert_array_equal(anchor,np.load(SOURCE/f'anchors_{seed}.npy'))
        context=pool.set_index('cohort_index').loc[anchor];rows=index.iloc[anchor];last_high=hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]>75
        keys=np.stack([context.category.to_numpy(),last_high.astype('int64'),context.cluster.to_numpy(),year[anchor]],1);np.testing.assert_array_equal(keys,np.load(OUTPUT/f'strata_{seed}.npy'))
        for kind in ['DONOR','GAN']:
            reason=np.load(SOURCE/f'{kind}_GATE_reason_{seed}.npy');mask=np.load(OUTPUT/f'{kind}_SHAM_mask_{seed}.npy')
            np.testing.assert_array_equal(mask,shuffled_mask(reason,keys,seed));assert not mask[reason==0].any()
            # Count comparison through pandas is independent of the shuffle helper's grouping implementation.
            counts=pd.DataFrame(keys,columns=['category','origin','cluster','year']);counts['actual']=(reason==2).astype(int);counts['sham']=mask.astype(int)
            grouped=counts.groupby(['category','origin','cluster','year'])[['actual','sham']].sum();np.testing.assert_array_equal(grouped.actual,grouped.sham)
            candidate=np.load(SOURCE/f'{kind}_synthetic_y_{seed}.npy');expected=np.where(mask,candidate,rows.label_pm25.to_numpy()).astype('float32')
            np.testing.assert_array_equal(expected,np.load(OUTPUT/f'{kind}_SHAM_synthetic_y_{seed}.npy'))
            np.testing.assert_array_equal(expected>150,context.category.to_numpy()%2==1)
            mask_checks.append(dict(seed=seed,kind=kind,strata=len(grouped),n=len(mask),actual_accepted=int((reason==2).sum()),sham_accepted=int(mask.sum()),missing_fixed=True,
                differing_positions=int((mask!=(reason==2)).sum())))
    primary.OUTPUT=OUTPUT;study=primary.RegionalStudy();probe=torch.cat([study.positions[s][:128] for s in study.positions]);x=study.inputs(probe)
    assert torch.count_nonzero(x[:,:,12:38])==0 and torch.count_nonzero(x[:,:,50:62])==0 and x.shape[2]==74
    selected=json.loads((OUTPUT/'selection.json').read_text());assert len(selected['choices'])==6 and selected['status']=='frozen_before_new_development_predictions'
    freeze=(OUTPUT/'selection.json').stat().st_mtime;choices={(c['method'],c['seed']):c for c in selected['choices']};frames={};records=[];checks=[];budgets=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=MatchedForecast(study.raw.shape[1],74).cuda();init=initial_hash(model)
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());c=choices[(method,seed)];path=OUTPUT/f'{method}_{seed}.pt'
            assert info['initial_sha256']==init and info['n_extra']==199248 and info['all_real_rows']==1992472
            assert c['checkpoint_sha256']==info['checkpoint_sha256']==fingerprint(path) and c['validation']==info['validation']
            assert (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            state=torch.load(path,map_location='cuda',weights_only=True);assert state['method']==method and state['information']=='REGION' and state['initial_sha256']==init
            assert state['no_meteorology'] and state['input_features']==74 and state['epoch']==info['best_epoch']==c['best_epoch']
            hist=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');best=float('inf');epoch=0
            for r in hist.itertuples(index=False):
                if r.selection_score<best-.001:best=r.selection_score;epoch=int(r.epoch)
            assert epoch==info['best_epoch']
            budget=int(np.ceil((1992472+199248)/2048));budgets.append(dict(kind=method,seed=seed,n_real=1992472,n_extra=199248,epochs_run=len(hist),total_optimizer_steps=budget*len(hist)))
            model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test','development_2024']:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path);r=study.index.loc[study.index.split.eq(split)]
                np.testing.assert_array_equal(f.station,r.station);np.testing.assert_array_equal(f.target_date,r.target_date);np.testing.assert_array_equal(f.y,r.label_pm25)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5);m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m));checks.append(dict(kind=method,seed=seed,split=split,max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS dose sham {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    for method in METHODS:
        for split in ['validation','development_test','development_2024']:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f;f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    provenance=[];metrics=pd.DataFrame(records);base=pd.read_csv(SOURCE/'metrics.csv')
    for method in primary.METHODS:
        for seed in SEEDS+['ensemble']:
            for split in ['validation','development_test','development_2024']:
                path=SOURCE/f'{method}_{seed}_{split}.parquet';f=pd.read_parquet(path);aligned(frames[(METHODS[0],42,split)],f);frames[(method,seed,split)]=f
                provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)))
    metrics=pd.concat([base,metrics],ignore_index=True);metrics.to_csv(OUTPUT/'metrics.csv',index=False);pd.DataFrame(budgets).to_csv(OUTPUT/'training_budget.csv',index=False)
    tables=analyse(OUTPUT,study,frames,primary.METHODS+METHODS,['development_test','development_2024'],PAIRS,hour)
    cuts={(c['method'],c['seed'],c['nominal_validation_FPR']):c['prediction_cut'] for c in selected['validation_alarm_cuts']};alarms=[]
    for method in METHODS:
        for seed in SEEDS+['ensemble']:
            val=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:assert calibration_cut(val.y,val.prediction,q)==cuts[(method,str(seed),q)]
            for split in ['development_test','development_2024']:
                f=frames[(method,seed,split)]
                for q in [.01,.02,.05]:alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,**operating(f.y,f.prediction,cuts[(method,str(seed),q)])))
    pd.DataFrame(alarms).to_csv(OUTPUT/'validation_cut_alarm_metrics.csv',index=False)
    report='# OOF支持筛选的同剂量随机选择消融\n\n新增6预测器，没有新G/D。每个类别/原点状态/纯监测簇/OOF年份组，随机筛选与残差筛选接受次数完全相同，missing位置固定真实回退；全部真实行和199248额外行预算不变。参数在primary第二个G训练中、尚无新增开发预测时固定；每个补充检查点和告警切点按2022冻结后算两开发时期。2023/2024均已查看，不是独立确认。\n\n'
    report+=pd.DataFrame(mask_checks).to_markdown(index=False)
    for split in ['development_test','development_2024']:report+=report_tables(metrics,tables,split)
    report+='\n\nSHAM不保持逐行接受mask，只保持各组接受次数。少量同质小组可能没有可交换位置；这使残差与随机比较较保守，不消除全部条件分布差异。原GATE教师仍缺少区域信息，仅一个种子；区间逐项95%未多重校正。若gate与sham差异不稳，不能将gate相对未筛选的收益单独解释为质量判别创新。原已核验primary预测只读且逐文件指纹；6新模型18组完整预测重载、6组mask/标签重放及独立pandas分组计数通过。2025未读浓度/误差。\n'
    (OUTPUT/'同剂量筛选消融报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,mask_checks=mask_checks,full_prediction_reload=checks,
        dose_protocol_precedes_primary_new_development_predictions=True,reused_primary_predictions=provenance,
        primary_verification_sha256=fingerprint(SOURCE/'verification.json'),verifier_sha256=fingerprint(__file__)))
    print(tables['paired_intervals'].loc[lambda f:f.block_days.eq(14)].to_string(index=False),flush=True)


if __name__=='__main__':main()
