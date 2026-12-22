"""Full scene donor/gen/forecast replay with independent neighbor point checks."""
import gc
import json
import numpy as np
import pandas as pd
import torch
from scene_dependence import ROOT,SOURCE,OUTPUT,METHODS,REFERENCES,SEEDS,SceneStudy,transfer_hour,primary
from national_gan import fingerprint,write_json
from national_evening_train import initial_hash
from national_matched_train import MatchedForecast
from national_train import score
from report_national_comparison import ensemble,aligned
from night_alarm_calibration import calibration_cut,operating
from night_report_common import analyse,report_tables

PAIRS=[(a+'_'+loss,b+'_'+loss) for loss in ['MSE','W2'] for a,b in [('NN_LABEL','DONOR'),('NN_HOUR','NN_LABEL'),
    ('HCOV','GAN'),('RCOV','HCOV'),('RCOV','GAN'),('RCOV','NN_LABEL'),('RCOV','NN_HOUR'),('RCOV','EP')]]


def main():
    assert json.loads((OUTPUT/'completion.json').read_text())['new_forecasters']==24
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text())
    for p,digest in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/p)==digest
    for r in json.loads((OUTPUT/'reuse_provenance.json').read_text()):assert fingerprint(ROOT/r['source'])==fingerprint(OUTPUT/r['destination'])==r['sha256']
    primary.OUTPUT=OUTPUT;study=SceneStudy();study.setup();study.nearest_donors()
    pool=study.pool;ids=pool.cohort_index.to_numpy();lookup=pd.Index(ids);desc=np.load(OUTPUT/'scene_descriptors.npy');query=np.load(OUTPUT/'nearest_query_ids.npy');neighbors=np.load(OUTPUT/'nearest_donor_ids.npy')
    episodes=pool.episode_key.to_numpy();category=pool.category.to_numpy();diag=pool.diagnostic.to_numpy()
    assert study.index.iloc[ids].split.eq('train').all();assert np.isfinite(desc).all()
    # Independent CPU squared distances and lexicographic tie resolution on fixed 100 queries.
    for qi in np.linspace(0,len(query)-1,min(100,len(query)),dtype=int):
        p=int(lookup.get_loc(query[qi]));bank=np.load(OUTPUT/f'bank_{category[p]}_{int(study.last_high[p])}.npy');b=lookup.get_indexer(bank)
        assert np.all(b>=0) and not diag[b].any();assert np.all(bank[:-1]<bank[1:])
        distance=((desc[b]-desc[p])**2).sum(1);eligible=(episodes[b]!=episodes[p])&(bank!=query[qi]);order=np.lexsort((bank,distance))
        expected=bank[order[eligible[order]]][:32];actual=neighbors[qi,neighbors[qi]>=0];np.testing.assert_array_equal(actual,expected)
    checks_labels=[]
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'anchors_{seed}.npy');np.testing.assert_array_equal(anchor,np.load(SOURCE/f'anchors_{seed}.npy'));assert len(anchor)==199248
        donor=np.load(OUTPUT/f'NN_donor_ids_{seed}.npy');fallback=np.load(OUTPUT/f'NN_fallback_{seed}.npy');a=lookup.get_indexer(anchor);d=lookup.get_indexer(donor)
        assert (a>=0).all() and (d>=0).all();assert not diag[d[~fallback]].any()
        assert (donor[~fallback]!=anchor[~fallback]).all() and (episodes[d[~fallback]]!=episodes[a[~fallback]]).all()
        np.testing.assert_array_equal(category[d],category[a]);np.testing.assert_array_equal(study.last_high[d],study.last_high[a])
        nn_label=np.load(OUTPUT/f'NN_LABEL_synthetic_y_{seed}.npy');np.testing.assert_array_equal(nn_label,study.labels[donor])
        moved,raw=transfer_hour(nn_label,study.last[d],study.last[a],category[a]);moved[fallback]=study.labels[anchor[fallback]];raw[fallback]=moved[fallback]
        np.testing.assert_array_equal(moved,np.load(OUTPUT/f'NN_HOUR_synthetic_y_{seed}.npy'));np.testing.assert_array_equal(raw,np.load(OUTPUT/f'NN_HOUR_raw_y_{seed}.npy'))
        np.testing.assert_array_equal(moved>150,category[a]%2==1);assert (moved>75).all()
        checks_labels.append(dict(seed=seed,kind='NN',rows=len(anchor),fallback=int(fallback.sum()),projected=int((moved!=raw).sum()),same_episode_excluded=True))
        for kind in ['HCOV','RCOV']:
            info=json.loads((OUTPUT/f'{kind}_generator_{seed}.json').read_text());assert info['epochs']==60
            path=OUTPUT/f'{kind}_generator_{seed}.pt';assert fingerprint(path)==info['checkpoint_sha256']
            state=torch.load(path,map_location='cpu',weights_only=True);assert state['config']==study.config and state['kind']==kind
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=primary.RegionalGenerator(**study.config).cuda();assert initial_hash(model)==info['initial_sha256']==state['initial_sha256'];del model
            history=pd.read_csv(OUTPUT/f'{kind}_history_{seed}.csv');assert history.epoch.tolist()==list(range(1,61));assert np.isfinite(history[['D','G','day','own','regional']]).all().all()
            if kind=='HCOV':assert history.regional.eq(0).all()
            for diagnostic,suffix in [(False,'synthetic_y'),(True,'diagnostic_y')]:
                rep_anchor,label=study.generate(seed,kind,diagnostic);np.testing.assert_array_equal(label,np.load(OUTPUT/f'{kind}_{suffix}_{seed}.npy'))
                c=category[lookup.get_indexer(rep_anchor)];assert np.isfinite(label).all() and (label>75).all();np.testing.assert_array_equal(label>150,c%2==1)
            checks_labels.append(dict(seed=seed,kind=kind,rows=len(anchor),full_generation_exact=True,diagnostic_exact=True))
    # Diagnostic signal dependence, from TRAIN-held generator rows, never a future efficacy test.
    diagnostic=study.diagnostic.cpu().numpy();signal=torch.cat([study.own_context,study.region_context],1).cpu().numpy();valid=torch.cat([study.own_valid,study.region_valid],1).cpu().numpy()
    previous=study.previous.cpu().numpy()[diagnostic].astype('float64');real=study.labels[ids[diagnostic]].astype('float64');diagcat=category[diagnostic];cov=[]
    for seed in SEEDS:
        labels={'REAL':real,'GAN':np.load(SOURCE/f'GAN_diagnostic_y_{seed}.npy'),'HCOV':np.load(OUTPUT/f'HCOV_diagnostic_y_{seed}.npy'),'RCOV':np.load(OUTPUT/f'RCOV_diagnostic_y_{seed}.npy')}
        for kind,y in labels.items():
            delta=(y.astype('float64')-previous)/study.config['delta_scale']
            for c in range(4):
                for j,name in enumerate(['own_last_pm25','neighbor_last_pm25','neighbor_last_pm10','regional_difference']):
                    mask=(diagcat==c)&valid[diagnostic,j];x=signal[diagnostic,j][mask].astype('float64');r=delta[mask]
                    cov.append(dict(seed=seed,kind=kind,category=c,signal=name,n=int(mask.sum()),covariance=float(np.mean((r-r.mean())*(x-x.mean()))) if mask.any() else np.nan))
    pd.DataFrame(cov).to_csv(OUTPUT/'training_diagnostic_covariances.csv',index=False)
    del study.high_x;gc.collect();torch.cuda.empty_cache()
    selection=json.loads((OUTPUT/'selection.json').read_text());assert len(selection['choices'])==24 and selection['status']=='frozen_before_new_development_predictions'
    assert selection['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json');freeze=(OUTPUT/'selection.json').stat().st_mtime;choices={(c['method'],c['seed']):c for c in selection['choices']}
    sample=torch.cat([study.positions[s][:128] for s in study.positions]);x=study.inputs(sample);assert x.shape[2]==74 and torch.count_nonzero(x[:,:,12:38])==0 and torch.count_nonzero(x[:,:,50:62])==0
    frames={};records=[];replays=[];budget=[]
    for seed in SEEDS:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=MatchedForecast(study.raw.shape[1],74).cuda();init=initial_hash(model)
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choice=choices[(method,seed)];path=OUTPUT/f'{method}_{seed}.pt'
            assert info['initial_sha256']==init and info['all_real_rows']==1992472 and info['n_extra']==199248
            assert choice['checkpoint_sha256']==info['checkpoint_sha256']==fingerprint(path) and choice['validation']==info['validation']
            assert (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            state=torch.load(path,map_location='cuda',weights_only=True);assert state['input_features']==74 and state['no_meteorology'] and state['information']=='REGION' and state['method']==method
            assert state['epoch']==info['best_epoch']==choice['best_epoch'];history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');best=float('inf');epoch=0
            for r in history.itertuples(index=False):
                if r.selection_score<best-.001:best=r.selection_score;epoch=int(r.epoch)
            assert epoch==info['best_epoch'];budget.append(dict(kind=method,seed=seed,n_real=1992472,n_extra=199248,epochs_run=len(history),best_epoch=epoch,total_optimizer_steps=int(np.ceil(2191720/2048))*len(history),parameter_count=info['parameter_count']))
            model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test','development_2024']:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path).reset_index(drop=True);r=study.index.loc[study.index.split.eq(split)];np.testing.assert_array_equal(f.station,r.station);np.testing.assert_array_equal(f.target_date,r.target_date);np.testing.assert_array_equal(f.y,r.label_pm25)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5);m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9,atol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m));replays.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS scene {method} seed={seed}',flush=True)
        del model;torch.cuda.empty_cache()
    for method in METHODS:
        for split in ['validation','development_test','development_2024']:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f;f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    provenance=[]
    for method in REFERENCES:
        for seed in SEEDS+['ensemble']:
            for split in ['validation','development_test','development_2024']:
                path=SOURCE/f'{method}_{seed}_{split}.parquet';f=pd.read_parquet(path).reset_index(drop=True);aligned(frames[(METHODS[0],42,split)],f)
                frames[(method,seed,split)]=f;provenance.append(dict(path=str(path.relative_to(ROOT)),sha256=fingerprint(path)));records.append(dict(kind=method,seed=str(seed),split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False);pd.DataFrame(budget).to_csv(OUTPUT/'training_budget.csv',index=False)
    tables=analyse(OUTPUT,study,frames,REFERENCES+METHODS,['development_test','development_2024'],PAIRS,study.raw_hour)
    cuts={(c['method'],c['seed'],c['nominal_validation_FPR']):c['prediction_cut'] for c in selection['validation_alarm_cuts']}
    alarms=[]
    for method in METHODS:
        for seed in SEEDS+['ensemble']:
            f=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:assert calibration_cut(f.y,f.prediction,q)==cuts[(method,str(seed),q)]
            for split in ['development_test','development_2024']:
                f=frames[(method,seed,split)]
                for q in [.01,.02,.05]:alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,prediction_cut=cuts[(method,str(seed),q)],**operating(f.y,f.prediction,cuts[(method,str(seed),q)])))
    pd.DataFrame(alarms).to_csv(OUTPUT/'validation_cut_alarm_metrics.csv',index=False)
    evidence=[]
    for split in ['development_test','development_2024']:
        for a,b in PAIRS:
            for group,key in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
                ci=tables['paired_intervals'].loc[lambda f:f.split.eq(split)&f.comparison.eq(a+' - '+b)&f.group.eq(group)];effects=tables['per_seed_effects'].loc[lambda f:f.split.eq(split)&f.comparison.eq(a+' - '+b)];mid=ci.loc[ci.block_days.eq(14)].iloc[0]
                evidence.append(dict(split=split,comparison=a+' - '+b,group=group,delta_RMSE=mid.delta_RMSE,ci_low=mid.ci_low,ci_high=mid.ci_high,all_seeds_and_blocks_support_decrease=bool(ci.ci_high.lt(0).all() and effects[key].lt(0).all())))
    evidence=pd.DataFrame(evidence);evidence.to_csv(OUTPUT/'mechanism_evidence.csv',index=False)
    report='# 全国历史场景供体与可观测协方差生成对照\n\n新增24预测器、6组G/D，24模型72全量预测重载通过。所有74维REGION信息、初始化、1992472真实训练行和199248共享额外锚点相同。MSE/W2独立对照；只有标签或小时增量转移和生成统计约束变化，不生成独立历史、不使用气象或弱OOF筛选。\n\n'
    report+='NN_LABEL与NN_HOUR共享供体：类别/原点末次状态组最多4096训练代表中最近最多32，排除自身、同过程代理、诊断供体；未来类别仅在训练增强用。不是全池精确最近邻，供体不强制早于锚点日期，但双方均来自2015—2021训练期，不能称在线过去供体或OOF。NN_HOUR将供体目标−末次小时增量转移到接收末次小时，只对合成标签作类别支撑投影。无供体回退和投影率完整记录；真实峰值未裁剪。\n\n'
    report+='HCOV在原GAN日均约束上加入末次小时协方差；RCOV保留该项并另加区域三信号协方差，每项权重0.1。区域缺失值不进约束，每类别字段≥8才计算。区域差值来自末值/日均中位数，可能对应不同邻站集合，不是严格同站变化或风向物理输送。生成诊断仅训练期2048行，不代表未来预测效果。\n\n'
    report+='全部24新验证检查点/告警切点先冻结后计算两个开发时期。2023全年度/2024-01-01至10-26此前已查看，不是独立确认；2025浓度/预测误差未用。逐项95%区间未多重校正。不同早停轮数的实际步数另列，保留全部负结果。\n\n'
    report+='供体转移诊断：\n\n'+pd.read_csv(OUTPUT/'nearest_transfer_diagnostics.csv').to_markdown(index=False)
    for split in ['development_test','development_2024']:report+=report_tables(metrics,tables,split)
    report+='\n\n核验：全部近邻/供体/投影数组完整重放，独立CPU100点排序核对，六组G全量生成与诊断重放，训练统计/同过程排除/未来类别支撑和72完整预测重载通过。参考预测来自已核验只读源，逐文件指纹记录。源3401日提取质量沿用前驱信息，不重复解析；资格仍为历史气象匹配队列，不能称全部2030站或未见站泛化。\n\n'
    report+='[McGan2017](https://proceedings.mlr.press/v70/mroueh17a.html)已有均值/协方差匹配，本组合不保证算法原创；不是McGan、COT-GAN或CRDA完整复现，没有这些论文的直接性能比较。只有稳定超过强场景供体、完成信息/约束消融及新时期确认，才支持有限生成贡献。无物理PDE/DI/RI或概率区间保证。\n'
    (OUTPUT/'全国场景供体与协方差生成报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,independent_CPU_neighbors=100,nearest_arrays_replayed=True,label_replays=checks_labels,
        full_prediction_reload=replays,reused_reference_predictions=provenance,no_meteorology=True,same_input_and_initialization=True,
        verifier_sha256=fingerprint(__file__),report_common_sha256=fingerprint(ROOT/'src/night_report_common.py')))
    print(metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation'),['kind','split','RMSE','RMSE_high']].to_string(index=False),flush=True)


if __name__=='__main__':main()
