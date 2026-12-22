"""Replay generated targets, verify identical historical inputs, and audit forecast utility."""
import json
import gc
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from national_conditional_increment import OUTPUT, OLD, INVENTORY, AP, KINDS, EPOCHS, IncrementStudy
from national_event_composition import CLASSES
from national_gan import ROOT, DATA, BASE, SEEDS, fingerprint, write_json
from national_train import score
from national_matched_train import MatchedForecast
from audit_pollution_events import stages, metric
from report_national_comparison import aligned, ensemble, paired_blocks


def distribution_rows(kind,seed,label,previous,category,scope):
    rows=[]
    for c,name in enumerate(CLASSES):
        mask=category==c;y=np.asarray(label[mask],dtype='float64');p=np.asarray(previous[mask],dtype='float64');delta=y-p
        rows.append(dict(kind=kind,seed=seed,scope=scope,category=name,n=len(y),
            label_mean=float(y.mean()),label_std=float(y.std()),label_q99=float(np.quantile(y,.99)),label_max=float(y.max()),
            increment_mean=float(delta.mean()),increment_std=float(delta.std()),
            increment_q01=float(np.quantile(delta,.01)),increment_q50=float(np.quantile(delta,.5)),
            increment_q95=float(np.quantile(delta,.95)),increment_q99=float(np.quantile(delta,.99)),
            label_previous_corr=float(np.corrcoef(y,p)[0,1])))
    return rows


def c2st(descriptors,category,real,fake,previous,delta_scale,groups):
    onehot=np.eye(4)[category]
    def features(y):return np.column_stack([descriptors,onehot,np.log1p(y),(y-previous)/delta_scale])
    x=np.concatenate([features(real),features(fake)])
    y=np.r_[np.ones(len(real)),np.zeros(len(real))]
    g=np.r_[groups,groups]
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=2026).split(x,y,g))
    assert not np.intersect1d(g[train],g[test]).size
    classifier=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=2026))
    classifier.fit(x[train],y[train])
    return dict(AUC=float(roc_auc_score(y[test],classifier.predict_proba(x[test])[:,1])),
        diagnostic_pairs=len(real),test_pairs=len(np.unique(g[test])),split='paired anchor-group split; not independent episodes')


def main():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['status']=='complete'
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf-8'))
    for p,digest in lock['source_hashes'].items():assert fingerprint(ROOT/p)==digest
    assert fingerprint(INVENTORY)==lock['inventory_sha256'] and fingerprint(AP)==lock['ap_sha256']
    for name,key in [('cohort.parquet','cohort_sha256'),('preprocessor_air.npz','air_stats_sha256'),('preprocessor_weather.npz','met_stats_sha256')]:
        assert fingerprint(BASE/name)==lock[key]
    data_config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    for name in ['pollutant_daily.npy','weather_daily_provisional.npy','station_to_weather_grid.npy','tensor_dates.parquet','tensor_stations.csv']:
        assert fingerprint(DATA/name)==data_config['data_sha256'][name]
    provenance=json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf-8'))
    for r in provenance:
        assert fingerprint(ROOT/r['source'])==r['sha256'] and fingerprint(OUTPUT/r['filename'])==r['sha256']
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))
    assert selection['status']=='frozen_before_new_development_predictions'
    choices={(x['kind'],x['seed']):x for x in selection['choices']}
    study=IncrementStudy(OUTPUT);study.prepare_increment()
    pool=study.high_ids.cpu().numpy();category_all=study.category.cpu().numpy()
    diag=study.diagnostic.cpu().numpy();diag_ids=pool[diag]
    diag_category=category_all[diag];diag_previous=study.previous[study.diagnostic].cpu().numpy()
    descriptors=study.descriptors(study.high_ids[study.diagnostic]).cpu().numpy()
    assert study.index.iloc[diag_ids].split.eq('train').all()
    distributions=[];generator_checks=[];classifier_rows=[];input_checks=[];cell_rows=[]
    synthetic={}
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'anchors_{seed}.npy')
        np.testing.assert_array_equal(anchor,np.load(OLD/f'anchors_{seed}.npy'))
        positions=pd.Index(pool).get_indexer(anchor);assert (positions>=0).all()
        cats=category_all[positions];previous=study.previous[torch.tensor(positions,device='cuda')].cpu().numpy()
        real=study.labels[anchor]
        assert ((cats<2)==(previous<=75)).all()
        for ids in np.array_split(np.arange(len(anchor)),50):
            a=torch.tensor(anchor[ids],device='cuda');p=torch.tensor(positions[ids],device='cuda')
            # Complete normalized histories and missing masks match bit for bit.
            assert torch.equal(study.inputs(a),study.high_x[p])
            np.testing.assert_array_equal(study.base[a].cpu().numpy(),previous[ids]/study.scale)
        input_checks.append(dict(seed=seed,n=len(anchor),real_history_exact=True,station_season_and_base_shared=True))
        distributions.extend(distribution_rows('REAL',seed,real,previous,cats,'anchors'))
        distributions.extend(distribution_rows('REAL',seed,study.labels[diag_ids],diag_previous,diag_category,'diagnostic'))
        for kind in KINDS:
            info=json.loads((OUTPUT/f'{kind}_generator_{seed}.json').read_text(encoding='utf-8'))
            assert info['status']=='complete' and info['epochs']==EPOCHS
            checkpoint=OUTPUT/f'{kind}_generator_{seed}.pt'
            assert fingerprint(checkpoint)==info['checkpoint_sha256']
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert state['config']==study.increment_config and state['seed']==seed and state['kind']==kind
            generated=json.loads((OUTPUT/f'{kind}_synthetic_{seed}.json').read_text(encoding='utf-8'))
            for filename,key in [(f'{kind}_synthetic_y_{seed}.npy','synthetic_y_sha256'),
                (f'{kind}_synthetic_delta_{seed}.npy','synthetic_delta_sha256'),(f'{kind}_diagnostic_y_{seed}.npy','diagnostic_y_sha256')]:
                assert fingerprint(OUTPUT/filename)==generated[key]
            replay_anchor,replay,replay_delta=study.generation(seed,kind)
            np.testing.assert_array_equal(replay_anchor,anchor)
            label=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy');delta=np.load(OUTPUT/f'{kind}_synthetic_delta_{seed}.npy')
            np.testing.assert_allclose(label,replay,rtol=1e-6,atol=1e-5)
            np.testing.assert_allclose(delta,replay_delta,rtol=1e-6,atol=1e-5)
            np.testing.assert_array_equal(delta,label-previous)
            assert np.isfinite(label).all() and (label>75).all()
            np.testing.assert_array_equal(label>150,cats%2==1)
            np.testing.assert_array_equal(stages(label,previous),np.where(cats<2,'onset','persistent_high'))
            _,diag_replay,_=study.generation(seed,kind,True)
            diag_label=np.load(OUTPUT/f'{kind}_diagnostic_y_{seed}.npy')
            np.testing.assert_allclose(diag_label,diag_replay,rtol=1e-6,atol=1e-5)
            synthetic[(kind,seed)]=label
            cluster=study.cluster[torch.tensor(positions,device='cuda')].cpu().numpy()
            cell=pd.DataFrame(dict(category=cats,cluster=cluster,real_delta=real.astype('float64')-previous,
                fake_delta=label.astype('float64')-previous))
            grouped=cell.groupby(['category','cluster']).agg(n=('real_delta','size'),
                real_increment_mean=('real_delta','mean'),fake_increment_mean=('fake_delta','mean'),
                real_increment_std=('real_delta','std'),fake_increment_std=('fake_delta','std')).reset_index()
            grouped['mean_bias']=grouped.fake_increment_mean-grouped.real_increment_mean
            for r in grouped.to_dict('records'):cell_rows.append(dict(kind=kind,seed=seed,**r))
            distributions.extend(distribution_rows(kind,seed,label,previous,cats,'anchors'))
            distributions.extend(distribution_rows(kind,seed,diag_label,diag_previous,diag_category,'diagnostic'))
            classifier_rows.append(dict(kind=kind,seed=seed,**c2st(descriptors,diag_category,study.labels[diag_ids],diag_label,
                diag_previous,study.increment_config['delta_scale'],diag_ids)))
            generator_checks.append(dict(kind=kind,seed=seed,n=len(label),max_replay_difference=float(np.max(abs(label-replay))),
                diagnostic_max_replay_difference=float(np.max(abs(diag_label-diag_replay))),exact_class_support=True))
            print(f'PASS generator {kind} seed={seed}: replay, support, fixed history',flush=True)
    distribution=pd.DataFrame(distributions);distribution.to_csv(OUTPUT/'generation_class_statistics.csv',index=False)
    classifiers=pd.DataFrame(classifier_rows);classifiers.to_csv(OUTPUT/'generation_diagnostic_auc.csv',index=False)
    cells=pd.DataFrame(cell_rows);cells.to_csv(OUTPUT/'generation_category_cluster_statistics.csv',index=False)
    cell_summary=[]
    for (kind,seed),f in cells.loc[cells.n.ge(50)].groupby(['kind','seed']):
        cell_summary.append(dict(kind=kind,seed=seed,cells_with_at_least50_rows=len(f),anchor_rows=int(f.n.sum()),
            weighted_cell_absolute_mean_bias=float(np.average(abs(f.mean_bias),weights=f.n)),
            macro_cell_absolute_mean_bias=float(abs(f.mean_bias).mean())))
    cell_summary=pd.DataFrame(cell_summary);cell_summary.to_csv(OUTPUT/'generation_conditional_cell_summary.csv',index=False)
    baseline_metrics=pd.read_csv(BASE/'metrics.csv');frames={};metric_rows=[];forecast_checks=[]
    for kind in ['ROS']+KINDS:
        for seed in SEEDS:
            info=json.loads((OUTPUT/f'{kind}_10_{seed}.json').read_text(encoding='utf-8'))
            assert info['status']=='complete' and fingerprint(OUTPUT/f'{kind}_10_{seed}.pt')==info['checkpoint_sha256']
            state=torch.load(OUTPUT/f'{kind}_10_{seed}.pt',map_location='cuda',weights_only=True)
            assert state['kind']==kind and state['ratio']==.10 and state['seed']==seed
            model=MatchedForecast(state['stations'],38).cuda();model.load_state_dict(state['state_dict'])
            for split in ['validation','development_test']:
                f=pd.read_parquet(OUTPUT/f'{kind}_10_{seed}_{split}.parquet').reset_index(drop=True)
                baseline=pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True);aligned(f,baseline)
                p=study.predict(model,split);np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5)
                if split=='validation':
                    for key,value in score(f.y,f.prediction).items():np.testing.assert_allclose(value,info['validation'][key],rtol=1e-9,atol=1e-9)
                    base_score=float(baseline_metrics.loc[baseline_metrics.method.eq('air_met_LSTM')&baseline_metrics.seed.eq(seed)
                        &baseline_metrics.split.eq(split),'selection_score'].iloc[0])
                    expected=.10 if info['validation']['selection_score']<base_score else 0.
                    assert choices[(kind,seed)]['ratio']==expected
                source=OUTPUT/f'{kind}_10_{seed}_{split}.parquet' if choices[(kind,seed)]['ratio'] else BASE/f'air_met_LSTM_{seed}_{split}.parquet'
                selected=OUTPUT/f'{kind}_selected_{seed}_{split}.parquet'
                assert fingerprint(selected)==fingerprint(source)
                for variant,frame in [('fixed10',f),('selected',pd.read_parquet(selected).reset_index(drop=True))]:
                    frames[(kind,variant,seed,split)]=frame
                    metric_rows.append(dict(kind=kind,variant=variant,seed=str(seed),split=split,**score(frame.y,frame.prediction)))
                forecast_checks.append(dict(kind=kind,seed=seed,split=split,n=len(f),max_prediction_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            del model;torch.cuda.empty_cache();print(f'PASS forecast {kind} seed={seed}',flush=True)
    for kind in ['ROS']+KINDS:
        for variant in ['fixed10','selected']:
            for split in ['validation','development_test']:
                f=ensemble([frames[(kind,variant,seed,split)] for seed in SEEDS])
                frames[(kind,variant,'ensemble',split)]=f;f.to_parquet(OUTPUT/f'{kind}_{variant}_ensemble_{split}.parquet',index=False)
                metric_rows.append(dict(kind=kind,variant=variant,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(metric_rows);metrics.to_csv(OUTPUT/'metrics.csv',index=False)
    meanstd=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','variant','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    meanstd.columns=['_'.join(c) for c in meanstd.columns];meanstd.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    comparisons=[];seed_effects=[]
    for a,b in [('CGAN_BASE','ROS'),('CGAN_DELTA','CGAN_BASE'),('CGAN_DELTA','ROS')]:
        for variant in ['fixed10','selected']:
            for r in paired_blocks(frames[(a,variant,'ensemble','development_test')],frames[(b,variant,'ensemble','development_test')]):
                comparisons.append(dict(comparison=a+' - '+b,variant=variant,**r))
        for seed in SEEDS:
            am=score(frames[(a,'fixed10',seed,'development_test')].y,frames[(a,'fixed10',seed,'development_test')].prediction)
            bm=score(frames[(b,'fixed10',seed,'development_test')].y,frames[(b,'fixed10',seed,'development_test')].prediction)
            seed_effects.append(dict(comparison=a+' - '+b,seed=seed,delta_RMSE=am['RMSE']-bm['RMSE'],delta_RMSE_high=am['RMSE_high']-bm['RMSE_high']))
    intervals=pd.DataFrame(comparisons);intervals.to_csv(OUTPUT/'paired_intervals.csv',index=False)
    pd.DataFrame(seed_effects).to_csv(OUTPUT/'per_seed_effects.csv',index=False)
    evaluation=study.index.loc[study.index.split.eq('development_test')].reset_index(drop=True)
    y=evaluation.label_pm25.to_numpy();previous=study.raw[evaluation.target_date_index.to_numpy()-1,evaluation.station_index.to_numpy(),0]
    stage=stages(y,previous);jump=json.loads((ROOT/'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    masks={g:stage==g for g in ['onset','persistent_high','ordinary','recovery']}
    masks.update(onset_above150=(stage=='onset')&(y>150),persistent_above150=(stage=='persistent_high')&(y>150),
        all_above150=y>150,rapid_rise_high=(y>75)&(y-previous>jump))
    stages_table=[];macro=[];reference=[]
    for kind in ['ROS']+KINDS:
        f=frames[(kind,'fixed10','ensemble','development_test')]
        for group,mask in masks.items():stages_table.append(dict(kind=kind,group=group,**metric(y[mask],f.prediction.to_numpy()[mask])))
        e=f.prediction.to_numpy(dtype='float64')-y
        df=pd.DataFrame(dict(station=f.station,square=e**2,absolute=abs(e),high=y>75))
        allstations=df.groupby('station')[['square','absolute']].mean();highstations=df.loc[df.high].groupby('station').square.mean()
        macro.append(dict(kind=kind,stations=len(allstations),stations_with_high=len(highstations),mean_station_RMSE=float(np.sqrt(allstations.square).mean()),
            mean_station_MAE=float(allstations.absolute.mean()),mean_high_station_RMSE=float(np.sqrt(highstations).mean())))
    for name,path in {
        'Ordinary':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_development_test_ensemble.parquet',
        'Fixed_weighted':ROOT/'results/national_comparison_v1/matched_air_met_LSTM_weighted_development_test_ensemble.parquet',
        'LDS':ROOT/'results/national_lds_v1/LDS_ensemble_development_test.parquet',
        'Sequence_GAN_v2':ROOT/'results/national_gan_v2/GAN_selected_ensemble_development_test.parquet'}.items():
        f=pd.read_parquet(path);aligned(f,frames[('ROS','fixed10','ensemble','development_test')]);reference.append(dict(kind=name,**score(f.y,f.prediction)))
    stages_table=pd.DataFrame(stages_table);stages_table.to_csv(OUTPUT/'stage_metrics.csv',index=False)
    macro=pd.DataFrame(macro);macro.to_csv(OUTPUT/'station_macro_metrics.csv',index=False)
    references=pd.DataFrame(reference);references.to_csv(OUTPUT/'reference_metrics.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for j,seed in enumerate(SEEDS):
        for kind in KINDS:
            h=pd.read_csv(OUTPUT/f'{kind}_history_{seed}.csv')
            axes[0,j].plot(h.epoch,h.D,label=kind);axes[1,j].plot(h.epoch,h.G,label=kind)
        axes[0,j].set_title(f'seed {seed}');axes[0,j].set_ylabel('D loss');axes[1,j].set_ylabel('G loss');axes[1,j].set_xlabel('Epoch')
        for ax in axes[:,j]:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUTPUT/'generator_training_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(14,4))
    for c,name in enumerate(CLASSES):
        for kind,color in [('REAL','black'),('CGAN_BASE','tab:blue'),('CGAN_DELTA','tab:orange')]:
            if kind=='REAL':values=study.labels[np.load(OUTPUT/'anchors_42.npy')]
            else:values=synthetic[(kind,42)]
            anchor=np.load(OUTPUT/'anchors_42.npy');pos=pd.Index(pool).get_indexer(anchor);mask=category_all[pos]==c
            previous=study.previous[torch.tensor(pos,device='cuda')].cpu().numpy()
            sorted_delta=np.sort(values[mask].astype('float64')-previous[mask])
            # Display full signed tail with a symlog axis; do not remove outliers.
            axes[c].plot(sorted_delta,np.linspace(0,1,len(sorted_delta)),label=kind,color=color)
        axes[c].set_xscale('symlog',linthresh=10);axes[c].set_title(name,fontsize=10);axes[c].set_xlabel('Increment');axes[c].grid(alpha=.2)
    axes[0].set_ylabel('Empirical CDF');axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUTPUT/'increment_class_cdf_seed42.png',dpi=180);plt.close(fig)
    summary=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('development_test')]
    main_intervals=intervals.loc[intervals.variant.eq('fixed10')&intervals.block_days.eq(14)]
    report='# 全国固定历史条件增量GAN实验\n\n'
    report+='新增6个条件生成器（每个60轮）、6个预测器，复用3个相同锚点的过程真实重复预测器。生成/真实组的七日历史、气象、站点、季节、前日基准与四类配额完全相同，仅新增目标不同。CGAN_BASE为条件对抗生成，CGAN_DELTA再加类内增量统计项；OOF筛选未使用。本参数化与条件目标生成代数等价，不把命名或统计项本身当作首创，也不生成新的完整历史过程。\n\n'
    report+='三种子2023开发集集成：\n\n'+summary[['kind','variant','n','n_high','RMSE','RMSE_high','MAE','bias_high']].round(4).to_markdown(index=False)
    report+='\n\n14日块配对区间（固定10%，负值为左组更低）：\n\n'+main_intervals.round(4).to_markdown(index=False)
    report+='\n\n三个种子的差值：\n\n'+pd.DataFrame(seed_effects).round(4).to_markdown(index=False)
    report+='\n\n每站点等权宏平均：\n\n'+macro.round(4).to_markdown(index=False)
    report+='\n\n背景参考（与旧序列GAN的候选池和历史生成机制不同，不作为单项因果对照）：\n\n'+references.round(4).to_markdown(index=False)
    report+='\n\n起涨与极值诊断：\n\n'+stages_table.loc[stages_table.group.isin(['onset_above150','all_above150','rapid_rise_high'])].round(4).to_markdown(index=False)
    report+='\n\n2022验证选择：\n\n'+pd.DataFrame(selection['choices']).round(4).to_markdown(index=False)
    report+='\n\n生成窗口诊断AUC：\n\n'+classifiers.round(4).to_markdown(index=False)
    report+='\n\n按类别×历史AP簇的增量均值偏差（只汇总≥50条锚点行的格子；行数含重复锚点，不是独立事件数）：\n\n'+cell_summary.round(4).to_markdown(index=False)
    report+='\n\nAUC用历史描述符、类别、log标签和标准化增量作逻辑回归识别，训练/测试按锚点成组划分，真/假同锚点不会分居两侧。2048个诊断窗口未直接训练G/D，但真实窗口重叠且下游预处理使用全部训练历史；因此不是独立事件留出，不与旧GAN不同配置AUC作直接数值比较。AUC接近0.5也不证明预测效用、物理一致性或创新成功。完整每类目标/增量统计在generation_class_statistics.csv。\n\n'
    report+='![种子42类内增量CDF](increment_class_cdf_seed42.png)\n\n'
    report+='所有新增2023预测在全部2022选择写盘后计算，但ROS及2023此前已参与开发，本次仍是开发性评估。全部真实训练数据参与，10%预算固定，不根据2023调整GAN系数或删除困难样本。日期块7/14/28日区间保留同日所有站点，逐项95%未作多重比较校正，不能替代未见时期/地区确认。气象来源时间/单位provisional，未加DI/RI/PDE。增量统计项的收益必须以CGAN_DELTA对CGAN_BASE的下游差值检验，不能由损失下降或分布图推断。\n\n'
    report+='6个生成器与完整生成/诊断池重放、3组真实历史张量核验、18组全量预测重载、18个复用文件指纹及验证选择均通过。统计与模型种子均完整保留，详情见verification.json。\n'
    (OUTPUT/'全国条件增量GAN实验报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,reuse_files_checked=len(provenance),
        generator_replay=generator_checks,history_input_checks=input_checks,forecast_reload=forecast_checks,
        metric_rows=len(metrics),verifier_sha256=fingerprint(__file__)))
    print(summary[['kind','variant','RMSE','RMSE_high']].to_string(index=False));print(main_intervals.to_string(index=False))


if __name__=='__main__':main()
