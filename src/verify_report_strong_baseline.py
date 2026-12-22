"""Independent compressed-cache model replay and matched baseline evidence."""
import ctypes
import importlib.metadata
import json
import platform
import sys
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from strong_baseline import ROOT,OUTPUT,CACHE,METHODS,NN_METHODS,TREE_METHODS,REFERENCES,SPLITS,SEEDS,PAIRS,FEATURES,DATA,OLD,BIN_PARAMS,FEATURE_NAMES,decode_tree,make_model,native_path
from national_gan import fingerprint,write_json,stamp
from national_train import score
from national_evening_train import initial_hash
from report_national_comparison import aligned,ensemble
from night_report_common import analyse,report_tables
from night_alarm_calibration import calibration_cut,operating


def replay_nn(model,split,scale):
    x=np.load(CACHE/f'{split}_x.npy',mmap_mode='r');parts=[];model.eval()
    with torch.inference_mode():
        for start in range(0,len(x),2048):
            v=x[start:start+2048];history=torch.from_numpy(decode_tree(v)).cuda()
            station=torch.tensor(v[:,199].astype('int64'),device='cuda')
            season=torch.tensor(v[:,196:198],device='cuda');base=torch.tensor(v[:,198],device='cuda')
            parts.append((model(history,station,season,base)*scale).clamp_min(0).cpu().numpy())
    return np.concatenate(parts)


def replay_tree(model,split,scale):
    x=np.load(CACHE/f'{split}_x.npy',mmap_mode='r');parts=[]
    for start in range(0,len(x),2048):
        v=x[start:start+2048];residual=model.predict(v,num_threads=8)
        # Distributive physical-unit form differs from the trainer's parenthesized form.
        parts.append(np.maximum(residual*scale+v[:,198].astype('float64')*scale,0))
    return np.concatenate(parts)


def main():
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:run()
    finally:awake(0x80000000)


def run():
    assert json.loads((OUTPUT/'completion.json').read_text(encoding='utf8'))['new_forecasters']==18
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text(encoding='utf8'))
    for p,h in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/p)==h,p
    for r in json.loads((OUTPUT/'reuse_provenance.json').read_text(encoding='utf8')):assert fingerprint(ROOT/r['source'])==r['sha256']
    meta=json.loads((CACHE/'completion.json').read_text(encoding='utf8'));scale=meta['scale']
    for p,h in meta['sha256'].items():assert fingerprint(CACHE/p)==h,p
    bins=json.loads((CACHE/'bins.json').read_text(encoding='utf8'))
    assert bins['fit_split']=='train' and bins['validation_bins_reference']=='train'
    for p,h in bins['sha256'].items():assert fingerprint(CACHE/p)==h
    assert json.loads((OUTPUT/'cache_verification.json').read_text(encoding='utf8'))['total_independent_windows']==100
    report_lock={p:fingerprint(ROOT/p) for p in ['src/verify_report_strong_baseline.py','src/night_alarm_calibration.py']}
    path=OUTPUT/'report_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf8'))==report_lock
    else:write_json(path,report_lock)
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    write_json(OUTPUT/'runtime.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
        packages={p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','pyarrow','scikit-learn','lightgbm','matplotlib']},
        gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    # Minimal read-only grouping context: no normalized tensors or predictor fitting.
    class Context:pass
    study=Context();study.index=pd.read_parquet(FEATURES/'cohort.parquet');study.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')
    selection=json.loads((OUTPUT/'selection.json').read_text(encoding='utf8'))
    assert selection['protocol_sha256']==fingerprint(OUTPUT/'protocol_lock.json')
    choices={(r['method'],r['seed']):r for r in selection['choices']};assert len(choices)==18
    freeze=(OUTPUT/'selection.json').stat().st_mtime;frames={};records=[];checks=[];budget=[]
    train_stations=set(study.index.loc[study.index.split.eq('train'),'station_index'].astype(int))
    data=lgb.Dataset(native_path(CACHE/'train.bin'),params=BIN_PARAMS);data.construct()
    np.testing.assert_array_equal(data.get_label(),np.load(CACHE/'train_residual.npy'))
    assert data.num_data()==1992472 and data.num_feature()==200
    del data
    for method in METHODS:
        for seed in SEEDS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf8'));choice=choices[(method,seed)]
            assert info['all_real_rows']==1992472 and info['n_extra']==0 and info['validation']==choice['validation']
            assert (OUTPUT/f'{method}_{seed}.json').stat().st_mtime<=freeze
            family=method.split('_')[0];suffix='.txt' if family=='LGBM' else '.pt'
            cp=OUTPUT/f'{method}_{seed}{suffix}';assert fingerprint(cp)==info['checkpoint_sha256']==choice['checkpoint_sha256']
            history=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');column='round' if family=='LGBM' else 'epoch'
            assert history[column].tolist()==list(range(1,len(history)+1));assert np.isfinite(history.selection_score).all()
            best=float('inf');best_step=0
            for row in history.to_dict('records'):
                if row['selection_score']<best-.001:best=row['selection_score'];best_step=int(row[column])
            assert best_step==choice['best_step']==info.get('best_epoch',info.get('best_round'))
            if family=='LGBM':
                assert len(history)==500 or (len(history)>=100 and len(history)-best_step>=75)
                model=lgb.Booster(model_file=native_path(cp))
                assert model.num_feature()==200 and model.feature_name()==FEATURE_NAMES
                assert model.num_trees()==info['tree_count']==best_step
                categories=model.dump_model()['feature_infos']['station_index']['values']
                assert len(categories)>1 and set(int(v) for v in categories if v>=0).issubset(train_stations)
                replay=lambda split:replay_tree(model,split,scale)
                params=info['parameters'];assert params['feature_fraction_seed']==seed and params['bagging_fraction']==1
                budget.append(dict(kind=method,seed=seed,steps_run=len(history),best_step=best_step,unit='boost_round',
                    inference_parameters=None,tree_count=info['tree_count'],leaf_count=info['leaf_count'],
                    n_real=1992472,n_extra=0,seconds=info['training_seconds'],sampled_peak_rss_bytes=info['sampled_peak_rss_bytes']))
            else:
                assert len(history)==30 or (len(history)>=10 and len(history)-best_step>=8)
                torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model=make_model(family,meta['stations']).cuda()
                assert initial_hash(model)==info['initial_sha256']
                partner=method.replace('_MSE','_W2') if method.endswith('_MSE') else method.replace('_W2','_MSE')
                assert json.loads((OUTPUT/f'{partner}_{seed}.json').read_text(encoding='utf8'))['initial_sha256']==info['initial_sha256']
                state=torch.load(cp,map_location='cuda',weights_only=True)
                assert state['information']=='REGION' and state['no_meteorology'] and state['input_features']==74 and state['epoch']==best_step
                model.load_state_dict(state['state_dict']);replay=lambda split:replay_nn(model,split,scale)
                budget.append(dict(kind=method,seed=seed,steps_run=len(history),best_step=best_step,unit='epoch',
                    optimizer_steps=int(np.ceil(1992472/2048))*len(history),inference_parameters=info['parameter_count'],
                    n_real=1992472,n_extra=0,seconds=info['training_seconds'],sampled_peak_rss_bytes=info['sampled_peak_rss_bytes'],
                    peak_gpu_bytes=info['peak_gpu_bytes']))
            for split in SPLITS[1:]:
                path=OUTPUT/f'{method}_{seed}_{split}.parquet'
                if split!='validation':assert path.stat().st_mtime>=freeze
                f=pd.read_parquet(path).reset_index(drop=True);rows=study.index.loc[study.index.split.eq(split)]
                assert f.station.tolist()==rows.station.tolist()
                np.testing.assert_array_equal(pd.to_datetime(f.target_date),pd.to_datetime(rows.target_date))
                np.testing.assert_array_equal(f.y,rows.label_pm25)
                p=replay(split)
                if family=='LGBM':np.testing.assert_allclose(p,f.prediction,rtol=1e-12,atol=1e-10)
                else:np.testing.assert_array_equal(p,f.prediction.to_numpy())
                m=score(f.y,f.prediction)
                if split=='validation':
                    for k,v in m.items():np.testing.assert_allclose(v,info['validation'][k],rtol=1e-9)
                frames[(method,seed,split)]=f;records.append(dict(kind=method,seed=str(seed),split=split,**m))
                checks.append(dict(kind=method,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
            print(f'PASS full independent cache replay {method} seed={seed}',flush=True)
            del model;torch.cuda.empty_cache()
    assert len(checks)==54
    all_methods=METHODS+list(REFERENCES)
    for method,(directory,original) in REFERENCES.items():
        for seed in SEEDS:
            for split in SPLITS[1:]:
                f=pd.read_parquet(directory/f'{original}_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(frames[('MLP_MSE',seed,split)],f);frames[(method,seed,split)]=f
                records.append(dict(kind=method,seed=str(seed),split=split,**score(f.y,f.prediction)))
    for method in all_methods:
        for split in SPLITS[1:]:
            f=ensemble([frames[(method,s,split)] for s in SEEDS]);frames[(method,'ensemble',split)]=f
            f.to_parquet(OUTPUT/f'{method}_ensemble_{split}.parquet',index=False)
            records.append(dict(kind=method,seed='ensemble',split=split,**score(f.y,f.prediction)))
    metrics=pd.DataFrame(records);metrics.to_csv(OUTPUT/'metrics.csv',index=False);pd.DataFrame(budget).to_csv(OUTPUT/'training_budget.csv',index=False)
    val=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.eq('validation')]
    assert val.sort_values('selection_score').iloc[0]['kind']==selection['validation_priority']
    stats=metrics.loc[metrics.seed.ne('ensemble')].groupby(['kind','split'])[['RMSE','RMSE_high','MAE']].agg(['mean','std'])
    stats.columns=['_'.join(c) for c in stats.columns];stats.reset_index().to_csv(OUTPUT/'seed_mean_std.csv',index=False)
    tables=analyse(OUTPUT,study,frames,all_methods,SPLITS[2:],PAIRS,np.load(OLD/'hour_features.npy',mmap_mode='r'))
    ci=tables['paired_intervals'];eff=tables['per_seed_effects'];decisions=[]
    for a,b in PAIRS:
        comparison=a+' - '+b
        for group,col in [('overall','delta_RMSE'),('high','delta_RMSE_high')]:
            p=ci.loc[ci.comparison.eq(comparison)&ci.group.eq(group)];e=eff.loc[eff.comparison.eq(comparison)]
            assert len(p)==len(e)==6
            result='decrease' if p.ci_high.lt(0).all() and e[col].lt(0).all() else ('increase' if p.ci_low.gt(0).all() and e[col].gt(0).all() else 'not_established')
            decisions.append(dict(comparison=comparison,group=group,stable_both_development_periods=result))
    decisions=pd.DataFrame(decisions);decisions.to_csv(OUTPUT/'cross_period_decisions.csv',index=False)
    alarms=[]
    for method in all_methods:
        for seed in SEEDS+['ensemble']:
            f=frames[(method,seed,'validation')]
            for q in [.01,.02,.05]:
                cut=calibration_cut(f.y,f.prediction,q)
                for split in SPLITS[1:]:
                    f=frames[(method,seed,split)]
                    alarms.append(dict(kind=method,seed=str(seed),split=split,nominal_validation_FPR=q,cut=cut,**operating(f.y,f.prediction,cut)))
    alarms=pd.DataFrame(alarms);alarms.to_csv(OUTPUT/'validation_budget_alarm_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    for ax,split,title in zip(axes,SPLITS[2:],['2023 viewed development','2024 Jan-Oct viewed development']):
        for i,method in enumerate(all_methods):
            r=metrics.loc[metrics.kind.eq(method)&metrics.seed.eq('ensemble')&metrics.split.eq(split)].iloc[0]
            ax.scatter(r.RMSE,r.RMSE_high,color=plt.get_cmap('tab10')(i),s=45,marker='^' if method.endswith('W2') else 'o',label=method)
        ax.set(xlabel='Overall RMSE (ug/m3)',ylabel='Target >75 RMSE (ug/m3)',title=title);ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('Matched pure-monitor backbone and weight controls');fig.tight_layout(rect=(0,.17,1,.95))
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'backbone_tradeoff.{extension}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True)
    for ax,method in zip(axes.flat,NN_METHODS):
        for i,seed in enumerate(SEEDS):
            h=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf8'))
            color=plt.get_cmap('tab10')(i);ax.plot(h.epoch,h.selection_score,color=color,label=str(seed))
            best=h.loc[h.epoch.eq(info['best_epoch'])].iloc[0];ax.scatter(best.epoch,best.selection_score,color=color,s=25)
        ax.set(title=method,xlabel='Epoch',ylabel='2022 selection score');ax.grid(alpha=.2)
    axes[0,0].legend(title='Seed',fontsize=8);fig.suptitle('2022 selection trajectories; dots mark frozen checkpoints');fig.tight_layout()
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'nn_validation_curves.{extension}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,method in zip(axes,TREE_METHODS):
        for i,seed in enumerate(SEEDS):
            h=pd.read_csv(OUTPUT/f'{method}_{seed}_history.csv');info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf8'))
            color=plt.get_cmap('tab10')(i);ax.plot(h['round'],h.selection_score,color=color,label=str(seed))
            best=h.loc[h['round'].eq(info['best_round'])].iloc[0];ax.scatter(best['round'],best.selection_score,color=color,s=25)
        ax.set(title=method,xlabel='Boosting round',ylabel='2022 selection score');ax.grid(alpha=.2);ax.legend(title='Seed',fontsize=8)
    fig.suptitle('TRAIN-only tree bins; checkpoints selected exclusively on 2022');fig.tight_layout()
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'tree_validation_curves.{extension}',dpi=220)
    plt.close(fig)
    text='# 全国同信息强预测器对照报告\n\n'
    text+='18个新预测器与6个同信息LSTM参考，54份新模型全量预测独立缓存重放通过。全部1,992,472真实TRAIN窗口、无增强。归一化、7日历史、有效信息与cohort相同；神经网络74维结构性零通道，树压缩为200列并独立重构100个窗口验证。站点类别与TRAIN-only bins复核通过。2025未用。\n\n'
    text+='训练前修正了两项实现问题：JSON列表/元组恢复比较、Windows LightGBM原生文件API的中文绝对路径；初始快照、差异和修订记录保留，没有改变模型配方或数据，没有正式预测器训练后调参。\n\n'
    text+='## 2022冻结选择\n\n'+val[['kind','RMSE','RMSE_high','selection_score']].round(4).to_markdown(index=False)
    text+='\n\n验证优先模型：'+selection['validation_priority']+'，这是2022选择，不是根据开发期排名。所有18个checkpoint与loss先冻结，才计算开发预测。\n\n'
    text+='![神经模型2022选择轨迹](nn_validation_curves.png)\n\n![树模型2022选择轨迹](tree_validation_curves.png)\n\n'
    text+='## 跨期方向\n\n'+decisions.to_markdown(index=False)
    text+='\n\n稳定方向要求两期集成7/14/28日块区间排除0且三seed两期的六个点估计同向；并非六次独立训练，也不包含重复训练的不确定性。14个预定比较未校正多重比较，结果仅开发证据。\n\n![骨干与权重折中](backbone_tradeoff.png)\n\n'
    text+='## 实际训练预算\n\n'+pd.DataFrame(budget).round(3).to_markdown(index=False)
    text+='\n\n模型容量和总计算量不同，未做各模型全面超参数搜索，不能解释为所有树/神经方法的最优比较。NN每epoch全部TRAIN一次，树全部TRAIN每round训练并随机选80%特征；十轮资源试测未看验证、模型已丢弃，不算正式候选。\n\n'
    text+='## 2022负例2%预算的次级告警诊断\n\n'
    text+='真实事件阈值仍为y>75，阈值仅用2022负例拟合，未来实际FPR可能漂移，不声称严格相同未来误报率或分布无关保证。\n\n'
    text+=alarms.loc[alarms.seed.eq('ensemble')&alarms.nominal_validation_FPR.eq(.02)].round(4).to_markdown(index=False)
    for split in SPLITS[2:]:text+=report_tables(metrics,tables,split)
    text+='\n\n## 解释边界\n\n'
    text+='标准MLP/TCN/LightGBM是强基线，不能当作架构创新。NeurIPS的[树模型表格基准](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html)不直接证明本站约200万跨年时序任务优劣。新的骨干即使改善，也尚未证明GAN在此骨干有额外贡献；需要独立下一协议，在同骨干内比较真实重复/最近供体/GAN，不能跨不同输入或容量归因。\n\n'
    text+='2023/2024都已经查看，2024只到10月26日；cohort仍有历史天气资格筛选，虽不输入天气数值，也不能宣称所有原始全国站点窗口。高峰不删除、不截断。2025原始浓度与误差继续保留给完整方案固定后的确认。\n\n'
    text+='[协议](../../STRONG_BASELINE_PROTOCOL.md)、[训练源码](../../src/strong_baseline.py)、[独立缓存核验](cache_verification.json)、[模型重放核验](verification.json)、[全部指标](metrics.csv)、[预算](training_budget.csv)、[运行环境](runtime.json)、[资源试测](resource_benchmark.json)、[训练前序列化修复](serialization_amendment.json)、[训练前原生路径修复](native_path_amendment.json)。复现：powershell -NoProfile -File run_strong_baseline.ps1，已完成拟合不会重训。\n'
    report=OUTPUT/'全国强预测器对照报告.md';report.write_text(text,encoding='utf8')
    write_json(OUTPUT/'verification.json',dict(status='passed',finished_at=stamp(),full_prediction_replays=checks,new_forecasters=18,
        source_input_and_reference_sha256_passed=True,independent_compressed_cache_replay=True,train_only_bins_passed=True,
        station_categorical_passed=True,no_numeric_meteorology=True,no_2025_access=True,selection_before_new_development=True,
        report_source_sha256=report_lock))
    write_json(OUTPUT/'report_completion.json',dict(status='complete',report=str(report.relative_to(ROOT)),sha256=fingerprint(report),
        metrics_sha256=fingerprint(OUTPUT/'metrics.csv'),report_source_sha256=fingerprint(ROOT/'src/verify_report_strong_baseline.py')))
    print('STRONG BASELINE VERIFICATION AND REPORT COMPLETE',flush=True)


if __name__=='__main__':main()
