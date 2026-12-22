"""Past-only LAST teacher that never loads numeric meteorology."""
import gc
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from national_gan import ROOT,DATA,BASE,normalize,fingerprint,write_json,stamp
from national_train import fit_transform,gather,score
from national_matched_train import MatchedForecast
from night_oof_last import OUTPUT as SOURCE,EXT,YEARS

OUTPUT=ROOT/'results/pure_monitor_oof_v1'


def log(message):
    line=stamp()+' '+message;print(line,flush=True)
    with (OUTPUT/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')


class PureFold:
    def __init__(self,year,fit_stats=False):
        self.directory=OUTPUT/f'fold_{year}';self.index=pd.read_parquet(self.directory/'cohort.parquet');end=int(self.index.target_date_index.max())+1
        self.raw=np.load(DATA/'pollutant_daily.npy',mmap_mode='r')[:end];hour=np.load(EXT/'hour_features.npy',mmap_mode='r')[:end]
        train=self.index.loc[self.index.split.eq('fit')];assert train.target_date.max()<self.index.loc[self.index.split.eq('oof'),'target_date'].min()-pd.Timedelta(days=7)
        if fit_stats:
            air,a=fit_transform(self.raw,train);h,hstats=fit_transform(hour,train);self.scale=float(train.label_pm25.std(ddof=0));a=dict(**a,target_scale=self.scale)
            for name,stats in [('air',a),('hour',hstats)]:
                path=self.directory/f'preprocessor_{name}.npz'
                if path.exists():
                    old=np.load(path)
                    for k,v in stats.items():np.testing.assert_array_equal(v,old[k])
                else:np.savez(path,**stats)
        else:
            a=np.load(self.directory/'preprocessor_air.npz');self.scale=float(a['target_scale']);air=normalize(self.raw,a);h=normalize(hour,np.load(self.directory/'preprocessor_hour.npz'))
        self.air=torch.from_numpy(air).cuda();self.hour=torch.from_numpy(h).cuda();del air,h;gc.collect()
        self.mask=torch.zeros(12,device='cuda');self.mask[[0,4,6,10]]=1
        self.days=torch.tensor(self.index.target_date_index.to_numpy(),device='cuda');self.stations=torch.tensor(self.index.station_index.to_numpy(),device='cuda')
        origin=pd.DatetimeIndex(self.index.target_date)-pd.Timedelta(days=1)
        self.season=torch.tensor(np.stack([np.sin(2*np.pi*origin.dayofyear/365.25),np.cos(2*np.pi*origin.dayofyear/365.25)],1),dtype=torch.float32,device='cuda')
        self.labels=self.index.label_pm25.to_numpy(dtype='float32');self.y=torch.tensor(self.labels/self.scale,device='cuda')
        self.base=torch.tensor(self.raw[self.index.target_date_index.to_numpy()-1,self.index.station_index.to_numpy(),0]/self.scale,device='cuda')
        self.positions={s:torch.tensor(np.flatnonzero(self.index.split.eq(s)),device='cuda') for s in ['fit','oof']}

    def inputs(self,ids):
        return torch.cat([gather(self.air,self.days[ids],self.stations[ids]),torch.zeros(len(ids),7,26,device='cuda'),
            gather(self.hour,self.days[ids],self.stations[ids])*self.mask],2)

    def predict(self,model):
        model.eval();parts=[]
        with torch.inference_mode():
            for ids in self.positions['oof'].split(2048):parts.append((model(self.inputs(ids),self.stations[ids],self.season[ids],self.base[ids])*self.scale).clamp_min(0).cpu().numpy())
        return np.concatenate(parts)


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);assert json.loads((SOURCE/'verification.json').read_text())['status']=='passed'
    sources=['src/pure_monitor_oof.py','PURE_MONITOR_OOF_PROTOCOL.md','src/national_train.py','src/national_matched_train.py']
    files=[SOURCE/'verification.json',EXT/'hour_features.npy',DATA/'pollutant_daily.npy',BASE/'cohort.parquet']+[SOURCE/f'fold_{y}/cohort.parquet' for y in YEARS]
    lock=dict(years=YEARS,seed=42,epochs=10,numeric_meteorology=False,sources={p:fingerprint(ROOT/p) for p in sources},inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in files})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text())==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    for year in YEARS:
        d=OUTPUT/f'fold_{year}';d.mkdir(exist_ok=True);s=SOURCE/f'fold_{year}/cohort.parquet';dest=d/'cohort.parquet'
        if dest.exists():assert fingerprint(dest)==fingerprint(s)
        else:shutil.copy2(s,dest)


def fit(year):
    d=OUTPUT/f'fold_{year}';marker=d/'MSE_completion.json'
    if marker.exists():assert json.loads(marker.read_text())['status']=='complete';return
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    study=PureFold(year,True);model=MatchedForecast(study.raw.shape[1],50).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    hist=[]
    for epoch in range(1,11):
        tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(42*100000+epoch)
        ids=study.positions['fit'][torch.randperm(len(study.positions['fit']),device='cuda',generator=rng)];num=torch.zeros((),device='cuda');n=0
        for batch in ids.split(2048):
            optimizer.zero_grad(set_to_none=True);prediction=model(study.inputs(batch),study.stations[batch],study.season[batch],study.base[batch]);loss=(prediction-study.y[batch]).square().mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=loss.detach()*len(batch);n+=len(batch)
        hist.append(dict(epoch=epoch,fit_loss=float(num/n),seconds=time.perf_counter()-tick));pd.DataFrame(hist).to_csv(d/'MSE_history.csv',index=False)
        log(f'PURE OOF year={year} epoch={epoch}/10 seconds={hist[-1]["seconds"]:.1f}, no outer selection')
    path=d/'MSE_model.pt';torch.save(dict(state_dict=model.state_dict(),stations=study.raw.shape[1],input_features=50,year=year,epoch=10,seed=42,no_meteorology=True),path)
    f=study.index.loc[study.index.split.eq('oof'),['station','station_index','target_date','target_date_index','label_pm25']].rename(columns={'label_pm25':'y'}).reset_index(drop=True)
    f['prediction']=study.predict(model);f['underprediction']=f.y-f.prediction;f.to_parquet(d/'MSE_predictions.parquet',index=False)
    write_json(marker,dict(status='complete',checkpoint_sha256=fingerprint(path),year=year,epochs=10,metrics=score(f.y,f.prediction)))
    del study,model,optimizer;gc.collect();torch.cuda.empty_cache()


def verify():
    lock=json.loads((OUTPUT/'protocol_lock.json').read_text())
    for p,h in {**lock['sources'],**lock['inputs']}.items():assert fingerprint(ROOT/p)==h
    checks=[];past=[];parts=[];records=[]
    for year in YEARS:
        s=PureFold(year,True);d=s.directory;outer=s.index.loc[s.index.split.eq('oof')];train=s.index.loc[s.index.split.eq('fit')]
        assert fingerprint(d/'cohort.parquet')==fingerprint(SOURCE/f'fold_{year}/cohort.parquet')
        past.append(dict(year=year,fit_last_date=str(train.target_date.max()),outer_first_date=str(outer.target_date.min()),inherited_verified_past_eligibility=True))
        ids=torch.cat([s.positions['fit'][:256],s.positions['oof'][:256]]);x=s.inputs(ids);assert x.shape[2]==50 and torch.count_nonzero(x[:,:,12:38])==0
        assert torch.count_nonzero(x[:,:,[38+i for i in range(12) if i not in [0,4,6,10]]])==0
        info=json.loads((d/'MSE_completion.json').read_text());assert fingerprint(d/'MSE_model.pt')==info['checkpoint_sha256']
        state=torch.load(d/'MSE_model.pt',map_location='cuda',weights_only=True);assert state['no_meteorology'] and state['epoch']==10 and state['year']==year
        hist=pd.read_csv(d/'MSE_history.csv');assert hist.epoch.tolist()==list(range(1,11)) and 'selection_score' not in hist
        model=MatchedForecast(s.raw.shape[1],50).cuda();model.load_state_dict(state['state_dict']);p=s.predict(model)
        f=pd.read_parquet(d/'MSE_predictions.parquet');np.testing.assert_array_equal(f.station,outer.station);np.testing.assert_array_equal(f.target_date,outer.target_date);np.testing.assert_array_equal(f.y,outer.label_pm25)
        np.testing.assert_allclose(p,f.prediction,rtol=1e-6,atol=1e-5);m=score(f.y,f.prediction)
        for k,v in m.items():np.testing.assert_allclose(v,info['metrics'][k],rtol=1e-9,atol=1e-9)
        f['fold_year']=year;parts.append(f);records.append(dict(year=year,**m));checks.append(dict(year=year,n=len(f),max_difference=float(np.max(abs(p-f.prediction.to_numpy())))))
        del s,model;gc.collect();torch.cuda.empty_cache();log(f'PASS pure OOF full replay {year}')
    main=pd.read_parquet(BASE/'cohort.parquet');main=main.loc[main.split.eq('train')].copy();f=pd.concat(parts,ignore_index=True)
    assert not f.duplicated(['station','target_date']).any()
    merged=main.merge(f[['station','target_date','y','prediction','underprediction','fold_year']],on=['station','target_date'],how='left',validate='one_to_one')
    covered=merged.prediction.notna();np.testing.assert_array_equal(merged.loc[covered,'label_pm25'],merged.loc[covered,'y'])
    merged.to_parquet(OUTPUT/'MSE_main_train_support.parquet',index=False);pd.DataFrame(records).to_csv(OUTPUT/'fold_metrics.csv',index=False)
    cov=[]
    for label,mask in [('all',np.ones(len(main),bool)),('above75',main.label_pm25.to_numpy()>75),('above150',main.label_pm25.to_numpy()>150)]:
        cov.append(dict(group=label,total=int(mask.sum()),covered=int((mask&covered).sum()),fraction=float((mask&covered).sum()/mask.sum())))
    pd.DataFrame(cov).to_csv(OUTPUT/'coverage.csv',index=False)
    report='# 纯监测LAST过去滚动OOF支持\n\n重新拟合六个普通MSE模型，各固定10轮、seed42。只读空气和小时数值，气象26位置严格零；继承原已核验过去资格匹配队列，不是所有全国监测窗口。空气/小时统计和目标尺度逐折训练输入重算，无外折误差选择；没有邻站输入。\n\n'+pd.DataFrame(cov).round(4).to_markdown(index=False)
    report+='\n\n逐折训练期OOF结果（不是最终模型的开发/确认成绩）：\n\n'+pd.DataFrame(records).round(4).to_markdown(index=False)
    report+='\n\n六个完整外折预测重载及所有逐折统计核验通过。2015和早年不合格站点保持缺失，不能用训练内预测填补。仅一个教师种子、不声称跨种子稳定或预测区间保证；旧含气象OOF文件完整保留但不用于新纯监测支持筛选。\n'
    (OUTPUT/'纯监测OOF支持报告.md').write_text(report,encoding='utf-8')
    write_json(OUTPUT/'verification.json',dict(status='passed',source_locks_verified=True,no_numeric_meteorology=True,past_only_fold_checks=past,
        full_prediction_reload=checks,coverage=cov,support_sha256=fingerprint(OUTPUT/'MSE_main_train_support.parquet'),verifier_sha256=fingerprint(__file__)))


def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;prepare()
    for year in YEARS:fit(year)
    verify();write_json(OUTPUT/'completion.json',dict(status='complete',models=6,fold_years=YEARS,no_numeric_meteorology=True))
    log('PURE MONITOR OOF COMPLETE AND VERIFIED')


if __name__=='__main__':main()
