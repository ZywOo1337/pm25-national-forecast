"""First national no-fit forecast references; no hyperparameter or test-based selection."""
import json
import hashlib
import numpy as np
import pandas as pd
from national_preprocess import ROOT,OUT

def score(y,p):
    high=y>75; error=p-y
    return {'n':len(y),'n_high':int(high.sum()),'RMSE':float(np.sqrt(np.mean(error**2))),'MAE':float(np.mean(abs(error))),
            'R2':float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
            'RMSE_high':float(np.sqrt(np.mean(error[high]**2))),'bias_high':float(error[high].mean())}

def main():
    output=ROOT/'results/national_baseline_v1'; output.mkdir(parents=True,exist_ok=False)
    tensor=np.load(OUT/'pollutant_daily.npy',mmap_mode='r')
    rows=[]
    for year in [2022,2023]:
        samples=pd.read_parquet(OUT/f'sample_index_{year}.parquet')
        samples=samples.loc[samples.train_eligible_70].reset_index(drop=True)
        day=samples.target_date_index.to_numpy(); station=samples.station_index.to_numpy()
        y=samples.label_pm25.to_numpy(dtype='float64')
        previous=tensor[day-1,station,0].astype('float64')
        history=tensor[day[:,None]-np.arange(7,0,-1),station[:,None],0].astype('float64')
        assert np.isfinite(history).all()
        for method,pred in [('Persistence',previous),('Mean7',history.mean(axis=1))]:
            rows.append({'year':year,'split':samples.split.iloc[0],'method':method,**score(y,pred)})
            result=samples[['station','target_date','coordinate_valid']].copy(); result['y']=y; result['prediction']=pred
            result.to_parquet(output/f'{method}_{year}.parquet',index=False)
    metrics=pd.DataFrame(rows); metrics.to_csv(output/'metrics.csv',index=False)
    config={'status':'complete','methods':['Persistence','Mean7'],'trained_models':False,
        'cohort':'>=70% valid daily labels during 2015-2021; seven previous PM2.5 days complete; station selection never uses evaluation performance',
        'evaluation':'2022 validation and 2023 development retrospective evaluation; not pristine national blind test',
        'scope':'all qualifying station codes including those lacking catalog coordinates',
        'tensor_metadata_sha256':hashlib.sha256((OUT/'tensor_metadata.json').read_bytes()).hexdigest()}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    report='# 全国初始参考预测\n\n全国主队列的持续性与七日均值参考，用于核对样本索引及建立后续模型必须比较的起点。本轮没有训练全国 LSTM、GAN 或树模型。\n\n'
    report+=metrics.round(4).to_markdown(index=False)+'\n\n研究阈值为真实日均 PM2.5 >75；包括符合训练期完整性规则但无经纬度目录的站点。2023 年为开发性回顾评估，不能称为完全未查看的最终盲测。不同地理范围和样本组成下的误差不能直接与长株潭结果相减。\n'
    (output/'初始参考结果.md').write_text(report,encoding='utf-8')
    print(metrics.to_string(index=False),flush=True)

if __name__=='__main__': main()
