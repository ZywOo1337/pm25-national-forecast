"""National daily extraction. All station codes retained, regardless of catalog coverage."""
from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import io
import json
import re
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'数据资料'
OUT=ROOT/'data/national_v1'
AIR=['PM2.5','PM10','SO2','NO2','O3','CO']

def log(message):
    line=time.strftime('%Y-%m-%d %H:%M:%S')+' '+message
    print(line,flush=True)
    with (OUT/'progress.log').open('a',encoding='utf-8') as f: f.write(line+'\n')

def save_json(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def parse_source(content):
    lines=content.splitlines(); header=lines[0].decode('utf-8-sig').split(',')
    if header[:3]!=['date','hour','type']:
        raise ValueError('invalid header; possible HTML error page')
    if any(not re.fullmatch(r'\d+[A-Z]',s) for s in header[3:]):
        raise ValueError('unrecognized station header')
    stations=list(dict.fromkeys(header[3:]))
    selected=[line for line in lines[1:] if len(fields:=line.split(b',',3))>=3 and fields[2] in {v.encode() for v in AIR}]
    filtered=b'\n'.join([lines[0]]+selected)
    dtypes=defaultdict(lambda:'float32',{'date':'int64','hour':'int16','type':'str'})
    try: frame=pd.read_csv(io.BytesIO(filtered),dtype=dtypes)
    except ValueError: frame=pd.read_csv(io.BytesIO(filtered))
    conflicts=0
    if len(stations)!=len(header)-3:
        from collections import Counter
        for station,count in Counter(header[3:]).items():
            if count<2: continue
            positions=[i for i,v in enumerate(header) if v==station]
            values=frame.iloc[:,positions].apply(pd.to_numeric,errors='coerce')
            bad=values.nunique(axis=1).gt(1)
            conflicts+=int(bad.sum())
            # Pandas mangles duplicate names; use source positions, retain one real station code.
            frame[station]=values.bfill(axis=1).iloc[:,0].mask(bad)
    frame=frame[['date','hour','type']+stations]
    return frame,stations,{'duplicate_station_columns':len(header)-3-len(stations),'duplicate_column_conflicts':conflicts}

def summarize_day(frame,stations,date):
    result=pd.DataFrame({'station':stations,'date':date})
    qc={'invalid_keys':0,'duplicate_rows':0,'conflicting_values':0,'invalid_values':0}
    d=pd.to_numeric(frame.date,errors='coerce'); h=pd.to_numeric(frame.hour,errors='coerce')
    good=d.eq(int(date.strftime('%Y%m%d')))&h.between(0,23)&h.mod(1).eq(0)
    qc['invalid_keys']=int((~good).sum())
    frame=frame.loc[good].copy()
    for variable in AIR:
        part=frame.loc[frame['type'].eq(variable),['hour']+stations].copy()
        if part.empty:
            result[variable]=np.full(len(stations),np.nan,dtype='float32')
            result[variable+'_hours']=np.zeros(len(stations),dtype='int16'); continue
        values=part[stations].apply(pd.to_numeric,errors='coerce') if any(t==object for t in part[stations].dtypes) else part[stations]
        array=values.to_numpy(dtype='float32')
        invalid=~np.isfinite(array)|(array<0)
        qc['invalid_values']+=int((invalid&~np.isnan(array)).sum())
        array[invalid]=np.nan
        if part.hour.duplicated().any():
            qc['duplicate_rows']+=int(part.hour.duplicated(keep=False).sum())
            grouped=pd.DataFrame(array,index=part.hour,columns=stations).groupby(level=0)
            conflicts=grouped.nunique().gt(1)
            qc['conflicting_values']+=int(conflicts.sum().sum())
            array=grouped.first().mask(conflicts).to_numpy(dtype='float32')
        counts=np.isfinite(array).sum(axis=0)
        mean=np.full(len(stations),np.nan,dtype='float32')
        np.divide(np.nansum(array,axis=0,dtype='float64'),counts,out=mean,where=counts>=20)
        result[variable]=mean; result[variable+'_hours']=counts.astype('int16')
    return result,qc

def extract_air(years):
    wanted={v.encode() for v in AIR}
    for year in years:
        dest=OUT/f'air_daily_{year}.parquet'; manifest_path=OUT/f'manifest_{year}.csv'
        files=sorted((SOURCE/f'空气质量站点数据/站点{year}').glob('china_sites_????????.csv'))
        if dest.exists() and manifest_path.exists():
            previous=pd.read_csv(manifest_path)
            old={r.source:(r.bytes,r.mtime_ns) for r in previous.itertuples()}
            current={str(p.relative_to(SOURCE)):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
            if old!=current: raise ValueError(f'Source changed in {year}; use a new version')
            log(f'{year}: completed checkpoint verified'); continue
        tables=[]; records=[]
        for number,path in enumerate(files,1):
            content=path.read_bytes(); date=pd.Timestamp(path.stem[-8:])
            record={'source':str(path.relative_to(SOURCE)),'date':str(date.date()),'bytes':len(content),'mtime_ns':path.stat().st_mtime_ns,'sha256':hashlib.sha256(content).hexdigest()}
            try:
                frame,stations,column_qc=parse_source(content)
                record.update(column_qc)
                daily,qc=summarize_day(frame,stations,date)
                tables.append(daily); record.update(qc)
                record.update(status='ok' if len(frame) else 'no_instantaneous_rows',station_columns=len(stations),rows=len(frame),valid_pm25_days=int(daily['PM2.5'].notna().sum()))
            except (ValueError,UnicodeDecodeError,pd.errors.ParserError,pd.errors.EmptyDataError,IndexError) as exc:
                record.update(status='quarantined',error=str(exc))
            records.append(record)
            if number%100==0: log(f'air {year}: {number}/{len(files)} files')
        if not tables:
            pd.DataFrame(records).to_csv(manifest_path,index=False,encoding='utf-8-sig')
            raise ValueError(f'No extractable data for year {year}')
        daily=pd.concat(tables,ignore_index=True)
        assert not daily.duplicated(['station','date']).any()
        daily.to_parquet(dest,index=False)
        pd.DataFrame(records).to_csv(manifest_path,index=False,encoding='utf-8-sig')
        log(f'air {year}: {daily.station.nunique()} codes, {len(daily):,} station-days, {daily["PM2.5"].notna().sum():,} valid labels')

def audit():
    import h5py
    catalog_path=SOURCE/'空气质量站点数据/China_airlocation.xls'
    catalog=pd.read_excel(catalog_path).rename(columns={'Site':'station','S1':'name','S2':'city'})
    assert catalog.station.is_unique
    cover=[]; manifests=[]; codes=set()
    for path in sorted(OUT.glob('air_daily_*.parquet')):
        year=int(path.stem[-4:]); f=pd.read_parquet(path)
        codes.update(f.station.unique())
        f['high']=f['PM2.5'].gt(75)
        c=f.groupby('station').agg(present_days=('date','size'),valid_pm25_days=('PM2.5','count'),high_days=('high','sum'),first_present=('date','min'),last_present=('date','max'),mean_pm25=('PM2.5','mean'),maximum_pm25=('PM2.5','max')).reset_index()
        days=(pd.Timestamp(year+1,1,1)-pd.Timestamp(year,1,1)).days
        c['year']=year; c['full_year_days']=days; c['full_year_coverage']=c.valid_pm25_days/days
        cover.append(c); manifests.append(pd.read_csv(OUT/f'manifest_{year}.csv'))
    coverage=pd.concat(cover,ignore_index=True)
    all_codes=pd.DataFrame({'station':sorted(codes)})
    mapping=all_codes.merge(catalog,on='station',how='left',validate='one_to_one')
    mapping['catalog_matched']=mapping.city.notna()
    with h5py.File(SOURCE/'ERA5-origin_2015-2024_3.mat','r') as f:
        lat=f['lat'][...].ravel(); lon=f['lon'][...].ravel()
    mapping['coordinate_valid']=np.isfinite(mapping.lat)&np.isfinite(mapping.lon)&mapping.lat.between(lat.min(),lat.max())&mapping.lon.between(lon.min(),lon.max())
    mapping['grid_id']=None
    good=mapping.coordinate_valid
    mapping.loc[good,'lat_index']=[int(np.argmin(abs(lat-v))) for v in mapping.loc[good,'lat']]
    mapping.loc[good,'lon_index']=[int(np.argmin(abs(lon-v))) for v in mapping.loc[good,'lon']]
    mapping.loc[good,'grid_id']=['g_%03d_%03d'%(i,j) for i,j in zip(mapping.loc[good,'lat_index'],mapping.loc[good,'lon_index'])]
    mapping.loc[good,'grid_lat']=lat[mapping.loc[good,'lat_index'].astype(int)]
    mapping.loc[good,'grid_lon']=lon[mapping.loc[good,'lon_index'].astype(int)]
    # Coverage eligibility depends ONLY on training-period observations; no test-based station selection.
    train=coverage.loc[coverage.year.between(2015,2021)].groupby('station').valid_pm25_days.sum()
    mapping['train_valid_days']=mapping.station.map(train).fillna(0).astype(int)
    mapping['train_total_days']=(pd.Timestamp('2022-01-01')-pd.Timestamp('2015-01-01')).days
    mapping['train_coverage']=mapping.train_valid_days/mapping.train_total_days
    for threshold in [.5,.7,.8,.9]: mapping[f'train_eligible_{int(threshold*100)}']=mapping.train_coverage.ge(threshold)
    mapping.to_csv(OUT/'national_station_inventory.csv',index=False,encoding='utf-8-sig')
    coverage=coverage.merge(mapping[['station','city','catalog_matched','coordinate_valid']],on='station',validate='many_to_one')
    coverage.to_csv(OUT/'station_year_coverage.csv',index=False,encoding='utf-8-sig')
    annual=coverage.groupby('year').agg(station_codes=('station','nunique'),valid_labels=('valid_pm25_days','sum'),high_labels=('high_days','sum'),catalog_codes=('catalog_matched','sum'),coordinate_codes=('coordinate_valid','sum')).reset_index()
    annual.to_csv(OUT/'annual_summary.csv',index=False,encoding='utf-8-sig')
    manifest=pd.concat(manifests,ignore_index=True)
    manifest.to_csv(OUT/'source_manifest.csv',index=False,encoding='utf-8-sig')
    manifest.loc[manifest.status.ne('ok')].to_csv(OUT/'problem_files.csv',index=False,encoding='utf-8-sig')
    mapping.loc[~mapping.catalog_matched,['station']].to_csv(OUT/'unmapped_station_codes.csv',index=False)
    sensitivity=[]
    for threshold in [50,70,80,90]:
        selected=mapping[f'train_eligible_{threshold}']
        sensitivity.append({'train_coverage_threshold':threshold/100,'air_stations':int(selected.sum()),'mapped_stations':int((selected&mapping.coordinate_valid).sum()),'mapped_cities':int(mapping.loc[selected&mapping.coordinate_valid,'city'].nunique()),'grid_cells':int(mapping.loc[selected&mapping.coordinate_valid,'grid_id'].nunique())})
    sensitivity=pd.DataFrame(sensitivity); sensitivity.to_csv(OUT/'coverage_threshold_sensitivity.csv',index=False)
    summary={'status':'national_air_extraction_and_inventory_complete','raw_station_codes':len(mapping),'catalog_rows':len(catalog),'catalog_matched':int(mapping.catalog_matched.sum()),'unmapped_codes':int((~mapping.catalog_matched).sum()),'coordinates_in_era_domain':int(good.sum()),'unique_era_cells':int(mapping.grid_id.nunique()),'mapped_city_names':int(mapping.city.nunique()),'valid_daily_pm25_labels':int(coverage.valid_pm25_days.sum()),'source_files':len(manifest),'file_status':manifest.status.value_counts().to_dict(),'catalog_sha256':hashlib.sha256(catalog_path.read_bytes()).hexdigest(),'rules':'All station codes retained. Daily mean requires >=20 valid distinct hours. No imputation/scaling, no clipping high observations. Era matching provisional, static catalog incomplete; no test coverage station filter.'}
    save_json('national_audit.json',summary)
    report='# 全国站点数据审计与实验范围\n\n研究范围已改为全国资料中的监测站点，长株潭为区域预实验。下列范围来自本地资料，不宣称涵盖全国所有行政地区或全部历史站点。\n\n'
    report+=f'读取 {len(manifest):,} 个按日命名文件，共识别 {len(mapping):,} 个站点代码，得到 {summary["valid_daily_pm25_labels"]:,} 个有效 PM2.5 站点日标签。所有站点均已提取，没有按长株潭筛选。\n\n'
    report+=f'提供的经纬度目录有 {len(catalog):,} 行，匹配 {summary["catalog_matched"]:,} 个实际数据代码，另有 {summary["unmapped_codes"]:,} 个代码未匹配。未匹配站点的污染数据仍保留；暂不能可靠匹配气象或做地理分组。已匹配站点包含 {summary["mapped_city_names"]} 个城市名称，对应 {summary["unique_era_cells"]} 个不同 ERA5 网格。\n\n'
    report+='## 各年数据规模\n\n'+annual.to_markdown(index=False)+'\n\n2014 和 2024 为资料中的非完整年份；覆盖率以完整自然年为分母，不把截断年份当作完整年。高浓度标签为日均 >75 的研究分组，数量不等于独立污染事件数。\n\n'
    report+='## 训练期完整性阈值敏感性\n\n'+sensitivity.to_markdown(index=False)+'\n\n上表只依据 2015–2021 年训练期完整性，未用 2022/2023 年表现挑站点。70% 只是待固定的候选筛选规则，不应凭测试分数调整。新增或历史短的站点保留在原始提取结果，可另设冷启动或短历史实验。\n\n'
    report+='## 下一阶段设计\n\n全国已见站点未来日期预测与未见地区泛化分别评估。前者使用共同时间切分，后者需在建模前固定地理留出组并检查相邻站点共享网格的问题。现有 2023 年长株潭结果已查看，不能把整个全国 2023 年称作完全未查看的最终确认集。需要为后续论文另定独立确认资料。\n\n补齐站点目录后，再固定省份或区域分组；当前目录只有城市字段，不能用未经核实的省份归属充数。ERA5 时间数组关联、单位与回顾性发布时延问题继续保留。\n\n数据文件为 air_daily_YYYY.parquet；审计文件为 national_station_inventory.csv、station_year_coverage.csv、source_manifest.csv 和 unmapped_station_codes.csv。\n'
    (OUT/'NATIONAL_AUDIT.md').write_text(report,encoding='utf-8')
    log(json.dumps(summary,ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['all','air','audit'],default='all'); parser.add_argument('--years',nargs='+',type=int,default=list(range(2014,2025))); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage in ['all','air']: extract_air(args.years)
    if args.stage in ['all','audit']: audit()

if __name__=='__main__': main()
