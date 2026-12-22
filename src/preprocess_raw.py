"""Read-only source extraction; no learned imputation, scaling, or peak clipping."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT.parent / '数据资料'
OUT = PROJECT / 'data/stations_v1'
POLLUTANTS = ['PM2.5', 'PM10', 'SO2', 'NO2', 'O3', 'CO', 'AQI']
MET = ['BLH', 'RH', 'SLP', 'SSR', 'T2m', 'TCC', 'TP', 'U10', 'V10', 'U100', 'V100', 'U500', 'V500', 'U850', 'V850']
SAFE_MET = [v for v in MET if v not in ['SSR', 'TP']]

def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)

def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def station_mapping():
    import h5py
    frame = pd.read_excel(SOURCE / '空气质量站点数据/China_airlocation.xls')
    frame = frame.loc[frame.S2.isin(['长沙', '株洲', '湘潭'])].rename(columns={'Site':'station', 'S1':'name', 'S2':'city'}).copy()
    assert frame.station.is_unique and len(frame) == 24
    with h5py.File(SOURCE / 'ERA5-origin_2015-2024_3.mat', 'r') as f:
        lat, lon = f['lat'][...].ravel(), f['lon'][...].ravel()
    frame['lat_index'] = [int(np.argmin(abs(lat-v))) for v in frame.lat]
    frame['lon_index'] = [int(np.argmin(abs(lon-v))) for v in frame.lon]
    frame['grid_id'] = ['g_%03d_%03d' % (i,j) for i,j in zip(frame.lat_index, frame.lon_index)]
    frame['grid_lat'] = lat[frame.lat_index]
    frame['grid_lon'] = lon[frame.lon_index]
    dlat = np.radians(frame.grid_lat-frame.lat)
    dlon = np.radians(frame.grid_lon-frame.lon)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(frame.lat))*np.cos(np.radians(frame.grid_lat))*np.sin(dlon/2)**2
    frame['grid_distance_km'] = 6371*2*np.arcsin(np.sqrt(a))
    mapping_path = OUT / 'station_grid_mapping.csv'
    if mapping_path.exists():
        previous = pd.read_csv(mapping_path)
        keys = ['station','city','lon','lat','grid_id']
        if not previous[keys].reset_index(drop=True).equals(frame[keys].reset_index(drop=True)):
            raise ValueError('Station mapping changed; choose a new output version')
    frame.to_csv(mapping_path, index=False, encoding='utf-8-sig')
    catalog = SOURCE / '空气质量站点数据/China_airlocation.xls'
    write_json('station_catalog_source.json', {'path':str(catalog), 'bytes':catalog.stat().st_size, 'sha256':hashlib.sha256(catalog.read_bytes()).hexdigest(), 'method':'nearest latitude/longitude grid node; no spatial interpolation'})
    return frame

def clean_day(frame, file_date, stations):
    """Return explicit hourly grid; duplicate conflicts become missing, not averaged."""
    expected = pd.MultiIndex.from_product([pd.date_range(file_date, periods=24, freq='h'), stations], names=['time_local','station'])
    result = pd.DataFrame(index=expected, columns=POLLUTANTS, dtype='float32')
    qc = {'rows':len(frame), 'bad_key_rows':0, 'duplicate_rows':0, 'conflicting_values':0, 'negative_values':0, 'non_numeric_values':0}
    if frame.empty:
        return result.reset_index(), qc
    dates = pd.to_numeric(frame['date'], errors='coerce')
    hours = pd.to_numeric(frame['hour'], errors='coerce')
    valid_key = dates.eq(int(file_date.strftime('%Y%m%d'))) & hours.between(0,23) & hours.mod(1).eq(0)
    qc['bad_key_rows'] = int((~valid_key).sum())
    frame = frame.loc[valid_key & frame['type'].isin(POLLUTANTS)].copy()
    frame['hour'] = pd.to_numeric(frame.hour).astype(int)
    available = [s for s in stations if s in frame.columns]
    qc['duplicate_rows'] = int(frame.duplicated(['hour','type'], keep=False).sum())
    if not available or frame.empty:
        return result.reset_index(), qc
    numeric = frame[available].apply(pd.to_numeric, errors='coerce')
    qc['non_numeric_values'] = int((frame[available].notna() & numeric.isna()).sum().sum())
    qc['negative_values'] = int((numeric.lt(0) | ~np.isfinite(numeric) & numeric.notna()).sum().sum())
    frame[available] = numeric.mask(numeric.lt(0) | ~np.isfinite(numeric))
    for pollutant, part in frame.groupby('type', sort=False):
        groups = part.groupby('hour')[available]
        values = groups.first()
        conflict = groups.nunique().gt(1)
        qc['conflicting_values'] += int(conflict.sum().sum())
        values = values.mask(conflict)
        values.index = pd.DatetimeIndex([file_date + pd.Timedelta(hours=int(h)) for h in values.index], name='time_local')
        values.columns.name = 'station'
        stacked = values.stack(future_stack=True)
        result.loc[stacked.index, pollutant] = stacked.to_numpy(dtype='float32')
    return result.reset_index(), qc

def extract_air(mapping):
    source = SOURCE / '空气质量站点数据'
    stations = mapping.station.tolist()
    for year in range(2014,2025):
        dest = OUT / f'air_hourly_{year}.parquet'
        manifest_path = OUT / f'air_manifest_{year}.csv'
        files = sorted((source / f'站点{year}').glob('china_sites_????????.csv'))
        if dest.exists() and manifest_path.exists():
            previous = pd.read_csv(manifest_path)
            current = {str(p.relative_to(SOURCE)):(p.stat().st_size,p.stat().st_mtime_ns) for p in files}
            recorded = {r.source:(r.bytes,r.mtime_ns) for r in previous.itertuples()}
            if current != recorded:
                raise ValueError(f'air {year}: source changed; use a new output version')
            log(f'air {year}: checkpoint exists'); continue
        frames, manifest = [], []
        for idx, path in enumerate(files):
            date = pd.Timestamp(path.stem[-8:])
            content = path.read_bytes()
            record = {'source':str(path.relative_to(SOURCE)), 'date':str(date.date()), 'bytes':len(content), 'mtime_ns':path.stat().st_mtime_ns, 'sha256':hashlib.sha256(content).hexdigest()}
            try:
                frame = pd.read_csv(io.BytesIO(content), usecols=lambda c: c in ['date','hour','type']+stations)
                missing_keys = set(['date','hour','type']) - set(frame.columns)
                if missing_keys:
                    raise ValueError(f'missing key columns {missing_keys}')
                record['present_station_columns'] = '|'.join(s for s in stations if s in frame)
                cleaned, qc = clean_day(frame, date, stations)
                record.update(qc)
                record['status'] = 'header_only' if frame.empty else 'ok'
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
                record.update(status='quarantined', error=str(exc))
                cleaned, _ = clean_day(pd.DataFrame(), date, stations)
            frames.append(cleaned)
            manifest.append(record)
            if (idx+1)%100 == 0:
                log(f'air {year}: {idx+1}/{len(files)} days')
        if not frames:
            continue
        table = pd.concat(frames, ignore_index=True)
        assert not table.duplicated(['time_local','station']).any()
        table.to_parquet(dest, index=False)
        pd.DataFrame(manifest).to_csv(manifest_path, index=False, encoding='utf-8-sig')
        log(f'air {year}: saved {len(table):,} station-hours')

def extract_era(mapping):
    import h5py
    grids = mapping.drop_duplicates('grid_id').sort_values('grid_id')
    rows, cols = grids.lat_index.to_numpy(), grids.lon_index.to_numpy()
    source = SOURCE / 'ERA5-origin_2015-2024_3.mat'
    metadata = {'source':str(source), 'bytes':source.stat().st_size, 'mtime_ns':source.stat().st_mtime_ns,
                'time_decode':'Unix milliseconds; converted UTC to Asia/Shanghai. Internal strings explicitly contain Asia/Shanghai. Variable-to-time association inferred by equal length; not confirmed by original MATLAB export code.',
                'units':'Source has no physical unit attributes. Values preserved; SSR/TP excluded from default daily predictors until accumulation semantics verified.', 'variables':{}}
    metadata_path = OUT / 'era_metadata.json'
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding='utf-8'))
        if any(previous[k] != metadata[k] for k in ['source','bytes','mtime_ns']):
            raise ValueError('ERA5 source changed; use a new output version')
    with h5py.File(source, 'r') as f:
        axes = {n: f[f'#refs#/{ref}'][...].ravel() for n,ref in [(26296,'j'),(27024,'l')]}
        assert np.array_equal(f['#refs#/c'][...], f['#refs#/j'][...])
        for axis in axes.values():
            assert np.all(np.diff(axis) == 10800000)
        for variable in MET:
            dataset = f[variable]
            n = dataset.shape[0]
            if n not in axes:
                raise ValueError(f'Unrecognized time length {variable}: {n}')
            times = pd.to_datetime(axes[n], unit='ms', utc=True).tz_convert('Asia/Shanghai').tz_localize(None)
            metadata['variables'][variable] = {'shape':list(dataset.shape), 'chunks':list(dataset.chunks), 'first_local':str(times[0]), 'last_local':str(times[-1])}
            dest = OUT / f'era_{variable}.parquet'
            if dest.exists():
                log(f'ERA5 {variable}: checkpoint exists'); continue
            values = np.empty((n,len(grids)), dtype='float32')
            for start in range(0,n,512):
                stop = min(start+512,n)
                block = dataset[start:stop, rows.min():rows.max()+1, cols.min():cols.max()+1]
                values[start:stop] = block[:,rows-rows.min(),cols-cols.min()]
                if start % 8192 == 0:
                    log(f'ERA5 {variable}: {start}/{n}')
            table = pd.DataFrame({'time_local':np.repeat(times.to_numpy(),len(grids)), 'grid_id':np.tile(grids.grid_id.to_numpy(),n), variable:values.ravel()})
            table.to_parquet(dest,index=False)
            log(f'ERA5 {variable}: saved {n:,} timestamps x {len(grids)} cells')
    write_json('era_metadata.json',metadata)

def assemble(mapping):
    log('Building daily labels and common-time alignment')
    air = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob('air_hourly_*.parquet'))],ignore_index=True)
    air['date'] = air.time_local.dt.floor('D')
    daily_groups = air.groupby(['station','date'])[POLLUTANTS]
    daily = daily_groups.mean().join(daily_groups.count().add_suffix('_hours')).reset_index()
    for variable in POLLUTANTS:
        daily[variable] = daily[variable].where(daily[variable+'_hours'] >= 20)
    # Explicit calendar makes missing whole files visible and prevents shift across date gaps.
    full_index = pd.MultiIndex.from_product([mapping.station, pd.date_range(air.date.min(),air.date.max(),freq='D')],names=['station','date'])
    daily = daily.set_index(['station','date']).reindex(full_index).reset_index()
    for variable in POLLUTANTS:
        daily[variable+'_hours'] = daily[variable+'_hours'].fillna(0).astype('int16')
    daily.to_parquet(OUT / 'air_daily.parquet',index=False)
    coverage = daily.assign(year=daily.date.dt.year).groupby(['station','year']).agg(days=('date','size'), valid_pm25_days=('PM2.5','count'), observed_pm25_hours=('PM2.5_hours','sum'), max_daily_pm25=('PM2.5','max')).reset_index().merge(mapping[['station','city','name']],on='station')
    coverage.to_csv(OUT / 'air_coverage.csv',index=False,encoding='utf-8-sig')
    met = None
    for variable in MET:
        part = pd.read_parquet(OUT / f'era_{variable}.parquet').set_index(['time_local','grid_id'])
        met = part if met is None else met.join(part,how='outer',validate='one_to_one')
    met = met.reset_index()
    met.to_parquet(OUT / 'era_grid_3h.parquet',index=False)
    # Reanalysis is an offline benchmark, not a promise of real-time availability.
    common_end = min(met.loc[met[v].notna(),'time_local'].max() for v in MET)
    common = met.loc[met.time_local <= common_end].merge(mapping[['station','grid_id','city']],on='grid_id',validate='many_to_many')
    aligned = common.merge(air.drop(columns='date'),on=['time_local','station'],how='left',validate='one_to_one')
    aligned.to_parquet(OUT / 'aligned_station_3h_provisional.parquet',index=False)
    met['date'] = met.time_local.dt.floor('D')
    groups = met.groupby(['grid_id','date'])[SAFE_MET]
    met_daily = groups.mean().join(groups.count().add_suffix('_steps'))
    for variable in SAFE_MET:
        met_daily[variable] = met_daily[variable].where(met_daily[variable+'_steps'].eq(8))
    features = daily.merge(mapping[['station','city','grid_id']],on='station',validate='many_to_one').merge(met_daily.reset_index(),on=['grid_id','date'],how='left',validate='many_to_one')
    features = features.sort_values(['station','date']).reset_index(drop=True)
    features.to_parquet(OUT / 'station_daily_provisional.parquet',index=False)
    # Target date d uses seven COMPLETED days d-7..d-1. No future-day ERA5.
    samples = features[['station','city','date']].rename(columns={'date':'target_date'}).copy()
    samples['history_start'] = samples.target_date - pd.Timedelta(days=7)
    samples['history_end'] = samples.target_date - pd.Timedelta(days=1)
    samples['label_pm25'] = features['PM2.5']
    history_counts = features.groupby('station',sort=False)['PM2.5'].transform(lambda s:s.notna().shift(1,fill_value=False).rolling(7,min_periods=7).sum())
    met_valid = features[SAFE_MET].notna().all(axis=1)
    met_history = met_valid.groupby(features.station,sort=False).transform(lambda s:s.shift(1,fill_value=False).rolling(7,min_periods=7).sum())
    samples['observed_history_days'] = history_counts
    samples['complete_met_history_days'] = met_history
    samples['eligible_air_only'] = samples.label_pm25.notna() & history_counts.eq(7)
    samples['eligible_with_met_provisional'] = samples.eligible_air_only & met_history.eq(7)
    samples['eligible_high_pm25_with_met'] = samples.eligible_with_met_provisional & samples.label_pm25.gt(75)
    samples['split'] = np.select([samples.target_date.lt('2022-01-01'),samples.target_date.lt('2023-01-01'),samples.target_date.lt('2024-01-01')],['train','validation','test'],default='outside_common_period')
    samples.loc[samples.target_date.lt('2015-01-01'),'split'] = 'outside_common_period'
    samples.to_parquet(OUT / 'next_day_sample_index.parquet',index=False)
    summary = samples.groupby(['split','city']).agg(candidate_days=('target_date','size'),air_only_samples=('eligible_air_only','sum'),met_samples_provisional=('eligible_with_met_provisional','sum'),high_pm25_samples_with_met=('eligible_high_pm25_with_met','sum')).reset_index()
    summary.to_csv(OUT / 'sample_counts.csv',index=False,encoding='utf-8-sig')
    manifest = pd.concat([pd.read_csv(p) for p in OUT.glob('air_manifest_*.csv')],ignore_index=True)
    manifest.to_csv(OUT / 'air_manifest.csv',index=False,encoding='utf-8-sig')
    problem_files = manifest.loc[manifest.status.ne('ok')].copy()
    problem_files['source_is_html'] = [b'<html' in (SOURCE / p).read_bytes()[:512].lower() for p in problem_files.source]
    problem_files.to_csv(OUT / 'problem_source_files.csv',index=False,encoding='utf-8-sig')
    source_days = pd.to_datetime(manifest.date)
    calendar = pd.DataFrame({'date':pd.date_range(source_days.min(),source_days.max())})
    calendar['source_file_present'] = calendar.date.isin(source_days)
    calendar.to_csv(OUT / 'source_calendar.csv',index=False)
    met[MET].quantile([0,.01,.5,.99,1]).to_csv(OUT / 'era_value_quantiles.csv')
    qc = {c:int(manifest[c].sum()) for c in ['bad_key_rows','duplicate_rows','conflicting_values','negative_values','non_numeric_values']}
    qc.update({'source_csv_files':len(manifest),'missing_calendar_files_between_first_last':int((~calendar.source_file_present).sum()),'file_status':manifest.status.value_counts().to_dict(),'hourly_rows':len(air),'grid_cells':int(mapping.grid_id.nunique()),'aligned_rows':len(aligned),'daily_rows':len(daily), 'valid_daily_labels':int(daily['PM2.5'].notna().sum()), 'aligned_missing_fraction':aligned[MET+POLLUTANTS].isna().mean().to_dict()})
    write_json('quality_summary.json',qc)
    write_json('protocol.json',{
        'version':'stations_v1', 'release_status':'provisional time association / source units; NOT final paper dataset',
        'air_time':'CSV date/hour interpreted as Asia/Shanghai; export lineage not supplied',
        'era_time':'Unix-millisecond interpretation plus Asia/Shanghai conversion; internal timezone strings support conversion; equal-length association must be checked against export code',
        'daily_label':'observed PM2.5 daily mean with >=20 distinct valid hours; research completeness criterion',
        'history':'seven completed local calendar days before target day; all seven PM2.5 days required for strict index',
        'met_day':'8 valid three-hour observations required per daily variable; SSR and TP excluded pending unit/accumulation confirmation',
        'splits':{'train':'2015-2021','validation':'2022','test':'2023; already examined in prior project work, not a pristine never-seen holdout'},
        'no_learned_preprocessing':'No imputation, scaling, target filling, peak clipping, augmentation or random split applied',
        'deployment_limit':'ERA5 reanalysis uses retrospective analysis and publication delay; results are offline benchmarks, not operational forecasts',
        'station_limit':'Station catalog snapshot; no relocation history or historical catalog supplied',
        'pollutants':POLLUTANTS,'default_met_predictors':SAFE_MET})
    report = '# 原始数据预处理 v1\n\n状态：已完成原始提取与候选对齐；时间关联、来源单位待核实，暂不能作为最终论文数据版本。\n\n'
    report += f'读取 {len(manifest):,} 个每日 CSV，提取 24 个长株潭站点、{len(air):,} 条站点小时记录；这些包含显式缺失行，不能当作有效独立样本数。24 个站点对应 {mapping.grid_id.nunique()} 个不同 ERA5 网格。\n\n'
    report += f'日均 PM2.5 至少需要 20 个有效小时，共得到 {qc["valid_daily_labels"]:,} 个有效站点日标签。负数与非有限值置缺失，不截断真实高值；重复冲突置缺失。质控计数见 quality_summary.json，逐文件 SHA256 见 air_manifest.csv。\n\n'
    report += f'原始日期范围内缺少 {qc["missing_calendar_files_between_first_last"]} 个每日文件，另有 {len(problem_files)} 个异常/仅表头文件，其中 {int(problem_files.source_is_html.sum())} 个实际为 HTML 网页。列表见 problem_source_files.csv；这些日期不产生伪造标签。\n\n'
    report += '## 按时间划分的严格七日历史样本\n\n' + summary.to_markdown(index=False) + '\n\n'
    report += '相邻日期和邻近站点相关，上表不是独立样本数量。所有站点使用相同时间边界；不随机拆分。训练集拟合插补器、标准化器属于下一阶段，当前数据没有进行这些操作。2023 年曾在前期试验中使用，不能称为从未查看的最终盲测集。\n\n'
    report += '## 时间与变量核验\n\nMAT 内部确实存在 Asia/Shanghai 时区字符串，不是完全没有时区信息；按 Unix 毫秒解码后转换到北京时间，首时刻为 2015-01-01 08:00。RH 末时刻为 2024-01-01 05:00，其余变量至 2024-04-01 05:00。变量和时间数组按长度关联，仍需原始 MATLAB 导出代码确认。空气质量 date/hour 暂按北京时间解释。\n\n'
    report += 'SSR/TP 原值保留在网格数据中，因单位与累计窗口未明确，不进入默认日均气象特征。其他气象量也保留原单位，不擅自转换。气象日均要求 8 个时刻全部有效；不跨日插值。ERA5 是再分析数据，需在论文说明离线评测及发布时延限制。\n\n'
    report += '## 文件用途\n\n- air_hourly_YYYY.parquet：原始站点小时观测与缺失，独立于气象时区假设。\n- air_daily.parquet：观测日均与有效小时数。\n- era_grid_3h.parquet：按唯一网格存储的气象量。\n- aligned_station_3h_provisional.parquet：候选三小时对齐数据。\n- station_daily_provisional.parquet：日尺度候选输入。\n- next_day_sample_index.parquet：目标日、七日历史区间、可用性与时间划分。\n- air_coverage.csv：各站点各年的完整性统计。\n\n站点目录是静态快照，无法据此排除站点迁移或目录缺漏。原始文件未改动。\n'
    (OUT / 'PREPROCESS_REPORT.md').write_text(report,encoding='utf-8')
    log('DONE\n'+summary.to_string(index=False))

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['all','air','era','assemble'],default='all')
    parser.add_argument('--out',type=Path,default=OUT,help='New directory for a new preprocessing version')
    args = parser.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    mapping = station_mapping()
    log(f'24 stations map to {mapping.grid_id.nunique()} unique grid cells')
    if args.stage in ['all','air']: extract_air(mapping)
    if args.stage in ['all','era']: extract_era(mapping)
    if args.stage in ['all','assemble']: assemble(mapping)

if __name__ == '__main__':
    main()
