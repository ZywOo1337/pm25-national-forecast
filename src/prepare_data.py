"""Read the original XLS without modifying it; export auditable city CSVs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--xlrd-path', type=Path)
    args = parser.parse_args()
    if args.xlrd_path:
        spec = importlib.util.spec_from_file_location('xlrd', args.xlrd_path / '__init__.py',
                                                     submodule_search_locations=[str(args.xlrd_path)])
        import sys
        module = importlib.util.module_from_spec(spec)
        sys.modules['xlrd'] = module
        spec.loader.exec_module(module)
    import xlrd
    args.out.mkdir(parents=True, exist_ok=True)
    workbook = xlrd.open_workbook(str(args.source))
    audit = {'source': str(args.source.resolve()),
             'sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(), 'cities': {}}
    mapping = {'长沙': 'changsha', '株洲': 'zhuzhou', '湘潭': 'xiangtan'}
    for sheet in workbook.sheets():
        frame = pd.DataFrame([sheet.row_values(i) for i in range(1, sheet.nrows)],
                             columns=sheet.row_values(0)).rename(columns={'Date': 'date', 'PM25': 'PM2.5'})
        frame['date'] = pd.to_datetime(pd.to_numeric(frame['date']).astype('Int64').astype(str),
                                       format='%Y%m%d', errors='raise')
        if frame['date'].duplicated().any():
            raise ValueError(f'{sheet.name}: duplicate dates; manual review required')
        frame = frame.sort_values('date').set_index('date')
        missing_days = pd.date_range(frame.index.min(), frame.index.max()).difference(frame.index)
        frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), name='date'))
        frame = frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        negatives = {}
        for col in ['PM2.5', 'MDA8', 'NO2']:
            negatives[col] = int((frame[col] < 0).sum())
            frame.loc[frame[col] < 0, col] = np.nan
        city = mapping[sheet.name]
        frame.to_csv(args.out / f'{city}.csv', encoding='utf-8-sig')
        audit['cities'][city] = {'name': sheet.name, 'rows': len(frame),
            'start': str(frame.index.min().date()), 'end': str(frame.index.max().date()),
            'missing_calendar_days': len(missing_days), 'negative_pollutants_to_nan': negatives,
            'missing_by_column': frame.isna().sum().to_dict(),
            'pm25_quantiles': frame['PM2.5'].quantile([0, .5, .9, .95, .99, 1]).to_dict(),
            'observed_pm25_above_75': int((frame['PM2.5'] > 75).sum())}
        print(city, json.dumps(audit['cities'][city], ensure_ascii=False), flush=True)
    (args.out / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
