"""Bounded public archive availability probe: station header only, no observation rows."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import urllib.request
import csv

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'reports/data_source_checks/air_2025_availability.json'
DATES=['20250101','20250701','20251231']

def probe(date):
    url=f'https://quotsoft.net/air/data/china_sites_{date}.csv'
    result=dict(date=date,url=url,observation_rows_read=False)
    try:
        request=urllib.request.Request(url,headers={'Range':'bytes=0-16383','Accept-Encoding':'identity','User-Agent':'PM25-research-availability-check/1.0'})
        with urllib.request.urlopen(request,timeout=25) as response:
            result.update(status_code=response.status,content_length=response.headers.get('Content-Length'),content_type=response.headers.get('Content-Type'))
            # readlines() would load observations; read just the first bounded header line.
            header=response.readline(16384).rstrip(b'\r\n')
        text=header.decode('utf-8-sig');columns=text.split(',')
        result.update(header_valid=columns[:3]==['date','hour','type'],station_columns=max(0,len(columns)-3),header_sha256=hashlib.sha256(header).hexdigest())
        with (ROOT/'data/national_v1/tensor_stations.csv').open(encoding='utf-8-sig',newline='') as stream:
            known={r['station'] for r in csv.DictReader(stream)}
        import pandas as pd
        cohort=pd.read_parquet(ROOT/'results/national_matched_v1/cohort.parquet',columns=['station','split'])
        seen=set(cohort.loc[cohort.split.eq('train'),'station']);available=set(columns[3:])
        result.update(unique_station_codes=len(available),known_axis_station_codes=len(available&known),
                      seen_training_station_codes=len(available&seen),new_unmapped_codes=len(available-known))
    except Exception as exc:result.update(error=type(exc).__name__+': '+str(exc),header_valid=False)
    return result

def main():
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(probe,DATES))
    data=dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),purpose='Availability only; no model-error or target-distribution inspection',
              scope='Three dates do not establish full-year completeness',source_documentation='https://quotsoft.net/air/',checks=rows)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True);OUTPUT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
