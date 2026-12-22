"""Polite, resumable raw archive collection; no concentration parsing or model evaluation."""
from datetime import date,timedelta,datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'data/air_2025_raw_v1'


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def save(name,obj):
    (OUTPUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def inspect(path):
    with path.open('rb') as f:header=f.readline(16384)
    cols=header.decode('utf-8-sig').strip().split(',')
    assert cols[:3]==['date','hour','type'] and len(cols)>100
    assert all(re.fullmatch(r'\d+[A-Z]',c) for c in cols[3:])
    size=path.stat().st_size;assert 100000<=size<=100000000
    with path.open('rb') as stream:lines=sum(chunk.count(b'\n') for chunk in iter(lambda:stream.read(1024*1024),b''))
    assert lines>=24
    return dict(bytes=size,newline_count=lines,station_columns=len(cols)-3,sha256=digest(path),concentration_values_parsed=False)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    wanted=[];day=date(2024,12,25)
    while day<=date(2025,12,31):wanted.append(day);day+=timedelta(days=1)
    lock=dict(start='2024-12-25',end='2025-12-31',days=len(wanted),no_model_evaluation=True,
        no_target_statistics=True,protocol_sha256=digest(ROOT/'AIR_2025_ACQUISITION_PROTOCOL.md'),source_sha256=digest(Path(__file__)))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:save('protocol_lock.json',lock)
    manifest_path=OUTPUT/'manifest.json'
    entries=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    last_start=0.
    for number,day in enumerate(wanted,1):
        key=day.strftime('%Y%m%d');filename=f'china_sites_{key}.csv';path=OUTPUT/filename
        if key in entries and entries[key].get('status')=='ok':
            assert path.exists() and digest(path)==entries[key]['sha256'];continue
        url=f'https://quotsoft.net/air/data/{filename}';error=None
        for attempt in range(2):
            time.sleep(max(0,1-(time.monotonic()-last_start)));last_start=time.monotonic()
            temp=OUTPUT/f'{filename}.partial'
            try:
                request=urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'PM25-research-archive/1.0'})
                with urllib.request.urlopen(request,timeout=25) as response:
                    assert response.status==200,'Partial/error HTTP response rejected'
                    expected=response.headers.get('Content-Length');size=0
                    with temp.open('wb') as f:
                        while block:=response.read(1024*1024):
                            size+=len(block)
                            if size>100000000:raise ValueError('Archive file unexpectedly large')
                            f.write(block)
                    if expected is not None:assert size==int(expected),'Incomplete download'
                metadata=inspect(temp);temp.replace(path)
                entries[key]=dict(status='ok',date=str(day),url=url,filename=filename,**metadata);error=None;break
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)
        if error is not None:entries[key]=dict(status='missing_or_error',date=str(day),url=url,error=error,concentration_values_parsed=False)
        save('manifest.json',entries)
        if number%25==0 or error is not None:
            line=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()+f' availability/raw collection {number}/{len(wanted)}, errors={sum(e["status"]!="ok" for e in entries.values())}'
            print(line,flush=True)
            with (OUTPUT/'progress.log').open('a',encoding='utf-8') as stream:stream.write(line+'\n')
    failures=[k for k,e in entries.items() if e['status']!='ok']
    save('collection_status.json',dict(status='complete' if not failures else 'incomplete',requested_days=len(wanted),downloaded_days=len(entries)-len(failures),
        missing_dates=failures,raw_bytes=sum(e.get('bytes',0) for e in entries.values()),no_concentration_analysis=True,no_model_evaluation=True,
        completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
    print('RAW COLLECTION FINISHED; no 2025 predictions or target summaries computed',flush=True)


if __name__=='__main__':main()
