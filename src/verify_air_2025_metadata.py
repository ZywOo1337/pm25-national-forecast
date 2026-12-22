"""Confirm future archive file/date/hour/type metadata without parsing observation values."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/air_2025_raw_v1'


def main():
    while not (DATA/'collection_status.json').exists():time.sleep(20)
    status=json.loads((DATA/'collection_status.json').read_text(encoding='utf-8'))
    entries=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'));checks=[]
    for key,entry in entries.items():
        if entry['status']!='ok':continue
        path=DATA/entry['filename']
        with path.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['sha256']
        types={};invalid=0;columns_bad=0
        with path.open('rb') as stream:
            header=stream.readline().decode('utf-8-sig').strip().split(',');assert header[:3]==['date','hour','type']
            for line in stream:
                parts=line.rstrip(b'\r\n').split(b',',3)
                if len(parts)<4:invalid+=1;continue
                if line.count(b',')!=len(header)-1:columns_bad+=1
                try:
                    source_date=int(parts[0]);hour=float(parts[1])
                    valid=source_date==int(key) and 0<=hour<=23 and hour%1==0
                except ValueError:valid=False
                if not valid:invalid+=1;continue
                name=parts[2].decode('ascii');types.setdefault(name,set()).add(int(hour))
        assert columns_bad==0,'Malformed station-column alignment'
        checks.append(dict(date=entry['date'],sha256=entry['sha256'],valid_metadata=True,invalid_metadata_rows=invalid,
            available_PM25_hour_keys=len(types.get('PM2.5',set())),available_PM10_hour_keys=len(types.get('PM10',set())),
            station_columns=len(header)-3,concentration_values_parsed=False))
    result=dict(status='passed' if status['status']=='complete' else 'incomplete',files_checked=len(checks),
        requested_days=status['requested_days'],missing_dates=status['missing_dates'],date_column_alignment_checked=True,
        no_concentration_or_target_distribution_analysis=True,no_predictions_or_model_errors_computed=True,checks=checks)
    (DATA/'metadata_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Future raw archive metadata status:',result['status'],'files:',len(checks),'missing:',len(result['missing_dates']),flush=True)


if __name__=='__main__':main()
