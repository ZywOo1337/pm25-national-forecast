"""Wait for immutable completion markers, then run independent verification/reports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from national_gan import ROOT,fingerprint,write_json

OUTPUT=ROOT/'results/night_finalize_v1'
JOBS=[('night_oof_last_v1','completion.json','verify_report_night_oof.py'),
      ('monitor_confirmation_v1','confirmation_exposure.json','verify_report_monitor_confirmation.py'),
      ('night_last_increment_v1','completion.json','verify_report_night_last_increment.py'),
      ('night_tcn_transfer_v1','completion.json','verify_report_night_tcn.py')]


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);attempted={};done=[]
    while True:
        pending=[]
        for directory,marker,script in JOBS:
            output=ROOT/'results'/directory
            verified=output/'verification.json'
            if verified.exists() and json.loads(verified.read_text(encoding='utf-8'))['status']=='passed':
                if directory not in done:done.append(directory)
                continue
            pending.append(directory)
            ready=(output/marker).exists()
            if directory=='night_tcn_transfer_v1':ready=ready and (ROOT/'results/night_last_increment_v1/verification.json').exists()
            digest=fingerprint(ROOT/'src'/script)+fingerprint(ROOT/'src/night_report_common.py')
            if ready and attempted.get(directory)!=digest:
                print(datetime.now().isoformat(), 'VERIFY',directory,flush=True)
                env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONWARNINGS']='ignore::DeprecationWarning'
                with (OUTPUT/f'{directory}_verification.log').open('w',encoding='utf-8') as stream:
                    result=subprocess.run([sys.executable,'-u',str(ROOT/'src'/script)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env)
                attempted[directory]=digest
                print(datetime.now().isoformat(),directory,'returncode',result.returncode,flush=True)
        write_json(OUTPUT/'status.json',dict(updated_at=datetime.now().isoformat(),verified=done,pending=pending,
                   attempted_verifier_hashes=attempted,status='complete' if not pending else 'running'))
        if not pending:print('ALL OVERNIGHT STUDIES VERIFIED',flush=True);return
        now=datetime.now()
        if now.hour>=5 and now.minute>=35:
            write_json(OUTPUT/'deadline_status.json',dict(at=now.isoformat(),pending=pending,note='Existing training processes remain independently resumable'))
            return
        time.sleep(20)


if __name__=='__main__':main()
