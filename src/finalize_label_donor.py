"""Independent completion watcher for the supplemental non-GAN controls."""
from datetime import datetime
import os
import subprocess
import sys
import time
from national_gan import ROOT

def main():
    output=ROOT/'results/night_label_donor_v1'
    deadline=datetime.now().replace(hour=5,minute=35,second=0,microsecond=0)
    while not (output/'completion.json').exists():
        if datetime.now()>=deadline:raise RuntimeError('Supplemental donor fits did not finish before overnight verification deadline')
        time.sleep(20)
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    with (output/'verification.log').open('w',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'src/verify_report_label_donor.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
    if result.returncode:raise RuntimeError('Donor verification failed; see verification.log')
    print('SUPPLEMENTAL LABEL DONORS VERIFIED',flush=True)

if __name__=='__main__':main()
