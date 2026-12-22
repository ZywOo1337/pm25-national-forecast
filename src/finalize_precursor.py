"""Supervise feature/training completion and run independent precursor verification."""
import os
import subprocess
import sys
import time
from national_gan import ROOT

def run(script,output):
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONWARNINGS']='ignore::DeprecationWarning'
    with output.open('w',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'src'/script)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{script} failed; see {output}')

def main():
    while not (ROOT/'data/precursor_information_v1/completion.json').exists():time.sleep(20)
    out=ROOT/'results/precursor_information_v1';out.mkdir(exist_ok=True)
    run('audit_precursor_training.py',out/'training_audit.log')
    while not (out/'completion.json').exists():time.sleep(20)
    run('verify_report_precursor.py',out/'verification.log')
    print('PRECURSOR AUDIT, MODELS AND REPORT VERIFIED',flush=True)

if __name__=='__main__':main()
