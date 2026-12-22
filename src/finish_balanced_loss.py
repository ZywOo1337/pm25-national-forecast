"""Wait for this local batch, then execute replay and frozen mixture sequentially."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
import psutil
from national_gan import ROOT, write_json, stamp


def main():
    output=ROOT/'results/balanced_loss_v1';awake=ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001);deadline=time.monotonic()+3600
    try:
        print(stamp()+' finisher waiting for 12 fixed BMC forecasters',flush=True)
        while not (output/'completion.json').exists():
            assert time.monotonic()<deadline,'BMC batch did not complete within one hour'
            workers=[]
            for process in psutil.process_iter(['pid','cmdline']):
                try:
                    args=process.info['cmdline'] or []
                    if any(str(arg).replace('\\','/').endswith('/balanced_loss.py') for arg in args):workers.append(process.pid)
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            assert workers,'BMC training process exited without completion; inspect main output'
            time.sleep(10)
        assert json.loads((output/'completion.json').read_text())['status']=='complete'
        for name in ['verify_report_balanced_loss.py','balanced_mix.py']:
            print(stamp()+' starting '+name,flush=True)
            with (output/'finish.log').open('a',encoding='utf8') as log:
                process=subprocess.Popen([sys.executable,'-u',str(ROOT/'src'/name)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    encoding='utf8',errors='replace',creationflags=subprocess.CREATE_NO_WINDOW)
                for line in process.stdout:print(line.rstrip(),flush=True);log.write(line);log.flush()
                code=process.wait()
            assert code==0,f'{name} exited {code}'
        write_json(output/'pipeline_completion.json',dict(status='complete',finished_at=stamp(),training_replay_and_mixture_complete=True))
        print(stamp()+' BALANCED PIPELINE COMPLETE',flush=True)
    finally:awake(0x80000000)


if __name__=='__main__':main()
