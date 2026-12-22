"""Sequential memory-bounded processes; hold awake during complete local study."""
import ctypes
import subprocess
import sys
from national_gan import ROOT,stamp,write_json


def main():
    from strong_run_guard_v2 import protect_entry
    if protect_entry():
        return
    output=ROOT/'results/strong_baseline_v1';output.mkdir(exist_ok=True)
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    steps=[['test_strong_baseline.py'],['strong_baseline.py','--stage','cache'],['verify_strong_cache.py'],
        ['strong_baseline.py','--stage','bins'],['strong_baseline.py','--stage','bench'],
        ['strong_baseline.py','--stage','nn'],['strong_baseline.py','--stage','tree'],
        ['strong_baseline.py','--stage','predict'],['verify_report_strong_baseline.py'],['report_strong_summary.py']]
    try:
        for arguments in steps:
            print(stamp()+' PIPELINE '+ ' '.join(arguments),flush=True)
            with (output/'pipeline.log').open('a',encoding='utf8') as log:
                child=subprocess.Popen([sys.executable,'-u',str(ROOT/'src'/arguments[0])]+arguments[1:],cwd=ROOT,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',
                    creationflags=subprocess.CREATE_NO_WINDOW,env=__import__('os').environ|{'PYTHONUTF8':'1'})
                for line in child.stdout:print(line.rstrip(),flush=True);log.write(line);log.flush()
                code=child.wait()
            if code:raise RuntimeError('Failed pipeline step '+arguments[0]+f' exit={code}')
        write_json(output/'pipeline_completion.json',dict(status='complete',finished_at=stamp(),all_steps_passed=True))
        print(stamp()+' STRONG BASELINE PIPELINE COMPLETE',flush=True)
    finally:awake(0x80000000)


if __name__=='__main__':main()
