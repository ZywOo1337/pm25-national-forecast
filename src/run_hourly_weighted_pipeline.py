"""Sequential weighted extension; completed reports verify without rewrites."""
import ctypes
import os
import subprocess
import sys
from national_gan import ROOT, write_json, stamp, fingerprint

OUTPUT=ROOT/"results/hourly_weighted_v1"


def run_step(args, record=True):
    child=subprocess.Popen([sys.executable,"-B","-u",str(ROOT/"src"/args[0])]+args[1:],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8",errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW,env=os.environ|{"PYTHONUTF8":"1"})
    handle=(OUTPUT/"pipeline.log").open("a",encoding="utf8") if record else None
    try:
        for line in child.stdout:
            print(line.rstrip(),flush=True)
            if handle:handle.write(line);handle.flush()
        if child.wait():raise RuntimeError("Step failed; checkpoints retained: "+args[0])
    finally:
        if handle:handle.close()


def main():
    if (OUTPUT/"pipeline_completion.json").exists():
        run_step(["verify_report_hourly_weighted.py"],record=False)
        return
    OUTPUT.mkdir(exist_ok=True)
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:
        for args in [["test_hourly_weighted_control.py"],["hourly_weighted_control.py","--stage","all"],
                     ["verify_report_hourly_weighted.py"]]:
            print(stamp()+" PIPELINE "+" ".join(args),flush=True);run_step(args)
        write_json(OUTPUT/"pipeline_completion.json",dict(status="complete",finished_at=stamp(),new_forecasters=9,
                   no_2025_access=True,training_source_sha256=fingerprint(ROOT/"src/hourly_weighted_control.py")))
        print("HOURLY WEIGHTED PIPELINE COMPLETE",flush=True)
    finally:awake(0x80000000)


if __name__=="__main__":main()
