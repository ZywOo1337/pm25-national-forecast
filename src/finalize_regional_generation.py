"""Hold local computer awake during the study, then run verification once."""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/regional_generation_v2'


def main():
    kernel=ctypes.windll.kernel32
    kernel.SetThreadExecutionState(0x80000001)
    try:
        while not (OUTPUT/'completion.json').exists():time.sleep(20)
        assert json.loads((OUTPUT/'completion.json').read_text())['status']=='complete'
        with (OUTPUT/'verification.log').open('a',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-u','src/verify_report_regional_generation_v2.py'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Regional generation verification failed; see verification.log')
        print('Regional generation verification passed',flush=True)
    finally:kernel.SetThreadExecutionState(0x80000000)


if __name__=='__main__':main()
