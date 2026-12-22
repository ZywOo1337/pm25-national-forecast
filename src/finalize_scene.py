import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/scene_dependence_v1'
kernel=ctypes.windll.kernel32;kernel.SetThreadExecutionState(0x80000001)
try:
    while not (OUTPUT/'completion.json').exists():time.sleep(20)
    assert json.loads((OUTPUT/'completion.json').read_text())['status']=='complete'
    with (OUTPUT/'verification.log').open('a',encoding='utf-8') as f:
        r=subprocess.run([sys.executable,'-u','src/verify_report_scene.py'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Scene verification failed; inspect verification.log')
    print('Scene verification passed',flush=True)
finally:kernel.SetThreadExecutionState(0x80000000)
