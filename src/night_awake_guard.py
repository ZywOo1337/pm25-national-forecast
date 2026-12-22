"""Hold only system sleep while an authorized overnight run is active; do not hold display."""
import ctypes
import time
from datetime import datetime
from zoneinfo import ZoneInfo


if __name__=='__main__':
    deadline=datetime(2026,10,10,5,43,tzinfo=ZoneInfo('Asia/Shanghai'))
    api=ctypes.windll.kernel32.SetThreadExecutionState
    try:
        if not api(0x80000000|0x00000001):raise OSError('Cannot hold system awake')
        print('System sleep held for authorized overnight run; display sleep unchanged; release at05:43 Shanghai.',flush=True)
        while datetime.now(ZoneInfo('Asia/Shanghai'))<deadline:time.sleep(30)
    finally:
        api(0x80000000)
        print('Overnight system-sleep hold released.',flush=True)
