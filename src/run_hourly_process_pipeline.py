"""Sequential past-hour preparation, independent checking, fits and reporting."""
import ctypes
import os
import subprocess
import sys
from national_gan import ROOT, write_json, stamp, fingerprint

OUTPUT = ROOT / "results/hourly_process_v1"
FEATURES = ROOT / "data/hourly_process_v1"


def child(arguments, record_log=True):
    command = [sys.executable, "-B", "-u", str(ROOT / "src" / arguments[0])] + arguments[1:]
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding="utf8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
                               env=os.environ | {"PYTHONUTF8": "1"})
    if record_log:
        handle = (OUTPUT / "pipeline.log").open("a", encoding="utf8")
    else:
        handle = None
    try:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
            if handle is not None:
                handle.write(line)
                handle.flush()
        if process.wait():
            raise RuntimeError("Failed step; partial files/checkpoints retained: " + arguments[0])
    finally:
        if handle is not None:
            handle.close()


def main():
    if (OUTPUT / "pipeline_completion.json").exists():
        child(["verify_report_hourly_process.py"], record_log=False)
        print("READ-ONLY completed hourly pipeline integrity passed", flush=True)
        return
    OUTPUT.mkdir(exist_ok=True)
    awake = ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001)
    try:
        stages = []
        if not (FEATURES / "completion.json").exists():
            stages.append(["hourly_process_features.py"])
        if not (FEATURES / "verification.json").exists():
            stages.append(["verify_hourly_process_data.py"])
        stages += [["test_hourly_process.py"], ["benchmark_hourly_process.py"],
                   ["hourly_process.py", "--stage", "all"], ["verify_report_hourly_process.py"]]
        for arguments in stages:
            print(stamp() + " PIPELINE " + " ".join(arguments), flush=True)
            child(arguments)
        write_json(OUTPUT / "pipeline_completion.json", dict(status="complete", finished_at=stamp(),
                   no_2025_access=True, new_forecasters=9,
                   model_source_sha256=fingerprint(ROOT / "src/hourly_process.py"),
                   report_source_sha256=fingerprint(ROOT / "src/verify_report_hourly_process.py")))
        print(stamp() + " HOURLY PROCESS PIPELINE COMPLETE", flush=True)
    finally:
        awake(0x80000000)


if __name__ == "__main__":
    main()
