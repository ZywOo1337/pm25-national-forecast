"""Sequential local processes for a frozen, memory-bounded attribution study."""
import ctypes
import os
import subprocess
import sys
from pathlib import Path
from national_gan import ROOT, fingerprint, write_json, stamp

OUTPUT = ROOT / "results/label_attribution_v1"


def main():
    OUTPUT.mkdir(exist_ok=True)
    awake = ctypes.windll.kernel32.SetThreadExecutionState
    awake(0x80000001)
    try:
        stages = [
            ["test_label_attribution.py"],
            ["label_attribution.py", "--stage", "all"],
            ["verify_report_label_attribution.py"],
        ]
        if (OUTPUT / "pipeline_completion.json").exists():
            # Completed studies only verify their bound outputs; never re-fit.
            stages = [["verify_report_label_attribution.py"]]
        for arguments in stages:
            print(stamp() + " PIPELINE " + " ".join(arguments), flush=True)
            with (OUTPUT / "pipeline.log").open("a", encoding="utf8") as log:
                child = subprocess.Popen(
                    [sys.executable, "-B", "-u", str(ROOT / "src" / arguments[0])] + arguments[1:],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf8",
                    errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
                    env=os.environ | {"PYTHONUTF8": "1"},
                )
                for line in child.stdout:
                    print(line.rstrip(), flush=True)
                    log.write(line)
                    log.flush()
                if child.wait():
                    raise RuntimeError("Pipeline failed; checkpoints retained: " + arguments[0])
        if not (OUTPUT / "pipeline_completion.json").exists():
            write_json(OUTPUT / "pipeline_completion.json",
                       dict(status="complete", finished_at=stamp(),
                            training_source_sha256=fingerprint(ROOT / "src/label_attribution.py"),
                            report_source_sha256=fingerprint(ROOT / "src/verify_report_label_attribution.py"),
                            no_2025_access=True))
        print(stamp() + " LABEL ATTRIBUTION PIPELINE COMPLETE", flush=True)
    finally:
        awake(0x80000000)


if __name__ == "__main__":
    main()
