"""Fail-closed entry, including missing/moved sealed runs and partial fits."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from strong_run_guard import ROOT, RUN, SEAL as PREVIOUS_SEAL
from strong_run_guard import IntegrityError, require, read_json, sha256, inventory, verify_inventory, validate_completed

SEAL = ROOT / "results/experiment_audit_v1/strong_integrity_manifest_v2.json"
AMENDMENT = ROOT / "results/experiment_audit_v1/entry_guard_amendment.json"


def seal_completed():
    require(not SEAL.exists(), "V2 seal already exists; never renew a completed seal in place")
    require(PREVIOUS_SEAL.exists(), "Missing retained V1 audit evidence")
    previous = read_json(PREVIOUS_SEAL)
    amendment = read_json(AMENDMENT)
    require(sha256(PREVIOUS_SEAL) == amendment["prior_seal_sha256"], "Previous seal changed")
    pipeline = "src/run_strong_pipeline.py"
    require(previous["files"][pipeline]["sha256"] == amendment["before_pipeline_sha256"], "Wrong amended source baseline")
    require(sha256(ROOT / pipeline) == amendment["after_pipeline_sha256"], "Amended source changed")
    # Only the reviewed entry import may differ from the retained first audit seal.
    verify_inventory(ROOT, {p: v for p, v in previous["files"].items() if p != pipeline})
    paths = validate_completed()
    paths.update([PREVIOUS_SEAL, AMENDMENT, ROOT / "src/strong_run_guard_v2.py",
                  ROOT / "src/test_strong_run_guard_v2.py", ROOT / "src/test_strong_run_guard.py"])
    value = dict(
        schema=2, status="sealed_after_completion", captured_at=datetime.now().astimezone().isoformat(),
        scope="Completed development study; V2 entry fix; accidental-change protection",
        first_exposure_proof=False,
        previous_seal_sha256=sha256(PREVIOUS_SEAL), amendment_sha256=sha256(AMENDMENT),
        exposure=previous["exposure"], run_directory=RUN.relative_to(ROOT).as_posix(),
        files=inventory(ROOT, paths),
        run_files=sorted(p.relative_to(ROOT).as_posix() for p in RUN.rglob("*") if p.is_file()),
    )
    with SEAL.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("SEALED V2 AFTER COMPLETION", len(value["files"]), "files; retained V1 evidence", flush=True)


def verify_completed():
    require(SEAL.exists(), "Missing V2 seal: automatic training/prediction is refused")
    require(RUN.is_dir(), "Sealed run directory is missing/moved: automatic recreation is refused")
    value = read_json(SEAL)
    require(value.get("schema") == 2 and value.get("status") == "sealed_after_completion", "Invalid V2 seal")
    require(value["run_directory"] == RUN.relative_to(ROOT).as_posix(), "Wrong sealed directory")
    current = sorted(p.relative_to(ROOT).as_posix() for p in RUN.rglob("*") if p.is_file())
    require(current == value["run_files"], "Completed run file inventory changed")
    verify_inventory(ROOT, value["files"])
    print("PASS V2 integrity:", len(value["files"]), "files; read-only exit, no artifact rewrite", flush=True)


def fit_footprints():
    if not RUN.is_dir():
        return []
    markers = ["completion.json", "selection.json", "nn_completion.json", "tree_completion.json", "pipeline_completion.json"]
    footprints = [RUN / name for name in markers if (RUN / name).exists()]
    for pattern in ["*.pt", "*.txt", "*_history.csv", "*_42.json", "*_123.json", "*_2026.json"]:
        footprints.extend(RUN.glob(pattern))
    return footprints


def protect_entry():
    # A retained seal forbids a fallback to fresh fitting even when RUN disappeared.
    if SEAL.exists() or PREVIOUS_SEAL.exists():
        verify_completed()
        return True
    require(not fit_footprints(), "Partially fitted locked run: automatic reuse refused; separate recovery protocol required")
    # A brand-new or cache-only study may enter its original fixed preparation path.
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.seal:
        seal_completed()
    else:
        verify_completed()


if __name__ == "__main__":
    main()
