"""Read-only protection for completed strong studies; no model/data imports.

The audit seal is captured after completion, not evidence of first exposure.
Use a new recovery protocol for partially trained locked directories.
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/strong_baseline_v1"
SEAL = ROOT / "results/experiment_audit_v1/strong_integrity_manifest.json"
METHODS = ["MLP_MSE", "MLP_W2", "TCN_MSE", "TCN_W2", "LGBM_MSE", "LGBM_W2"]
SPLITS = ["validation", "development_test", "development_2024"]


class IntegrityError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def local_path(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    require(path.is_relative_to(root), "Path escapes project: " + str(name))
    require(path.is_file(), "Missing required file: " + str(path))
    return path


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_marker(root, marker_name, checkpoint_name):
    """Reject a complete JSON without an actual matching model and history."""
    marker_path = local_path(root, marker_name)
    info = read_json(marker_path)
    require(info.get("status") == "complete", "Model is incomplete: " + marker_name)
    cp = local_path(root, checkpoint_name)
    require(sha256(cp) == info.get("checkpoint_sha256"), "Checkpoint hash mismatch: " + checkpoint_name)
    history_path = local_path(root, str(Path(marker_name).with_suffix("")) + "_history.csv")
    with history_path.open(encoding="utf8", newline="") as stream:
        history = list(csv.DictReader(stream))
    column = "round" if checkpoint_name.endswith(".txt") else "epoch"
    steps = [int(row[column]) for row in history]
    require(steps == list(range(1, len(steps) + 1)) and bool(steps), "Invalid history sequence")
    best, best_step = float("inf"), 0
    for row in history:
        current = float(row["selection_score"])
        require(math.isfinite(current), "Non-finite validation score")
        if current < best - .001:
            best, best_step = current, int(row[column])
    require(best_step == info.get("best_round", info.get("best_epoch")), "Best step mismatch")
    require(len(history) == info.get("rounds_run", info.get("epochs_run")), "History length mismatch")
    return info, best_step


def inventory(root, paths):
    return {str(p.relative_to(root).as_posix()): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(set(paths))}


def verify_inventory(root, files):
    for name, record in files.items():
        path = local_path(root, name)
        require(path.stat().st_size == record["bytes"], "Size mismatch: " + name)
        require(sha256(path) == record["sha256"], "Content mismatch: " + name)


def validate_completed(root=ROOT, run=RUN):
    """Check existing provenance without fitting, model loading or any writes."""
    paths = set()
    digests = {}

    def file(name):
        path = local_path(root, name)
        paths.add(path)
        return path

    def digest(path):
        if path not in digests:
            digests[path] = sha256(path)
        return digests[path]

    def check(name, expected):
        path = file(name)
        require(digest(path) == expected, "Hash mismatch: " + str(name))
        return path

    def record(name, status):
        value = read_json(file(run.relative_to(root) / name))
        require(value.get("status") == status, "Invalid completion status: " + name)
        return value

    for name in ["completion.json", "pipeline_completion.json", "nn_completion.json", "tree_completion.json"]:
        record(name, "complete")
    verification = record("verification.json", "passed")
    require(len(verification.get("full_prediction_replays", [])) == 54, "Missing full prediction replays")
    lock_path = file(run.relative_to(root) / "protocol_lock.json")
    lock = read_json(lock_path)
    require(lock["methods"] == METHODS and lock["seeds"] == [42, 123, 2026], "Unexpected fixed model grid")
    for name, expected in {**lock["sources"], **lock["inputs"]}.items():
        check(name, expected)
    selection = read_json(file(run.relative_to(root) / "selection.json"))
    require(selection["protocol_sha256"] == digest(lock_path), "Selection protocol mismatch")
    choices = {(v["method"], v["seed"]): v for v in selection["choices"]}
    require(set(choices) == {(m, s) for m in METHODS for s in lock["seeds"]}, "Selection grid mismatch")
    for method, seed in choices:
        stem = run.relative_to(root) / (method + "_" + str(seed))
        suffix = ".txt" if method.startswith("LGBM") else ".pt"
        info, best_step = verify_marker(root, str(stem) + ".json", str(stem) + suffix)
        choice = choices[(method, seed)]
        require(info["checkpoint_sha256"] == choice["checkpoint_sha256"], "Selection model mismatch")
        require(info["validation"] == choice["validation"] and best_step == choice["best_step"], "Selection score mismatch")
        for split in SPLITS:
            file(str(stem) + "_" + split + ".parquet")
    reuse = read_json(file(run.relative_to(root) / "reuse_provenance.json"))
    for row in reuse:
        check(row["source"], row["sha256"])
    cache_path = file(run.relative_to(root) / "cache/completion.json")
    cache = read_json(cache_path)
    require(cache["status"] == "complete" and len(cache["sha256"]) == 16, "Incomplete cache")
    for name, expected in cache["sha256"].items():
        check(run.relative_to(root) / "cache" / name, expected)
    bins = read_json(file(run.relative_to(root) / "cache/bins.json"))
    require(bins["fit_split"] == "train" and bins["validation_bins_reference"] == "train", "Invalid bin fitting scope")
    for name, expected in bins["sha256"].items():
        check(run.relative_to(root) / "cache" / name, expected)
    cache_check = record("cache_verification.json", "passed")
    require(cache_check["cache_completion_sha256"] == digest(cache_path), "Cache verification linkage mismatch")
    report = record("report_completion.json", "complete")
    check(report["report"], report["sha256"])
    check(run.relative_to(root) / "metrics.csv", report["metrics_sha256"])
    check("src/verify_report_strong_baseline.py", report["report_source_sha256"])
    report_lock = read_json(file(run.relative_to(root) / "report_lock.json"))
    for name, expected in report_lock.items():
        check(name, expected)
    summary = record("summary_completion.json", "complete")
    check(summary["report"], summary["report_sha256"])
    check("src/report_strong_summary.py", summary["source_sha256"])
    # Include every model, prediction, plot, log and completion artifact in this run.
    paths.update(p.resolve() for p in run.rglob("*") if p.is_file())
    paths.update(file(p) for p in ["src/strong_run_guard.py", "src/run_strong_pipeline.py", "run_strong_baseline.ps1"])
    return paths


def seal_completed():
    require(not SEAL.exists(), "Audit seal already exists; it cannot be renewed in place")
    paths = validate_completed()
    value = {
        "schema": 1, "status": "sealed_after_completion",
        "captured_at": datetime.now().astimezone().isoformat(),
        "scope": "Existing completed development study; accidental-change protection",
        "first_exposure_proof": False,
        "exposure": "2023/2024 development already viewed; old city pilot exposed 2025-01/02; new nationwide 2025 concentrations unparsed",
        "run_directory": RUN.relative_to(ROOT).as_posix(),
        "files": inventory(ROOT, paths),
        "run_files": sorted(p.relative_to(ROOT).as_posix() for p in RUN.rglob("*") if p.is_file()),
    }
    SEAL.parent.mkdir(parents=True, exist_ok=True)
    with SEAL.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("SEALED AFTER COMPLETION", len(value["files"]), "files; no old artifacts overwritten", flush=True)


def verify_completed():
    require(SEAL.exists(), "Missing audit seal; run strong_run_guard.py --seal once after independent verification")
    value = read_json(SEAL)
    require(value.get("status") == "sealed_after_completion", "Invalid audit seal")
    require(value["run_directory"] == RUN.relative_to(ROOT).as_posix(), "Wrong sealed output directory")
    current = sorted(p.relative_to(ROOT).as_posix() for p in RUN.rglob("*") if p.is_file())
    require(current == value["run_files"], "Completed run file inventory changed")
    verify_inventory(ROOT, value["files"])
    print("PASS completed study integrity:", len(value["files"]), "files; read-only exit, no training/prediction/report rewrite", flush=True)


def protect_entry():
    if (RUN / "completion.json").exists() or (RUN / "selection.json").exists():
        verify_completed()
        return True
    if RUN.exists() and any(RUN.glob("*_history.csv")):
        raise IntegrityError("Partially trained locked study: automatic reuse refused; use a reviewed recovery protocol")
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
