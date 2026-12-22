"""Bind additive audits, current explanations and protected entry evidence."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote
from strong_run_guard import ROOT, local_path, require, sha256, inventory, verify_inventory

OUTPUT = ROOT / "results/experiment_audit_v1"
COMPLETION = OUTPUT / "completion.json"
REPORT = ROOT / "reports/实验漏洞审计与修复报告_20261011.md"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_components():
    paths, digests = set(), {}

    def check(name, expected):
        path = local_path(ROOT, name)
        paths.add(path)
        if path not in digests:
            digests[path] = sha256(path)
        require(digests[path] == expected, "Audit input/output hash mismatch: " + str(name))

    def component(name):
        path = OUTPUT / name
        paths.add(path)
        return read(path)

    data = component("data_contract/completion.json")
    require(data["status"] == "passed" and data["cohort_rows_fully_audited"] == 2888181, "Data audit incomplete")
    require(data["four_split_key_reconstructions"] and data["four_train_only_normalizers_exact_recomputed"], "Data checks missing")
    require(data["new_2025_national_numeric_access"] is False, "Unexpected new confirmation access")
    for field in ["sources_sha256", "inputs_sha256"]:
        for name, expected in data[field].items():
            check(name, expected)
    for name, expected in data["outputs_sha256"].items():
        check(OUTPUT.relative_to(ROOT) / "data_contract" / name, expected)

    budget = component("training_budget/completion.json")
    require(budget["status"] == "complete" and budget["total_forecasters"] == 24, "Budget supplement incomplete")
    for field in ["sources", "inputs"]:
        for name, expected in budget[field].items():
            check(name, expected)
    for name, expected in budget["outputs"].items():
        check(OUTPUT.relative_to(ROOT) / "training_budget" / name, expected)

    influence = component("influence/verification.json")
    require(influence["status"] == "passed" and influence["primary_metric_rechecks"] == 16 and
            influence["direct_extreme_day_rechecks"] == 24, "Influence checks incomplete")
    require(influence["primary_results_retain_all_observations"] is True, "Primary peaks not retained")
    check("src/audit_prediction_influence.py", influence["source_sha256"])
    for name, expected in influence["outputs"].items():
        check(OUTPUT.relative_to(ROOT) / "influence" / name, expected)
    provenance = component("influence/input_provenance.json")
    for name, expected in provenance["inputs"].items():
        check(name, expected)
    done = component("influence/completion.json")
    check(OUTPUT.relative_to(ROOT) / "influence/verification.json", done["verification_sha256"])

    pre = component("preprocess_guard/completion.json")
    require(pre["status"] == "complete" and pre["stage"] == "verify-only" and pre["source_checks"] == 3811,
            "Source protection verification incomplete")
    require(pre["old_outputs_written"] is False and pre["2025_access"] is False, "Unexpected source mutation/access")
    check("src/safe_national_preprocess.py", pre["source_sha256"])
    check(OUTPUT.relative_to(ROOT) / "preprocess_guard/verification.json", pre["verification_sha256"])
    pre_details = component("preprocess_guard/verification.json")
    for name, expected in pre_details["legacy_source_sha256"].items():
        check(Path("src") / name, expected)
    for name, expected in pre_details["sources"]["manifest_sha256"].items():
        check(Path("data/national_v1") / name, expected)
    for row in pre_details["processed_current_snapshots"]:
        check(Path("data/national_v1") / row["file"], row["sha256"])

    entry = component("strong_entry_verification_v2.json")
    require(entry["status"] == "passed" and entry["protected_files"] == 306 and
            entry["all_protected_mtimes_unchanged"] and entry["no_training_or_prediction_rewrite"],
            "Protected entry verification missing")
    check(OUTPUT.relative_to(ROOT) / "strong_integrity_manifest_v2.json", entry["seal_sha256"])
    sealed = component("strong_integrity_manifest_v2.json")
    require(sealed["first_exposure_proof"] is False, "Post-hoc seal misrepresented")
    # Already tested by the real protected entry; bind its inputs without model loading.
    for name, record in sealed["files"].items():
        check(name, record["sha256"])

    links = []
    for label, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", REPORT.read_text(encoding="utf8")):
        if "://" in target or target.startswith("#"):
            continue
        resolved = (REPORT.parent / unquote(target.split("#")[0].strip("<>"))).resolve()
        require(resolved.is_relative_to(ROOT) and resolved.is_file(), "Missing report link: " + target)
        links.append({"label": label, "target": resolved.relative_to(ROOT).as_posix()})
    tasks = read(ROOT / ".vscode/tasks.json")
    require(any(t["label"] == "PM25: verify national source SHA and processed structure" for t in tasks["tasks"]),
            "Safe preprocessing task missing")
    paths.update(p for p in OUTPUT.rglob("*") if p.is_file() and p != COMPLETION)
    paths.update(ROOT / name for name in [
        "src/verify_experiment_audit.py", "src/test_safe_national_preprocess.py",
        "run_national_preprocess.ps1", ".vscode/tasks.json", "README.md",
        "STRONG_AGENT_STATE.md", "CONFIRMATION_BOUNDARY_AMENDMENT.md"])
    paths.add(REPORT)
    return paths, links


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if not args.finalize:
        require(COMPLETION.exists(), "Audit has not been finalized")
        value = read(COMPLETION)
        verify_inventory(ROOT, value["files"])
        print("PASS completed additive audit integrity", len(value["files"]), "files; read-only")
        return
    require(not COMPLETION.exists(), "Completed audit cannot be overwritten; use a new version")
    paths, links = check_components()
    value = dict(
        status="complete", completed_at=datetime.now().astimezone().isoformat(),
        report=REPORT.relative_to(ROOT).as_posix(), report_links=links,
        data_rows_audited=2888181, fixed_training_stations=1172, budget_models=24,
        primary_metric_rechecks=16, direct_extreme_day_rechecks=24,
        raw_source_sha_checks=3811, derived_historical_numerical_binding_certified=False,
        new_predictor_fits=0, old_model_prediction_score_changes=False,
        new_nationwide_2025_numeric_access=False, old_city_pilot_exposure_through="2025-02-28",
        confirmation_primary_target_dates=["2025-03-01", "2025-12-31"],
        whole_final_method_frozen=False, first_exposure_proof=False,
        files=inventory(ROOT, paths),
    )
    with COMPLETION.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("AUDIT COMPLETE", len(value["files"]), "bound files;", len(links), "report links passed")


if __name__ == "__main__":
    main()
