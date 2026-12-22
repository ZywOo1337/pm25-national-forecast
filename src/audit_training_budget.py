"""Read-only budget audit for 18 strong baselines and six frozen LSTM references.

Only completed training/2022-validation metadata are parsed.  Forecasts, raw
concentrations, and 2025 data are never loaded.  Outputs live in the audit
subdirectory; the completed study and its locked sources remain unchanged.
"""
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pyarrow.parquet import ParquetFile

ROOT = Path(__file__).resolve().parents[1]
STRONG = ROOT / "results/strong_baseline_v1"
OUTPUT = ROOT / "results/experiment_audit_v1/training_budget"
REFERENCES = {
    "LSTM_MSE": (ROOT / "results/precursor_information_v1", "REGION"),
    "LSTM_W2": (ROOT / "results/regional_generation_v2", "REGION_W2"),
}
BATCH_SIZE = 2048
MIN_DELTA = 0.001


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def history_rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def accepted_best(history, step_column):
    best, step = math.inf, 0
    for row in history:
        value = float(row["selection_score"])
        assert math.isfinite(value)
        if value < best - MIN_DELTA:
            best, step = value, int(row[step_column])
    return best, step


def verify_existing():
    completion = read_json(OUTPUT / "completion.json")
    assert completion["status"] == "complete" and completion["total_forecasters"] == 24
    for name, expected in completion["sources"].items():
        assert digest(ROOT / name) == expected, f"Changed audit/source: {name}"
    for name, expected in completion["inputs"].items():
        assert digest(ROOT / name) == expected, f"Changed audit input: {name}"
    for name, expected in completion["outputs"].items():
        assert digest(OUTPUT / name) == expected, f"Changed audit result: {name}"
    records = read_json(OUTPUT / "training_budget.json")
    assert len(records) == len({(r["kind"], r["seed"]) for r in records}) == 24
    assert sum(r["reused_reference"] for r in records) == 6
    assert all(r["training_seconds"] is None for r in records if r["reused_reference"])
    with (OUTPUT / "training_budget.csv").open(encoding="utf8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 24
    print("Budget audit verified: 24 forecasters, six references; no output overwritten.")


def main():
    if (OUTPUT / "completion.json").exists():
        verify_existing()
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = read_json(STRONG / "protocol_lock.json")
    protocol_inputs = {name.replace("\\", "/"): value for name, value in protocol["inputs"].items()}
    selection = read_json(STRONG / "selection.json")
    assert selection["protocol_sha256"] == digest(STRONG / "protocol_lock.json")
    assert read_json(STRONG / "completion.json")["new_forecasters"] == 18
    assert read_json(STRONG / "verification.json")["status"] == "passed"
    assert protocol["nn_max_epochs"] == 30
    assert protocol["tree_max_rounds"] == 500 and protocol["tree_patience"] == 75
    sources = {relative(Path(__file__).resolve()): digest(Path(__file__))}
    for name, expected in protocol["sources"].items():
        assert digest(ROOT / name) == expected, f"Changed locked source: {name}"
        sources[name] = expected
    inputs = {}

    def remember(path):
        inputs[relative(path)] = digest(path)

    for name in ["protocol_lock.json", "selection.json", "completion.json", "verification.json"]:
        remember(STRONG / name)
    choices = {(v["method"], v["seed"]): v for v in selection["choices"]}
    jobs = [(m, STRONG, m, False) for m in protocol["methods"]]
    jobs += [(m, p, original, True) for m, (p, original) in REFERENCES.items()]
    records, trees = [], []
    for kind, directory, original, reused in jobs:
        for seed in protocol["seeds"]:
            marker = directory / f"{original}_{seed}.json"
            history_path = directory / f"{original}_{seed}_history.csv"
            remember(marker)
            remember(history_path)
            info, history = read_json(marker), history_rows(history_path)
            assert info["status"] == "complete" and info["method"] == original and info["seed"] == seed
            assert info["all_real_rows"] == 1992472 and info["n_extra"] == 0
            if reused:
                for path in [marker, history_path]:
                    assert digest(path) == protocol_inputs[relative(path)]
            else:
                choice = choices[(kind, seed)]
                assert choice["validation"] == info["validation"]
                assert choice["checkpoint_sha256"] == info["checkpoint_sha256"]
            tree = kind.startswith("LGBM")
            column = "round" if tree else "epoch"
            steps = int(info["rounds_run"] if tree else info["epochs_run"])
            best_step = int(info["best_round"] if tree else info["best_epoch"])
            assert len(history) == steps
            assert [int(row[column]) for row in history] == list(range(1, steps + 1))
            accepted_score, accepted_step = accepted_best(history, column)
            assert accepted_step == best_step
            assert math.isclose(accepted_score, info["validation"]["selection_score"], rel_tol=1e-6)
            if not reused:
                assert choices[(kind, seed)]["best_step"] == best_step
            limit, patience, minimum = (500, 75, 100) if tree else (30, 8, 10)
            at_cap = steps == limit
            patience_met = steps >= minimum and steps - best_step >= patience
            assert at_cap or patience_met
            reason = (
                "maximum_steps_and_patience" if at_cap and patience_met else
                "maximum_rounds" if at_cap and tree else
                "maximum_epochs" if at_cap else "validation_patience"
            )
            minimum_row = min(history, key=lambda row: float(row["selection_score"]))
            records.append(dict(
                kind=kind, seed=seed, reused_reference=reused,
                source_metadata=relative(marker), source_history=relative(history_path),
                step_unit="boost_round" if tree else "epoch",
                steps_run=steps, accepted_best_step=best_step,
                maximum_steps=limit, minimum_steps=minimum, patience_steps=patience,
                steps_since_accepted_best=steps - best_step,
                stop_reason=reason, cap_reached=at_cap, patience_satisfied=patience_met,
                optimizer_steps=None if tree else math.ceil(info["all_real_rows"] / BATCH_SIZE) * steps,
                neural_parameter_count=None if tree else info["parameter_count"],
                tree_count=info.get("tree_count"), leaf_count=info.get("leaf_count"),
                n_real=info["all_real_rows"], n_extra=info["n_extra"],
                training_seconds=info.get("training_seconds"),
                training_seconds_scope="not_recorded" if info.get("training_seconds") is None else "fit_call_wall_clock",
                recorded_epoch_or_round_seconds_sum=sum(float(row["seconds"]) for row in history),
                sampled_peak_rss_bytes=info.get("sampled_peak_rss_bytes"),
                peak_gpu_bytes=info.get("peak_gpu_bytes"),
                best_validation_selection_score=accepted_score,
                history_min_selection_score=float(minimum_row["selection_score"]),
                history_min_step=int(minimum_row[column]),
                accepted_checkpoint_minus_history_min=accepted_score - float(minimum_row["selection_score"]),
            ))
            if tree:
                first, last = history[-101], history[-1]
                assert steps >= 101
                trees.append(dict(
                    kind=kind, seed=seed, rounds_run=steps, accepted_best_round=best_step,
                    cap_reached=at_cap, rounds_since_accepted_best=steps - best_step,
                    required_patience=patience,
                    last_100_start_round=int(first["round"]), last_100_end_round=int(last["round"]),
                    last_100_start_selection_score=float(first["selection_score"]),
                    final_selection_score=float(last["selection_score"]),
                    last_100_delta_selection_score=float(last["selection_score"]) - float(first["selection_score"]),
                    improvement_min_delta=MIN_DELTA,
                    history_min_round=int(minimum_row["round"]),
                ))
    assert len(records) == 24 and len(trees) == 6
    assert sum(r["reused_reference"] for r in records) == 6
    assert all(r["training_seconds"] is None for r in records if r["reused_reference"])
    # Parquet footer row count only: no concentration or forecast values loaded.
    high_pool = ROOT / "results/regional_generation_v2/cache/high_context.parquet"
    remember(high_pool)
    n_high = ParquetFile(high_pool).metadata.num_rows
    n_train = records[0]["n_real"]
    assert n_high == 243074
    mean_weight = 1 + n_high / n_train
    normalization = dict(
        train_rows=n_train, train_high_rows=n_high,
        high_count_source=relative(high_pool),
        high_count_source_read="Parquet footer row count of the previously verified TRAIN-only high context pool",
        high_count_scope="inherits prior pool membership verification; labels not reclassified by this metadata audit",
        strict_high_threshold=75, high_weight=2, other_weight=1,
        raw_train_mean_weight=mean_weight,
        nn_implementation="sum(w * squared_error) / sum(w) within each mini-batch",
        tree_implementation="native unnormalized sample weights 1/2",
        tree_lambda_l2=protocol["tree_params"]["lambda_l2"],
        tree_effective_lambda_l2_if_weights_divided_by_global_mean=protocol["tree_params"]["lambda_l2"] / mean_weight,
        algebra="Scaling all weights by 1/c while retaining lambda multiplies effective regularization by c; the existing raw-weight fit corresponds to normalized weights with lambda/c.",
        interpretation="This is a declared implementation difference, not a demonstrated cause of poorer tree forecasts. Mini-batch NN normalization and native tree optimization are not identical.",
        limitation="No new forecasts, convergence extension, weight grid, or model ranking is performed.",
    )
    write_json(OUTPUT / "training_budget.json", records)
    write_csv(OUTPUT / "training_budget.csv", records)
    write_json(OUTPUT / "tree_cap_evidence.json", trees)
    write_csv(OUTPUT / "tree_cap_evidence.csv", trees)
    write_json(OUTPUT / "weight_normalization.json", normalization)
    notes = dict(
        scope="24-model metadata budget supplement; original locked results are unchanged",
        new_forecasters=18, reused_lstm_references=6,
        missing_wall_clock_policy="Six reused LSTM fit-call wall-clock times were not recorded and remain JSON null/CSV blank. Epoch timing sums are separate measurements, not substituted fit-call time.",
        cap_summary={"tree_fits": 6, "tree_fits_at_500_rounds": sum(r["cap_reached"] for r in trees)},
        convergence_interpretation="Five tree fits reach the fixed round limit. This does not establish sufficient convergence or justify a development-period hyperparameter search.",
        accepted_best_semantics="Checkpoint updates require score decrease >0.001. Accepted best can differ from the exact history argmin by less than 0.001; both are reported.",
        comparability="Common cohort and input information do not imply equal capacity, optimizer, early-stop candidate count, or total compute.",
        timing_scope="Per-epoch/round seconds and fit-call seconds have different boundaries; cross-architecture time is descriptive.",
        no_2025_access=True,
    )
    write_json(OUTPUT / "budget_notes.json", notes)
    outputs = {p.name: digest(p) for p in OUTPUT.iterdir() if p.is_file() and p.suffix in [".csv", ".json"]}
    write_json(OUTPUT / "completion.json", dict(
        status="complete", finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        total_forecasters=24, new_forecasters=18, reused_forecasters=6,
        numeric_2025_or_development_data_read=False, metadata_only=True,
        sources=sources, inputs=inputs, outputs=outputs,
    ))
    verify_existing()


if __name__ == "__main__":
    main()
