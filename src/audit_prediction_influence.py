"""Development-only day and severe-event influence; no training or 2025 inputs.

Primary scores retain every observation. Leave-one-calendar-day-out results are
diagnostics of concentration of evidence, not alternative performance estimates.
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/strong_baseline_v1"
OUTPUT = ROOT / "results/experiment_audit_v1/influence"
METHODS = [
    "LSTM_MSE", "LSTM_W2", "MLP_MSE", "MLP_W2",
    "TCN_MSE", "TCN_W2", "LGBM_MSE", "LGBM_W2",
]
SPLITS = ["development_test", "development_2024"]
PAIRS = [
    ("TCN_W2", "LSTM_W2"),
    ("LGBM_MSE", "LSTM_MSE"),
    ("LGBM_W2", "LSTM_W2"),
]


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf8",
    )


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def rmse(sse, n):
    return np.sqrt(np.asarray(sse, dtype="float64") / np.asarray(n, dtype="float64"))


def strict_sign(value):
    a = np.asarray(value)
    return np.where(a > 1e-12, 1, np.where(a < -1e-12, -1, 0))


def compute_day_table(frame):
    """Add complete calendar, keeping empty days and grouping all stations."""
    y = frame.y.to_numpy(dtype="float64")
    squared = (frame.prediction.to_numpy(dtype="float64") - y) ** 2
    high = y > 75
    row = pd.DataFrame({
        "target_date": pd.to_datetime(frame.target_date),
        "n_overall": np.ones(len(y), dtype="int64"),
        "n_high": high.astype("int64"),
        "sse_overall": squared,
        "sse_high": np.where(high, squared, 0),
    })
    calendar = pd.date_range(row.target_date.min(), row.target_date.max(), freq="D")
    day = row.groupby("target_date").sum().reindex(calendar, fill_value=0)
    day.index.name = "target_date"
    for group in ["overall", "high"]:
        n = int(day[f"n_{group}"].sum())
        sse = float(day[f"sse_{group}"].sum())
        assert n > 0 and sse > 0
        remaining_n = n - day[f"n_{group}"].to_numpy()
        assert (remaining_n > 0).all(), "Cannot delete the sole eligible date"
        primary = float(rmse(sse, n))
        remaining_sse = np.maximum(sse - day[f"sse_{group}"].to_numpy(), 0)
        day[f"primary_rmse_{group}"] = primary
        day[f"leave_day_out_rmse_{group}"] = rmse(remaining_sse, remaining_n)
        day[f"change_vs_primary_rmse_{group}"] = (
            day[f"leave_day_out_rmse_{group}"] - primary
        )
        day[f"day_sse_share_{group}"] = day[f"sse_{group}"] / sse
        np.testing.assert_allclose(day[f"day_sse_share_{group}"].sum(), 1)
        np.testing.assert_allclose(primary, np.sqrt(squared[high if group == "high" else np.ones(len(y), bool)].mean()))
    return day.reset_index()


def check_reference_metrics(method, split, day, expected):
    r = expected.loc[
        expected.kind.eq(method) & expected.seed.eq("ensemble") & expected.split.eq(split)
    ]
    assert len(r) == 1
    r = r.iloc[0]
    for group, metric in [("overall", "RMSE"), ("high", "RMSE_high")]:
        np.testing.assert_allclose(day[f"primary_rmse_{group}"].iloc[0], r[metric], rtol=1e-12, atol=1e-12)
    assert day.n_overall.sum() == r["n"] and day.n_high.sum() == r["n_high"]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = [
        SOURCE / "verification.json", SOURCE / "selection.json", SOURCE / "protocol_lock.json",
        SOURCE / "metrics.csv", ROOT / "data/precursor_information_v1/cohort.parquet",
        ROOT / "data/national_v1/pollutant_daily.npy",
        ROOT / "data/monitor_confirmation_v1/hour_features.npy",
    ]
    paths += [SOURCE / f"{m}_ensemble_{s}.parquet" for s in SPLITS for m in METHODS]
    assert json.loads((SOURCE / "verification.json").read_text(encoding="utf8"))["status"] == "passed"
    inputs = {relative(p): digest(p) for p in paths}
    write_json(OUTPUT / "input_provenance.json", {
        "source_sha256": digest(__file__),
        "inputs": inputs,
        "splits": SPLITS,
        "methods": METHODS,
        "pairs": PAIRS,
        "policy": "Development sensitivity; retain every observation in primary scores; no 2025 access.",
    })
    cohort = pd.read_parquet(ROOT / "data/precursor_information_v1/cohort.parquet")
    raw = np.load(ROOT / "data/national_v1/pollutant_daily.npy", mmap_mode="r")
    hour = np.load(ROOT / "data/monitor_confirmation_v1/hour_features.npy", mmap_mode="r")
    expected = pd.read_csv(SOURCE / "metrics.csv", dtype={"seed": "str"})
    all_days, comparisons, severe_summary, severe_rows, severe_days = [], [], [], [], []
    extreme_summary, replay_checks = [], []
    for split in SPLITS:
        rows = cohort.loc[cohort.split.eq(split)].reset_index(drop=True)
        d = rows.target_date_index.to_numpy()
        station = rows.station_index.to_numpy()
        previous = raw[d - 1, station, 0].astype("float64")
        last = hour[d - 1, station, 0].astype("float64")
        assert np.isfinite(previous).all() and np.isfinite(last).all()
        frames, tables = {}, {}
        for method in METHODS:
            frame = pd.read_parquet(SOURCE / f"{method}_ensemble_{split}.parquet").reset_index(drop=True)
            assert frame.station.equals(rows.station)
            np.testing.assert_array_equal(pd.to_datetime(frame.target_date), pd.to_datetime(rows.target_date))
            np.testing.assert_array_equal(frame.y, rows.label_pm25)
            np.testing.assert_array_equal(frame.y, raw[d, station, 0])
            assert not frame.duplicated(["station", "target_date"]).any()
            assert np.isfinite(frame.y).all() and np.isfinite(frame.prediction).all()
            frames[method] = frame
            day = compute_day_table(frame)
            check_reference_metrics(method, split, day, expected)
            tables[method] = day
            all_days.append(day.assign(kind=method, split=split))
            y = frame.y.to_numpy(dtype="float64")
            error = frame.prediction.to_numpy(dtype="float64") - y
            sse = error ** 2
            mask = (previous <= 75) & (y > 150) & (last <= 75)
            assert int(mask.sum()) == (182 if split == "development_test" else 90)
            events = frame.loc[mask, ["station", "target_date", "y", "prediction"]].copy()
            events["origin_daily_pm25"] = previous[mask]
            events["origin_last_pm25"] = last[mask]
            events["squared_error"] = sse[mask]
            events["absolute_error"] = np.abs(error[mask])
            events["fraction_of_group_sse"] = sse[mask] / sse[mask].sum()
            events["fraction_of_all_high_sse"] = sse[mask] / sse[y > 75].sum()
            events = events.sort_values(["squared_error", "station"], ascending=[False, True])
            severe_rows.append(events.assign(kind=method, split=split))
            grouped = events.groupby("target_date").agg(
                n=("station", "size"), squared_error=("squared_error", "sum"),
            ).reset_index()
            grouped["fraction_of_group_sse"] = grouped.squared_error / sse[mask].sum()
            grouped["fraction_of_all_high_sse"] = grouped.squared_error / sse[y > 75].sum()
            severe_days.append(grouped.assign(kind=method, split=split))
            severe_summary.append({
                "kind": method, "split": split, "n": int(mask.sum()),
                "group_rmse": float(np.sqrt(sse[mask].mean())),
                "group_mae": float(np.abs(error[mask]).mean()),
                "group_sse": float(sse[mask].sum()),
                "fraction_of_all_high_sse": float(sse[mask].sum() / sse[y > 75].sum()),
                "top2_rows_group_sse_share": float(events.squared_error.head(2).sum() / sse[mask].sum()),
                "largest_group_sse_day": str(pd.Timestamp(grouped.loc[grouped.squared_error.idxmax(), "target_date"]).date()),
                "largest_day_group_sse_share": float(grouped.fraction_of_group_sse.max()),
            })
        for left, right in PAIRS:
            a, b = tables[left], tables[right]
            np.testing.assert_array_equal(a.target_date, b.target_date)
            for group in ["overall", "high"]:
                primary = float(a[f"primary_rmse_{group}"].iloc[0] - b[f"primary_rmse_{group}"].iloc[0])
                leave = (a[f"leave_day_out_rmse_{group}"] - b[f"leave_day_out_rmse_{group}"]).to_numpy()
                influence = leave - primary
                flips = strict_sign(leave) * strict_sign(primary) < 0
                comparison = left + " - " + right
                t = pd.DataFrame({
                    "comparison": comparison, "split": split, "group": group,
                    "target_date": a.target_date,
                    "primary_delta_rmse": primary,
                    "leave_day_out_delta_rmse": leave,
                    "change_in_delta_vs_primary": influence,
                    "ranking_direction_flipped": flips,
                    "deleted_day_eligible_n": a[f"n_{group}"],
                    "deleted_day_left_sse_share": a[f"day_sse_share_{group}"],
                    "deleted_day_right_sse_share": b[f"day_sse_share_{group}"],
                })
                comparisons.append(t)
                imin, imax = int(np.argmin(leave)), int(np.argmax(leave))
                extreme_summary.append({
                    "comparison": comparison, "split": split, "group": group,
                    "primary_delta_rmse": primary,
                    "leave_day_out_min": float(leave[imin]),
                    "leave_day_out_min_date": str(pd.Timestamp(a.target_date.iloc[imin]).date()),
                    "leave_day_out_max": float(leave[imax]),
                    "leave_day_out_max_date": str(pd.Timestamp(a.target_date.iloc[imax]).date()),
                    "sign_flip_dates": int(flips.sum()),
                    "max_absolute_change_in_delta": float(np.max(np.abs(influence))),
                    "calendar_days": len(a),
                })
                # Independently recompute extremes directly from all retained rows.
                for i in sorted(set([imin, imax])):
                    fa, fb = frames[left], frames[right]
                    keep = pd.to_datetime(fa.target_date).ne(a.target_date.iloc[i]).to_numpy()
                    if group == "high":
                        keep &= fa.y.to_numpy() > 75
                    yy = fa.y.to_numpy(dtype="float64")[keep]
                    check = np.sqrt(np.mean((fa.prediction.to_numpy(dtype="float64")[keep] - yy) ** 2))
                    check -= np.sqrt(np.mean((fb.prediction.to_numpy(dtype="float64")[keep] - yy) ** 2))
                    np.testing.assert_allclose(check, leave[i], rtol=1e-11, atol=1e-11)
                    replay_checks.append({
                        "comparison": comparison, "split": split, "group": group,
                        "date": str(pd.Timestamp(a.target_date.iloc[i]).date()),
                        "direct_delta": float(check), "algebra_delta": float(leave[i]),
                    })
        print(f"PASS influence diagnostics {split}; all 8 primary scores retained", flush=True)
    outputs = {
        "daily_method_influence.csv": pd.concat(all_days, ignore_index=True),
        "daily_pair_influence.csv": pd.concat(comparisons, ignore_index=True),
        "pair_influence_summary.csv": pd.DataFrame(extreme_summary),
        "severe_low_last_summary.csv": pd.DataFrame(severe_summary),
        "severe_low_last_rows.csv": pd.concat(severe_rows, ignore_index=True),
        "severe_low_last_days.csv": pd.concat(severe_days, ignore_index=True),
        "direct_replay_checks.csv": pd.DataFrame(replay_checks),
    }
    for name, frame in outputs.items():
        frame.to_csv(OUTPUT / name, index=False)
    summary = outputs["pair_influence_summary.csv"]
    daily_pairs = outputs["daily_pair_influence.csv"]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.4), sharex="row")
    for row, split in enumerate(SPLITS):
        for column, (left, right) in enumerate(PAIRS):
            ax = axes[row, column]
            comparison = left + " - " + right
            for group, color in [("overall", "#2878b5"), ("high", "#e07a28")]:
                f = daily_pairs.loc[
                    daily_pairs.split.eq(split) & daily_pairs.comparison.eq(comparison) & daily_pairs.group.eq(group)
                ]
                s = summary.loc[
                    summary.split.eq(split) & summary.comparison.eq(comparison) & summary.group.eq(group)
                ].iloc[0]
                ax.plot(pd.to_datetime(f.target_date), f.leave_day_out_delta_rmse, color=color, linewidth=.9, label=group)
                ax.axhline(s.primary_delta_rmse, color=color, linewidth=.8, linestyle="--", alpha=.7)
            ax.axhline(0, color="#555555", linewidth=.6)
            ax.grid(alpha=.18)
            ax.set_title(comparison, fontsize=10)
            ax.set_ylabel(("2023 development" if row == 0 else "2024 Jan-Oct development") + "\nRMSE difference (ug/m3)", fontsize=8)
            ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Sensitivity only: one calendar day omitted; dashed = unchanged primary score\nAll observations retained in primary results; no re-selection, training, or 2025 data", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .91))
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(OUTPUT / f"development_day_influence.{extension}", dpi=180)
    plt.close(fig)
    for name, sha in inputs.items():
        assert digest(ROOT / name) == sha, f"Read-only input changed: {name}"
    verification = {
        "status": "passed",
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S"),
        "source_sha256": digest(__file__),
        "input_provenance_sha256": digest(OUTPUT / "input_provenance.json"),
        "source_and_input_hashes_unchanged": True,
        "primary_metric_rechecks": 16,
        "direct_extreme_day_rechecks": len(replay_checks),
        "origin_low_severe_counts": {"development_test": 182, "development_2024": 90},
        "new_predictor_fits": 0,
        "2025_access": False,
        "primary_results_retain_all_observations": True,
        "sensitivity_is_not_new_selection_or_primary_score": True,
        "limitations": [
            "Both periods are previously viewed development data.",
            "Leave-one-day-out is an influence diagnostic, not a confidence interval.",
            "Changing rank after omission does not justify deleting that date.",
            "Severe onset uses observed daily <=75, target >150, origin last <=75; it is not a physical event label.",
        ],
        "outputs": {
            p.name: digest(p) for p in sorted(OUTPUT.iterdir())
            if p.is_file() and p.name not in {"verification.json", "completion.json"}
        },
    }
    write_json(OUTPUT / "verification.json", verification)
    write_json(OUTPUT / "completion.json", {
        "status": "complete", "completed_at": verification["completed_at"],
        "verification_sha256": digest(OUTPUT / "verification.json"),
        "source_sha256": digest(__file__), "new_training": 0, "2025_access": False,
    })
    print(summary.to_string(index=False), flush=True)
    print("INFLUENCE AUDIT COMPLETE; diagnostic only, all primary observations retained", flush=True)


if __name__ == "__main__":
    main()
