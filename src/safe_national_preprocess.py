"""Fail-closed wrapper for the locked 2014--2024 national extraction.

SHA verification protects raw-source recovery. Current derived-output snapshots
and structural checks cannot establish a missing historical numerical binding.
The default is read-only. Mutating legacy stages require a separately reviewed
derived reference; existing tensor outputs are never overwritten by this wrapper.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "数据资料"
DATA = ROOT / "data/national_v1"
OUTPUT = ROOT / "results/experiment_audit_v1/preprocess_guard"
DEFAULT_YEARS = list(range(2014, 2025))
AIR = ["PM2.5", "PM10", "SO2", "NO2", "O3", "CO"]


class PreprocessGuardError(ValueError):
    pass


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def safe_source_path(source_root, value):
    """Reject absolute, drive-relative, traversal and resolved symlink escapes."""
    value = str(value)
    windows = PureWindowsPath(value)
    normalized = value.replace("\\", "/")
    parts = normalized.split("/")
    if windows.drive or windows.root or Path(normalized).is_absolute():
        raise PreprocessGuardError(f"Absolute source path rejected: {value}")
    if any(p in {"", ".", ".."} for p in parts):
        raise PreprocessGuardError(f"Unsafe relative source path rejected: {value}")
    root = Path(source_root).resolve()
    path = (root / Path(normalized)).resolve()
    if not path.is_relative_to(root):
        raise PreprocessGuardError(f"Source path escapes intended root: {value}")
    return path


def read_manifest(path, source_root):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"source", "bytes", "mtime_ns", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise PreprocessGuardError(f"Manifest lacks required columns: {path}")
        rows = {}
        folded = set()
        for row in reader:
            p = safe_source_path(source_root, row["source"])
            key = p.relative_to(Path(source_root).resolve()).as_posix()
            if key.casefold() in folded:
                raise PreprocessGuardError(f"Duplicate source in manifest: {key}")
            folded.add(key.casefold())
            if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
                raise PreprocessGuardError(f"Invalid SHA256 for {key}")
            try:
                if int(row["bytes"]) < 0 or int(row["mtime_ns"]) < 0:
                    raise ValueError
            except ValueError as exc:
                raise PreprocessGuardError(f"Invalid source metadata for {key}") from exc
            rows[key] = row
    if not rows:
        raise PreprocessGuardError(f"Empty source manifest: {path}")
    return rows


def verify_source_manifest(manifest, source_root, expected_files):
    """Verify exact source closure and hash every source, including quarantine."""
    started = time.perf_counter()
    root = Path(source_root).resolve()
    rows = read_manifest(manifest, root)
    files = {}
    for original in expected_files:
        original = Path(original)
        path = original.resolve()
        if not path.is_relative_to(root):
            raise PreprocessGuardError(f"Inventory source escapes root: {original}")
        key = path.relative_to(root).as_posix()
        if key.casefold() in {k.casefold() for k in files}:
            raise PreprocessGuardError(f"Duplicate inventory source: {key}")
        files[key] = path
    missing = sorted(set(rows) - set(files))
    added = sorted(set(files) - set(rows))
    if missing or added:
        raise PreprocessGuardError(
            f"Source inventory differs from manifest; missing={missing[:5]}, added={added[:5]}"
        )
    checked = []
    for key in sorted(rows):
        row, path = rows[key], files[key]
        if not path.is_file():
            raise PreprocessGuardError(f"Source is missing or not a file: {key}")
        before = path.stat()
        actual = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise PreprocessGuardError(f"Source changed during hash: {key}")
        if before.st_size != int(row["bytes"]) or actual.lower() != row["sha256"].lower():
            raise PreprocessGuardError(f"Source content SHA256/size changed: {key}")
        checked.append({
            "source": key, "bytes": before.st_size, "sha256": actual,
            "mtime_ns_matches_manifest": before.st_mtime_ns == int(row["mtime_ns"]),
        })
    return {
        "manifest_sha256": sha256(manifest), "checked_sources": len(checked),
        "checked_bytes": sum(r["bytes"] for r in checked),
        "seconds": time.perf_counter() - started, "sources": checked,
        "mtime_differences": sum(not r["mtime_ns_matches_manifest"] for r in checked),
    }


def verify_years(source_root=SOURCE, data_dir=DATA, years=DEFAULT_YEARS):
    years = list(years)
    if len(years) != len(set(years)) or not years or any(y not in DEFAULT_YEARS for y in years):
        raise PreprocessGuardError("Only unique legacy years 2014--2024 are allowed; no 2025 access.")
    root, data = Path(source_root), Path(data_dir)
    combined = data / "source_manifest.csv"
    combined_rows = read_manifest(combined, root)
    manifest_hashes = {combined.name: sha256(combined)}
    year_reports, covered = [], set()
    for year in sorted(years):
        prefix = f"空气质量站点数据/站点{year}/"
        manifest = data / f"manifest_{year}.csv"
        rows = read_manifest(manifest, root)
        for key, row in rows.items():
            name = Path(key).name
            if not key.startswith(prefix) or not re.fullmatch(rf"china_sites_{year}\d{{4}}\.csv", name):
                raise PreprocessGuardError(f"Source is outside requested historical year: {key}")
            if key not in combined_rows:
                raise PreprocessGuardError(f"Year source absent from combined manifest: {key}")
            for field in ["source", "date", "bytes", "mtime_ns", "sha256"]:
                if row.get(field) != combined_rows[key].get(field):
                    raise PreprocessGuardError(f"Combined/year manifest disagree: {key}: {field}")
        combined_year = {k for k in combined_rows if k.startswith(prefix)}
        if set(rows) != combined_year:
            raise PreprocessGuardError(f"Combined/year source inventory differs for {year}")
        folder = root / "空气质量站点数据" / f"站点{year}"
        files = sorted(folder.glob("china_sites_????????.csv"))
        report = verify_source_manifest(manifest, root, files)
        report["year"] = year
        year_reports.append(report)
        covered.update(rows)
        manifest_hashes[manifest.name] = sha256(manifest)
        print(f"PASS raw SHA256 {year}: {report['checked_sources']} files", flush=True)
    if set(years) == set(DEFAULT_YEARS) and covered != set(combined_rows):
        raise PreprocessGuardError("Combined manifest includes unexpected historical source rows")
    for name, expected in manifest_hashes.items():
        if sha256(data / name) != expected:
            raise PreprocessGuardError(f"Manifest changed during verification: {name}")
    return {
        "years": sorted(years), "manifest_sha256": manifest_hashes,
        "source_checks": sum(r["checked_sources"] for r in year_reports),
        "source_bytes": sum(r["checked_bytes"] for r in year_reports),
        "hash_seconds": sum(r["seconds"] for r in year_reports),
        "year_reports": year_reports,
    }


def inspect_processed(data_dir, years):
    """Decode existing parquet and check semantics, without claiming raw replay."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    data, records = Path(data_dir), []
    required = ["station", "date"] + AIR + [v + "_hours" for v in AIR]
    for year in sorted(years):
        path = data / f"air_daily_{year}.parquet"
        before = sha256(path)
        parquet = pq.ParquetFile(path)
        if not set(required).issubset(parquet.schema_arrow.names):
            raise PreprocessGuardError(f"Processed parquet schema missing columns: {path.name}")
        table = parquet.read(columns=required)
        table.validate(full=True)
        frame = table.to_pandas()
        if frame.duplicated(["station", "date"]).any() or frame.station.isna().any():
            raise PreprocessGuardError(f"Invalid processed station/date keys: {path.name}")
        if not pd.to_datetime(frame.date).dt.year.eq(year).all():
            raise PreprocessGuardError(f"Processed date outside year: {path.name}")
        for variable in AIR:
            values, hours = frame[variable].to_numpy(), frame[variable + "_hours"].to_numpy()
            if not (np.isfinite(hours) & (hours >= 0) & (hours <= 24) & (hours == np.floor(hours))).all():
                raise PreprocessGuardError(f"Invalid distinct-hour counts: {path.name}:{variable}")
            if not np.array_equal(np.isfinite(values), hours >= 20):
                raise PreprocessGuardError(f"Daily value/20-hour eligibility mismatch: {path.name}:{variable}")
            if (values[np.isfinite(values)] < 0).any():
                raise PreprocessGuardError(f"Negative processed concentration: {path.name}:{variable}")
        if sha256(path) != before:
            raise PreprocessGuardError(f"Processed parquet changed during checks: {path.name}")
        records.append({
            "file": path.name, "sha256": before, "bytes": path.stat().st_size,
            "rows": parquet.metadata.num_rows, "row_groups": parquet.metadata.num_row_groups,
            "full_decode_and_structural_semantics": "passed",
            "historical_raw_to_processed_numerical_binding": "not_established",
        })
    # These are current snapshots only, not a retrospective integrity reference.
    for name in ["pollutant_daily.npy", "pollutant_daily_hours.npy", "tensor_dates.parquet",
                 "tensor_stations.csv", "tensor_metadata.json", "verification.json"]:
        path = data / name
        if path.exists():
            records.append({
                "file": name, "sha256": sha256(path), "bytes": path.stat().st_size,
                "full_decode_and_structural_semantics": "not_checked_here",
                "historical_raw_to_processed_numerical_binding": "not_established",
            })
    return records


def require_reviewed_processed_reference(reference, source_manifest_hash, data_dir, years):
    if reference is None:
        raise PreprocessGuardError(
            "Legacy processed parquet has no historical SHA binding. Read-only verification succeeded, "
            "but reuse/mutation requires a separately reviewed processed reference. No old outputs changed."
        )
    value = json.loads(Path(reference).read_text(encoding="utf8"))
    if value.get("status") != "reviewed_derived_reference":
        raise PreprocessGuardError("Processed reference must explicitly be reviewed_derived_reference")
    if value.get("raw_manifest_sha256") != source_manifest_hash:
        raise PreprocessGuardError("Processed reference binds a different raw manifest")
    for year in years:
        name = f"air_daily_{year}.parquet"
        expected = value.get("files", {}).get(name)
        if not expected or sha256(Path(data_dir) / name) != expected:
            raise PreprocessGuardError(f"Processed reference SHA mismatch or missing: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["verify-only", "air", "audit", "all", "tensor"], default="verify-only")
    parser.add_argument("--years", nargs="+", type=int, default=DEFAULT_YEARS)
    parser.add_argument("--trusted-processed-manifest", type=Path)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        source_report = verify_years(years=args.years)
        processed = inspect_processed(DATA, args.years)
        report = {
            "status": "passed_raw_source_and_processed_structural_checks",
            "at": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S"),
            "stage": args.stage, "source_sha256": sha256(__file__),
            "legacy_source_sha256": {
                n: sha256(ROOT / "src" / n) for n in ["national_preprocess.py", "national_samples.py"]
            },
            "sources": source_report, "processed_current_snapshots": processed,
            "processed_historical_numerical_integrity_certified": False,
            "limitations": "No legacy manifest binds air_daily parquet SHA or full raw-to-derived replay. "
                           "Successful decoding, semantic checks and current snapshots do not certify historical derived values.",
            "2025_access": False, "old_outputs_written": False,
            "seconds": time.perf_counter() - started,
        }
        (OUTPUT / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        if args.stage != "verify-only":
            require_reviewed_processed_reference(
                args.trusted_processed_manifest, source_report["manifest_sha256"]["source_manifest.csv"], DATA, args.years,
            )
            if args.stage == "tensor":
                if (DATA / "pollutant_daily.npy").exists() or (DATA / "pollutant_daily_hours.npy").exists():
                    raise PreprocessGuardError("Refusing to overwrite existing locked tensor; create a new data version")
                if set(args.years) != set(DEFAULT_YEARS):
                    raise PreprocessGuardError("Legacy tensor constructor consumes all years; subset guard cannot protect it")
                from national_samples import main as tensor_main
                tensor_main()
            else:
                if args.stage in {"all", "audit"} and set(args.years) != set(DEFAULT_YEARS):
                    raise PreprocessGuardError("Legacy audit consumes all years; subset guard cannot protect it")
                from national_preprocess import audit, extract_air
                if args.stage in {"all", "air"}:
                    extract_air(args.years)
                if args.stage in {"all", "audit"}:
                    audit()
        completion = {
            "status": "complete", "stage": args.stage,
            "verification_sha256": sha256(OUTPUT / "verification.json"),
            "source_sha256": sha256(__file__), "source_checks": source_report["source_checks"],
            "seconds": time.perf_counter() - started, "old_outputs_written": args.stage != "verify-only",
            "2025_access": False, "processed_historical_numerical_integrity_certified": False,
        }
        (OUTPUT / "completion.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf8")
        print(f"PREPROCESS GUARD COMPLETE: {source_report['source_checks']} raw SHA checks; "
              "processed structural checks passed, historical numerical binding NOT established", flush=True)
    except Exception as exc:
        (OUTPUT / "failure.json").write_text(json.dumps({
            "status": "failed", "stage": args.stage, "error": repr(exc),
            "source_sha256": sha256(__file__), "seconds": time.perf_counter() - started,
        }, ensure_ascii=False, indent=2), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
