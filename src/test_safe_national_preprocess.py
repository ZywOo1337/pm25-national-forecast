"""Adversarial temporary-file tests for the independent raw recovery guard."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest

from safe_national_preprocess import (
    PreprocessGuardError, read_manifest, require_reviewed_processed_reference,
    safe_source_path, sha256, verify_source_manifest, verify_years,
)


class SafeNationalPreprocessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "raw"
        self.root.mkdir()
        self.file = self.root / "china_sites_20200101.csv"
        self.file.write_bytes(b"observed raw bytes\n")
        self.manifest = Path(self.temporary.name) / "manifest.csv"
        self.write_manifest([self.row(self.file)])

    def row(self, path):
        stat = path.stat()
        return dict(source=str(path.relative_to(self.root)), bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns, sha256=sha256(path))

    def write_manifest(self, rows):
        with self.manifest.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source", "bytes", "mtime_ns", "sha256"])
            writer.writeheader()
            writer.writerows(rows)

    def test_unchanged_source_hash_passes(self):
        result = verify_source_manifest(self.manifest, self.root, [self.file])
        self.assertEqual(result["checked_sources"], 1)
        self.assertEqual(result["sources"][0]["sha256"], sha256(self.file))

    def test_same_size_preserved_mtime_one_byte_edit_rejected(self):
        stat = self.file.stat()
        original = self.file.read_bytes()
        self.file.write_bytes(b"X" + original[1:])
        os.utime(self.file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.file.stat().st_size, stat.st_size)
        self.assertEqual(self.file.stat().st_mtime_ns, stat.st_mtime_ns)
        with self.assertRaisesRegex(PreprocessGuardError, "content SHA256"):
            verify_source_manifest(self.manifest, self.root, [self.file])

    def test_identical_bytes_changed_mtime_still_hashes_and_records(self):
        stat = self.file.stat()
        os.utime(self.file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        result = verify_source_manifest(self.manifest, self.root, [self.file])
        self.assertEqual(result["mtime_differences"], 1)

    def test_missing_file_rejected(self):
        self.file.unlink()
        with self.assertRaisesRegex(PreprocessGuardError, "missing or not a file"):
            verify_source_manifest(self.manifest, self.root, [self.file])

    def test_inventory_missing_row_rejected(self):
        other = self.root / "china_sites_20200102.csv"
        other.write_bytes(b"other")
        self.write_manifest([self.row(self.file), self.row(other)])
        with self.assertRaisesRegex(PreprocessGuardError, "inventory differs"):
            verify_source_manifest(self.manifest, self.root, [self.file])

    def test_inventory_new_source_rejected(self):
        other = self.root / "china_sites_20200102.csv"
        other.write_bytes(b"other")
        with self.assertRaisesRegex(PreprocessGuardError, "inventory differs"):
            verify_source_manifest(self.manifest, self.root, [self.file, other])

    def test_path_escape_absolute_drive_and_traversal_rejected(self):
        for value in ["../outside.csv", "a/../../outside.csv", "/outside.csv",
                      "C:\\outside.csv", "C:outside.csv", "\\\\host\\share\\outside.csv"]:
            with self.subTest(value=value), self.assertRaises(PreprocessGuardError):
                safe_source_path(self.root, value)

    def test_manifest_escape_rejected_before_content_read(self):
        row = self.row(self.file)
        row["source"] = "../outside.csv"
        self.write_manifest([row])
        with self.assertRaisesRegex(PreprocessGuardError, "Unsafe relative"):
            read_manifest(self.manifest, self.root)

    def test_duplicate_source_rejected(self):
        self.write_manifest([self.row(self.file), self.row(self.file)])
        with self.assertRaisesRegex(PreprocessGuardError, "Duplicate source"):
            read_manifest(self.manifest, self.root)

    def test_2025_guard_rejected_before_manifest_read(self):
        with self.assertRaisesRegex(PreprocessGuardError, "no 2025 access"):
            verify_years(self.root, Path(self.temporary.name) / "absent", [2025])

    def test_processed_reuse_without_reviewed_binding_rejected(self):
        with self.assertRaisesRegex(PreprocessGuardError, "no historical SHA binding"):
            require_reviewed_processed_reference(None, "a" * 64, self.root, [2020])

    def test_reviewed_reference_requires_matching_raw_and_derived_hashes(self):
        processed = self.root / "air_daily_2020.parquet"
        processed.write_bytes(b"reference fixture, not real parquet")
        reference = Path(self.temporary.name) / "reviewed.json"
        value = dict(status="reviewed_derived_reference", raw_manifest_sha256="a" * 64,
                     files={processed.name: sha256(processed)})
        reference.write_text(json.dumps(value), encoding="utf8")
        require_reviewed_processed_reference(reference, "a" * 64, self.root, [2020])
        with self.assertRaisesRegex(PreprocessGuardError, "different raw manifest"):
            require_reviewed_processed_reference(reference, "b" * 64, self.root, [2020])
        processed.write_bytes(b"tampered")
        with self.assertRaisesRegex(PreprocessGuardError, "SHA mismatch"):
            require_reviewed_processed_reference(reference, "a" * 64, self.root, [2020])


if __name__ == "__main__":
    unittest.main()
