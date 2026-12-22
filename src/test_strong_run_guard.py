"""Temporary-file regressions for the previously reproducible recovery bug."""
import json
import os
import tempfile
from pathlib import Path
from strong_run_guard import IntegrityError, inventory, sha256, verify_inventory, verify_marker, local_path


def refused(call):
    try:
        call()
    except IntegrityError:
        return
    raise AssertionError("Corrupted or missing evidence was accepted")


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        marker = root / "MLP_MSE_42.json"
        marker.write_text('{"status":"complete"}', encoding="utf8")
        refused(lambda: verify_marker(root, marker.name, "MLP_MSE_42.pt"))
        cp = root / "MLP_MSE_42.pt"
        cp.write_bytes(b"original model bytes")
        marker.write_text(json.dumps(dict(status="complete", checkpoint_sha256=sha256(cp),
                                         best_epoch=1, epochs_run=2)), encoding="utf8")
        history = root / "MLP_MSE_42_history.csv"
        history.write_text("epoch,selection_score\n1,10\n2,11\n", encoding="utf8")
        verify_marker(root, marker.name, cp.name)
        prediction = root / "development.parquet"
        prediction.write_bytes(b"original prediction")
        files = inventory(root, [cp, marker, history, prediction])
        verify_inventory(root, files)
        for path in [cp, prediction, marker]:
            original = path.read_bytes()
            metadata = path.stat()
            changed = bytes([original[0] ^ 1]) + original[1:]
            path.write_bytes(changed)
            os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
            assert path.stat().st_size == metadata.st_size
            refused(lambda: verify_inventory(root, files))
            path.write_bytes(original)
        cp.write_bytes(b"corrupt model bytes!")
        refused(lambda: verify_marker(root, marker.name, cp.name))
        refused(lambda: local_path(root, "../outside.pt"))
        prediction.unlink()
        refused(lambda: verify_inventory(root, files))
    print("PASS recovery guard checks: missing CP; valid marker/inventory; same-size/mtime CP, prediction, marker changes; CP mismatch; escaping/missing paths")


if __name__ == "__main__":
    main()
