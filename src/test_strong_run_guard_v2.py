"""Entry regressions: never recreate a missing sealed output or reuse partial CP."""
import json
import tempfile
from pathlib import Path
import strong_run_guard_v2 as guard
from strong_run_guard import IntegrityError, inventory


def refused(call):
    try:
        call()
    except IntegrityError:
        return
    raise AssertionError("Unsafe entry branch accepted")


def main():
    original = guard.ROOT, guard.RUN, guard.SEAL, guard.PREVIOUS_SEAL
    try:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            guard.ROOT, guard.RUN = root, root / "run"
            guard.SEAL, guard.PREVIOUS_SEAL = root / "v2.json", root / "v1.json"
            assert guard.protect_entry() is False
            guard.PREVIOUS_SEAL.write_text("{}", encoding="utf8")
            refused(guard.protect_entry)
            assert not guard.RUN.exists()
            guard.PREVIOUS_SEAL.unlink()
            guard.RUN.mkdir()
            for name in ["MLP_MSE_42.json", "MLP_MSE_42.pt", "LGBM_MSE_123.txt",
                         "nn_completion.json", "tree_completion.json", "TCN_W2_42_history.csv"]:
                path = guard.RUN / name
                path.write_text('{"status":"complete"}', encoding="utf8")
                refused(guard.protect_entry)
                path.unlink()
            path = guard.RUN / "model.pt"
            path.write_bytes(b"model")
            value = dict(schema=2, status="sealed_after_completion", run_directory="run",
                         run_files=["run/model.pt"], files=inventory(root, [path]))
            guard.SEAL.write_text(json.dumps(value), encoding="utf8")
            assert guard.protect_entry() is True
            path.write_bytes(b"broken")
            refused(guard.protect_entry)
            path.unlink()
            refused(guard.protect_entry)
            guard.RUN.rmdir()
            refused(guard.protect_entry)
            assert not guard.RUN.exists()
    finally:
        guard.ROOT, guard.RUN, guard.SEAL, guard.PREVIOUS_SEAL = original
    print("PASS V2 entry cases: fresh, retained V1 seal, six partial footprints, valid seal, corrupt/missing CP, moved run")


if __name__ == "__main__":
    main()
