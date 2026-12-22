"""Discarded TRAIN-only resource/gradient check; never selects candidates."""
import gc
import time
import numpy as np
import psutil
import torch
from hourly_process import ROOT, OUTPUT, FEATURES, METHODS, HourStudy, make_model, decode_daily
from national_gan import fingerprint, write_json
from national_evening_train import initial_hash


def main():
    OUTPUT.mkdir(exist_ok=True)
    assert __import__("json").loads((FEATURES / "verification.json").read_text(encoding="utf8"))["status"] == "passed"
    study = HourStudy()
    records = []
    for method in METHODS:
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        model = make_model(study.stations_count).cuda()
        init = initial_hash(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        torch.cuda.reset_peak_memory_stats()
        tick = time.perf_counter()
        for start in range(0, 2048 * 5, 2048):
            positions = torch.arange(start, start + 2048, device="cuda")
            packed, hours = study.inputs(positions, "train", method)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(decode_daily(packed), hours, packed[:, 199].long(), packed[:, 196:198], packed[:, 198])
            loss = (prediction - study.target[positions]).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        torch.cuda.synchronize()
        records.append(dict(method=method, steps=5, rows=10240, initial_sha256=init,
                       batch_size=2048, seconds=time.perf_counter()-tick, loss_last=float(loss.detach()),
                       parameter_count=sum(p.numel() for p in model.parameters()),
                       process_rss_bytes=psutil.Process().memory_info().rss,
                       available_ram_bytes=psutil.virtual_memory().available,
                       gpu_peak_bytes=torch.cuda.max_memory_allocated()))
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    assert len({r["initial_sha256"] for r in records}) == 1
    write_json(OUTPUT / "resource_benchmark.json",
               dict(status="passed", training_only=True, discarded_models=3, no_validation_prediction=True,
                    no_2025_access=True, records=records,
                    source_sha256=fingerprint(ROOT / "src/benchmark_hourly_process.py"),
                    model_source_sha256=fingerprint(ROOT / "src/hourly_process.py"),
                    feature_verification_sha256=fingerprint(FEATURES / "verification.json")))
    print("PASS three TRAIN-only 5-step resource checks; all smoke models discarded", flush=True)


if __name__ == "__main__":
    main()
