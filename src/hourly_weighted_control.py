"""Loss extension using immutable HourStudy inputs; no legacy output mutations."""
import argparse
import ctypes
import json
import random
import shutil
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from hourly_process import HourStudy, make_model, decode_daily
from national_gan import ROOT, SEEDS, fingerprint, write_json, stamp
from national_evening_train import initial_hash
from national_train import score
from night_alarm_calibration import calibration_cut
from report_national_comparison import ensemble

OUTPUT = ROOT / "results/hourly_weighted_v1"
FEATURES = ROOT / "data/hourly_process_v1"
CACHE = ROOT / "results/strong_baseline_v1/cache"
MSE = ROOT / "results/hourly_process_v1"
COHORT = ROOT / "data/precursor_information_v1/cohort.parquet"
METHODS = ["PAD_W2", "ORDERLESS_W2", "ORDERED_W2"]
SPLITS = ["train", "validation", "development_test", "development_2024"]
PAIRS = [("ORDERLESS_W2","PAD_W2"), ("ORDERED_W2","PAD_W2"), ("ORDERED_W2","ORDERLESS_W2"),
         ("PAD_W2","PAD_MSE"), ("ORDERLESS_W2","ORDERLESS_MSE"), ("ORDERED_W2","ORDERED_MSE"),
         ("PAD_W2","LSTM_W2_OLD")]
INTERACTION = ["ORDERED_W2","ORDERLESS_W2","ORDERED_MSE","ORDERLESS_MSE"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def base_mode(method):
    value = method.removesuffix("_W2")
    assert value in ["PAD", "ORDERLESS", "ORDERED"]
    return value


def raw_weights(raw_y):
    if isinstance(raw_y, torch.Tensor):
        return torch.where(raw_y > 75, 2., 1.).to(torch.float32)
    return np.where(np.asarray(raw_y) > 75, 2., 1.).astype("float32")


def weighted_loss(prediction, target, weights):
    return ((prediction-target).square()*weights).sum()/weights.sum()


def log(message):
    line=stamp()+" "+message
    print(line,flush=True)
    with (OUTPUT/"progress.log").open("a",encoding="utf8") as handle:
        handle.write(line+"\n")


def prepare():
    OUTPUT.mkdir(exist_ok=True)
    assert read(MSE/"verification.json")["status"]=="passed"
    assert read(FEATURES/"verification.json")["status"]=="passed"
    sources=["HOURLY_WEIGHTED_PROTOCOL.md","src/hourly_weighted_control.py","src/test_hourly_weighted_control.py",
             "src/hourly_process.py","src/verify_report_hourly_weighted.py","src/run_hourly_weighted_pipeline.py",
             "run_hourly_weighted.ps1","src/national_gan.py","src/national_train.py",
             "src/national_matched_train.py","src/national_evening_train.py","src/night_alarm_calibration.py",
             "src/report_national_comparison.py"]
    inputs=[COHORT,MSE/"protocol_lock.json",MSE/"verification.json",FEATURES/"completion.json",
            FEATURES/"verification.json",CACHE/"completion.json"]
    for directory,meta in [(FEATURES,read(FEATURES/"completion.json")),(CACHE,read(CACHE/"completion.json"))]:
        for name,digest in meta["sha256"].items():
            assert fingerprint(directory/name)==digest,name
            inputs.append(directory/name)
    for seed in SEEDS:
        for method in ["PAD","ORDERLESS","ORDERED"]:
            inputs += [MSE/f"{method}_{seed}{suffix}" for suffix in
                       [".pt",".json","_history.csv"]+[f"_{s}.parquet" for s in SPLITS[1:]]]
        old=ROOT/"results/regional_generation_v2"
        inputs += [old/f"REGION_W2_{seed}{suffix}" for suffix in
                   [".pt",".json","_history.csv"]+[f"_{s}.parquet" for s in SPLITS[1:]]]
    lock=dict(methods=METHODS,seeds=SEEDS,pairs=PAIRS,interaction=INTERACTION,
              train_rows=1992472,parameter_count=44473,loss="raw_y_gt75_weight2",
              batch_size=2048,updates_per_epoch=973,max_epochs=30,min_epochs=10,patience=8,
              minimum_improvement=.001,no_augmentation=True,no_2025_access=True,
              sources={p:fingerprint(ROOT/p) for p in sources},
              inputs={p.relative_to(ROOT).as_posix():fingerprint(p) for p in inputs})
    lock=json.loads(json.dumps(lock));path=OUTPUT/"protocol_lock.json"
    if path.exists():assert read(path)==lock,"Changed study; use new output"
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace("/","_"))


class WeightedStudy(HourStudy):
    def __init__(self):
        super().__init__()
        self.weights=torch.tensor(raw_weights(np.load(CACHE/"train_y.npy")),device="cuda")

    def inputs(self,positions,split,method):
        return super().inputs(positions,split,base_mode(method))

    def save_predictions(self,method,seed,split,prediction):
        path=OUTPUT/f"{method}_{seed}_{split}.parquet"
        frame=self.index.loc[self.index.split.eq(split),["station","target_date","label_pm25"]].copy().rename(columns={"label_pm25":"y"})
        frame["prediction"]=prediction;temp=path.with_suffix(".tmp.parquet")
        frame.to_parquet(temp,index=False);temp.replace(path)
        return score(frame.y,prediction)

    def fit(self,method,seed,restart=False):
        marker=OUTPUT/f"{method}_{seed}.json"
        if marker.exists():validate_fit(method,seed);return
        cp=OUTPUT/f"{method}_{seed}.pt";hist=OUTPUT/f"{method}_{seed}_history.csv";valpath=OUTPUT/f"{method}_{seed}_validation.parquet"
        prior=[p for p in [cp,hist,valpath,cp.with_suffix(".tmp.pt"),valpath.with_suffix(".tmp.parquet")] if p.exists()]
        if prior:
            assert restart,"Incomplete model: explicit preserved restart required"
            backup=OUTPUT/"interruptions"/(f"{method}_{seed}_"+str(time.time_ns()));backup.mkdir(parents=True)
            for p in prior:shutil.copy2(p,backup/p.name)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=make_model(self.stations_count).cuda();init=initial_hash(model)
        assert init==read(MSE/f"{base_mode(method)}_{seed}.json")["initial_sha256"]
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        history=[];best=float("inf");best_epoch=0;start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,31):
            tick=time.perf_counter();model.train()
            rng=torch.Generator(device="cuda").manual_seed(seed*100000+epoch)
            order=torch.randperm(len(self.target),device="cuda",generator=rng)
            num=torch.zeros((),device="cuda");den=torch.zeros_like(num)
            for positions in order.split(2048):
                v,hours=self.inputs(positions,"train",method);optimizer.zero_grad(set_to_none=True)
                p=model(decode_daily(v),hours,v[:,199].long(),v[:,196:198],v[:,198])
                w=self.weights[positions];numerator=((p-self.target[positions]).square()*w).sum();denominator=w.sum()
                loss=numerator/denominator;assert torch.isfinite(loss);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                num+=numerator.detach();den+=denominator
            metric=score(self.index.loc[self.index.split.eq("validation"),"label_pm25"],self.predict(model,"validation",method))
            if metric["selection_score"]<best-.001:
                best=metric["selection_score"];best_epoch=epoch;temp=cp.with_suffix(".tmp.pt")
                torch.save(dict(state_dict=model.state_dict(),stations=self.stations_count,input_features=82,
                           method=method,hour_mode=base_mode(method),seed=seed,epoch=epoch,initial_sha256=init,
                           information="REGION_PLUS_PAST_PM25_HOURLY",no_augmentation=True,no_meteorology=True,
                           parameter_count=44473,loss="W2"),temp);temp.replace(cp)
            history.append(dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**metric))
            pd.DataFrame(history).to_csv(hist,index=False)
            log(f"{method} seed={seed} epoch={epoch} val={metric['RMSE']:.3f}/{metric['RMSE_high']:.3f} best={best_epoch} sec={history[-1]['seconds']:.1f}")
            if epoch>=10 and epoch-best_epoch>=8:break
        state=torch.load(cp,map_location="cuda",weights_only=True);model.load_state_dict(state["state_dict"])
        validation=self.save_predictions(method,seed,"validation",self.predict(model,"validation",method))
        np.testing.assert_allclose(validation["selection_score"],best,rtol=1e-6)
        write_json(marker,dict(status="complete",method=method,seed=seed,best_epoch=best_epoch,epochs_run=len(history),
                   all_real_rows=1992472,n_extra=0,initial_sha256=init,checkpoint_sha256=fingerprint(cp),
                   history_sha256=fingerprint(hist),validation_prediction_sha256=fingerprint(valpath),
                   validation=validation,parameter_count=44473,loss="W2",hour_mode=base_mode(method),
                   feature_completion_sha256=fingerprint(FEATURES/"completion.json"),
                   feature_verification_sha256=fingerprint(FEATURES/"verification.json"),
                   protocol_sha256=fingerprint(OUTPUT/"protocol_lock.json"),training_seconds=time.perf_counter()-start,
                   optimizer_steps=973*len(history),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        del model,optimizer;torch.cuda.empty_cache()


def validate_fit(method,seed):
    info=read(OUTPUT/f"{method}_{seed}.json")
    assert info["status"]=="complete" and info["method"]==method and info["seed"]==seed
    assert info["protocol_sha256"]==fingerprint(OUTPUT/"protocol_lock.json")
    for path,key in [(OUTPUT/f"{method}_{seed}.pt","checkpoint_sha256"),
                     (OUTPUT/f"{method}_{seed}_history.csv","history_sha256"),
                     (OUTPUT/f"{method}_{seed}_validation.parquet","validation_prediction_sha256"),
                     (FEATURES/"completion.json","feature_completion_sha256"),
                     (FEATURES/"verification.json","feature_verification_sha256")]:
        assert fingerprint(path)==info[key],str(path)
    return info


def freeze():
    choices=[];frames={m:[] for m in METHODS}
    for seed in SEEDS:
        infos=[validate_fit(m,seed) for m in METHODS];assert len({i["initial_sha256"] for i in infos})==1
        for i in infos:
            choices.append(dict(method=i["method"],seed=seed,best_epoch=i["best_epoch"],
                           checkpoint_sha256=i["checkpoint_sha256"],validation=i["validation"]))
            frames[i["method"]].append(pd.read_parquet(OUTPUT/f"{i['method']}_{seed}_validation.parquet"))
    rows=[];cuts=[]
    for method in METHODS:
        combined=ensemble(frames[method]);rows.append(dict(method=method,**score(combined.y,combined.prediction)))
        for seed,f in zip([str(s) for s in SEEDS]+["ensemble"],frames[method]+[combined]):
            for q in [.01,.02,.05]:
                cuts.append(dict(method=method,seed=seed,nominal_validation_FPR=q,prediction_cut=calibration_cut(f.y,f.prediction,q)))
    value=dict(status="frozen_before_new_development_predictions",choices=choices,validation_ensemble=rows,
               validation_alarm_cuts=cuts,validation_priority=min(rows,key=lambda r:r["selection_score"])["method"],
               protocol_sha256=fingerprint(OUTPUT/"protocol_lock.json"),development_only=True)
    path=OUTPUT/"selection.json"
    if path.exists():assert read(path)==value
    else:write_json(path,value)
    return value


def predict_all(study,selection):
    marker=OUTPUT/"prediction_completion.json"
    if marker.exists():
        info=read(marker);assert info["selection_sha256"]==fingerprint(OUTPUT/"selection.json")
        for name,h in info["sha256"].items():assert fingerprint(OUTPUT/name)==h
        return
    files=[]
    for choice in selection["choices"]:
        method,seed=choice["method"],choice["seed"];validate_fit(method,seed)
        model=make_model(study.stations_count).cuda()
        model.load_state_dict(torch.load(OUTPUT/f"{method}_{seed}.pt",map_location="cuda",weights_only=True)["state_dict"])
        for split in SPLITS[2:]:
            path=OUTPUT/f"{method}_{seed}_{split}.parquet";prediction=study.predict(model,split,method)
            if path.exists():
                frame=pd.read_parquet(path);expected=study.index.loc[study.index.split.eq(split)]
                np.testing.assert_array_equal(frame.station.to_numpy(),expected.station.to_numpy())
                np.testing.assert_array_equal(pd.to_datetime(frame.target_date),pd.to_datetime(expected.target_date))
                np.testing.assert_array_equal(frame.y,expected.label_pm25)
                np.testing.assert_array_equal(frame.prediction,prediction)
            else:study.save_predictions(method,seed,split,prediction)
            files.append(path.name)
        del model;torch.cuda.empty_cache()
    write_json(marker,dict(status="complete",sha256={n:fingerprint(OUTPUT/n) for n in files},
               new_development_prediction_files=18,selection_sha256=fingerprint(OUTPUT/"selection.json"),finished_at=stamp()))
    write_json(OUTPUT/"completion.json",dict(status="ready_for_independent_verification",new_forecasters=9,new_generators=0,
               new_development_prediction_files=18,no_2025_access=True,finished_at=stamp()))
    log("ALL NINE WEIGHTED FITS AND DEVELOPMENT PREDICTIONS COMPLETE")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["prepare","train","predict","all"],default="all")
    parser.add_argument("--restart-incomplete",action="store_true");args=parser.parse_args()
    awake=ctypes.windll.kernel32.SetThreadExecutionState;awake(0x80000001)
    try:
        prepare()
        if args.stage=="prepare":return
        study=WeightedStudy()
        if args.stage in ["train","all"]:
            for seed in SEEDS:
                for method in METHODS:study.fit(method,seed,args.restart_incomplete)
        selection=freeze()
        if args.stage in ["all","predict"]:predict_all(study,selection)
    finally:awake(0x80000000)


if __name__=="__main__":main()
