"""Equal active-label dose sham filtering: immutable primary trainer, isolated output."""
import gc
import ctypes
import json
import shutil
import time
import numpy as np
import pandas as pd
import torch
import regional_generation_v2 as primary
from national_gan import ROOT,SEEDS,fingerprint,write_json
from national_matched_train import MatchedForecast
from night_alarm_calibration import calibration_cut
from report_national_comparison import ensemble

SOURCE=ROOT/'results/regional_generation_v2'
OUTPUT=ROOT/'results/regional_gate_dose_v1'
METHODS=['DONOR_SHAM_MSE','GAN_SHAM_MSE']


def shuffled_mask(reason,keys,seed):
    """Same acceptance count in every stratum, with missing-support positions fixed."""
    available=reason>0;accept=reason==2;result=np.zeros(len(reason),dtype=bool)
    unique,inverse=np.unique(keys[available],axis=0,return_inverse=True)
    ids=np.flatnonzero(available);rng=np.random.default_rng(seed+70000)
    for group in range(len(unique)):
        positions=ids[inverse==group];result[positions]=rng.permutation(accept[positions])
    return result


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    while not (SOURCE/'verification.json').exists():time.sleep(20)
    assert json.loads((SOURCE/'verification.json').read_text())['status']=='passed'
    pool=pd.read_parquet(SOURCE/'cache/high_context.parquet');index=pd.read_parquet(primary.FEATURES/'cohort.parquet')
    hour=np.load(primary.OLD/'hour_features.npy',mmap_mode='r');teacher=pd.read_parquet(primary.OOF/'MSE_main_train_support.parquet')
    main=index.loc[index.split.eq('train')];np.testing.assert_array_equal(main.station,teacher.station);np.testing.assert_array_equal(main.target_date,teacher.target_date)
    year=np.full(len(index),-1,dtype='int64');year[np.flatnonzero(index.split.eq('train'))]=teacher.fold_year.fillna(-1).to_numpy(dtype='int64')
    inputs=[SOURCE/'protocol_lock.json',SOURCE/'completion.json',SOURCE/'cache/high_context.parquet',primary.OOF/'verification.json']
    inputs += [SOURCE/f'{name}_{s}.npy' for s in SEEDS for name in ['anchors','GAN_synthetic_y','DONOR_synthetic_y','GAN_GATE_reason','DONOR_GATE_reason']]
    sources=['src/regional_gate_dose.py','REGIONAL_GATE_DOSE_PROTOCOL.md','src/regional_generation_v2.py','src/precursor_train.py','src/national_train.py','src/national_matched_train.py']
    lock=dict(methods=METHODS,seeds=SEEDS,shuffle_seed_offset=70000,strata=['category','last_high','cluster','OOF_year'],sources={p:fingerprint(ROOT/p) for p in sources},inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in inputs})
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text())==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    provenance=[]
    names=[f'preprocessor_{n}.npz' for n in ['air','hour','pm10','regional']]+[f'REGION_{s}.json' for s in SEEDS]+[f'anchors_{s}.npy' for s in SEEDS]
    for name in names:
        source=SOURCE/name;dest=OUTPUT/name
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)
        provenance.append(dict(source=str(source.relative_to(ROOT)),destination=name,sha256=fingerprint(source)))
    records=[]
    for seed in SEEDS:
        anchor=np.load(SOURCE/f'anchors_{seed}.npy');rows=index.iloc[anchor];context=pool.set_index('cohort_index').loc[anchor]
        high=hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]>75
        keys=np.stack([context.category.to_numpy(),high.astype('int64'),context.cluster.to_numpy(),year[anchor]],1)
        np.save(OUTPUT/f'strata_{seed}.npy',keys)
        for kind in ['DONOR','GAN']:
            reason=np.load(SOURCE/f'{kind}_GATE_reason_{seed}.npy');mask=shuffled_mask(reason,keys,seed)
            candidate=np.load(SOURCE/f'{kind}_synthetic_y_{seed}.npy');label=np.where(mask,candidate,rows.label_pm25.to_numpy()).astype('float32')
            for suffix,values in [('mask',mask),('synthetic_y',label)]:
                path=OUTPUT/f'{kind}_SHAM_{suffix}_{seed}.npy'
                if path.exists():np.testing.assert_array_equal(np.load(path),values)
                else:np.save(path,values)
            records.append(dict(kind=kind,seed=seed,n=len(mask),available=int((reason>0).sum()),accepted=int(mask.sum()),actual_accepted=int((reason==2).sum()),
                different_acceptance_positions=int((mask!=(reason==2)).sum())))
    pd.DataFrame(records).to_csv(OUTPUT/'dose_diagnostics.csv',index=False);write_json(OUTPUT/'reuse_provenance.json',provenance)


def main():
    prepare()
    # Module globals are process-local. This never alters primary source or the running primary process.
    assert primary.OUTPUT==SOURCE;primary.OUTPUT=OUTPUT
    study=primary.RegionalStudy()
    for seed in SEEDS:
        for method in METHODS:study.fit_forecaster(method,seed)
    choices=[];cuts=[]
    for method in METHODS:
        for seed in SEEDS:
            i=json.loads((OUTPUT/f'{method}_{seed}.json').read_text());choices.append(dict(method=method,seed=seed,best_epoch=i['best_epoch'],validation=i['validation'],checkpoint_sha256=i['checkpoint_sha256']))
        frames=[pd.read_parquet(OUTPUT/f'{method}_{s}_validation.parquet') for s in SEEDS]
        for seed,frame in zip(SEEDS+['ensemble'],frames+[ensemble(frames)]):
            for q in [.01,.02,.05]:cuts.append(dict(method=method,seed=str(seed),nominal_validation_FPR=q,prediction_cut=calibration_cut(frame.y,frame.prediction,q)))
    selected=dict(status='frozen_before_new_development_predictions',choices=choices,validation_alarm_cuts=cuts,protocol_sha256=fingerprint(OUTPUT/'protocol_lock.json'))
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text())==selected
    else:write_json(path,selected)
    for c in choices:
        state=torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True);model=MatchedForecast(study.raw.shape[1],74).cuda();model.load_state_dict(state['state_dict'])
        for split in ['development_test','development_2024']:study.save_predictions(c['method'],c['seed'],split,study.predict(model,split))
        del model;torch.cuda.empty_cache()
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=6,primary_source_unmodified=True))
    study=None;gc.collect();torch.cuda.empty_cache()
    primary.OUTPUT=SOURCE
    from verify_report_regional_dose import main as verify
    verify()


if __name__=='__main__':
    kernel=ctypes.windll.kernel32;kernel.SetThreadExecutionState(0x80000001)
    try:main()
    finally:kernel.SetThreadExecutionState(0x80000000)
