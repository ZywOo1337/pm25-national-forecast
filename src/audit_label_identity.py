"""TRAIN-only exact MSE identity audit; no predictor fit or development data."""
import numpy as np
import pandas as pd
from national_gan import ROOT,SEEDS,fingerprint,write_json,stamp
from precursor_train import FEATURES


def main():
    output=ROOT/'results/label_identity_audit_v1';output.mkdir(exist_ok=True)
    cache=ROOT/'results/strong_baseline_v1/cache'
    real=np.load(cache/'train_y.npy').astype('float64')
    meta=__import__('json').loads((cache/'completion.json').read_text(encoding='utf8'))
    prediction=np.load(cache/'train_base.npy').astype('float64')*meta['scale']
    split=pd.read_parquet(FEATURES/'cohort.parquet',columns=['split']).split
    train_ids=np.flatnonzero(split.eq('train'));assert len(train_ids)==len(real)==1992472
    core=ROOT/'results/regional_generation_v2';scene=ROOT/'results/scene_dependence_v1';records=[]
    inputs={str(p.relative_to(ROOT)):fingerprint(p) for p in [cache/'train_y.npy',cache/'train_base.npy',
        cache/'completion.json',FEATURES/'cohort.parquet']}
    for seed in SEEDS:
        anchor_file=core/f'anchors_{seed}.npy';anchor=np.load(anchor_file);local=np.searchsorted(train_ids,anchor)
        np.testing.assert_array_equal(train_ids[local],anchor);assert len(anchor)==199248 and (real[local]>75).all()
        inputs[str(anchor_file.relative_to(ROOT))]=fingerprint(anchor_file)
        for kind in ['EP','DONOR','NN_LABEL','GAN']:
            if kind=='EP':fake=real[local]
            else:
                path=(scene if kind=='NN_LABEL' else core)/f'{kind}_synthetic_y_{seed}.npy'
                fake=np.load(path).astype('float64');inputs[str(path.relative_to(ROOT))]=fingerprint(path)
            assert np.isfinite(fake).all() and (fake>75).all()
            for loss in ['MSE','W2']:
                w=np.where(real>75,2.,1.) if loss=='W2' else np.ones(len(real))
                wf=np.where(fake>75,2.,1.) if loss=='W2' else np.ones(len(fake))
                total=w+np.bincount(local,weights=wf,minlength=len(real))
                total_y=w*real+np.bincount(local,weights=wf*fake,minlength=len(real));mean=total_y/total
                explicit=float(np.sum(w*(prediction-real)**2)+np.sum(wf*(prediction[local]-fake)**2))
                constant=float(np.sum(w*(real-mean)**2)+np.sum(wf*(fake-mean[local])**2))
                collapsed=float(np.sum(total*(prediction-mean)**2)+constant)
                np.testing.assert_allclose(explicit,collapsed,rtol=1e-12,atol=1e-6)
                np.testing.assert_allclose(total.sum(),w.sum()+wf.sum(),rtol=0,atol=0)
                affected=np.unique(local);shift=mean[affected]-real[affected]
                records.append(dict(kind=kind,loss=loss,seed=seed,n_real=len(real),n_extra=len(fake),distinct_anchors=len(affected),
                    explicit_weighted_SSE=explicit,collapsed_plus_constant_SSE=collapsed,relative_error=abs(explicit-collapsed)/explicit,
                    target_shift_mean=float(shift.mean()),target_shift_MAE=float(abs(shift).mean()),target_shift_q95=float(np.quantile(abs(shift),.95)),
                    pure_repetition_targets_unchanged=bool(np.array_equal(mean,real)) if kind=='EP' else None))
    table=pd.DataFrame(records);table.to_csv(output/'identity_checks.csv',index=False)
    write_json(output/'verification.json',dict(status='passed',checks=len(records),all_real_rows=1992472,
        training_only=True,new_predictor_fits=0,new_development_predictions=0,no_2025_access=True,
        source_sha256=fingerprint(ROOT/'src/audit_label_identity.py'),inputs_sha256=inputs,finished_at=stamp()))
    print('PASS 24 TRAIN-only weighted objective identities; no new fit or development evaluation',flush=True)


if __name__=='__main__':main()
