"""Verify source locking, real/synthetic separation, generator replay and forecast reload."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from national_gan import Study,SequenceGenerator,BASE,ROOT,SEEDS,fingerprint,write_json
from national_matched_train import MatchedForecast
from national_train import score,gather
from report_national_comparison import aligned

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-name',default='national_gan_v1')
    parser.add_argument('--generator-only',action='store_true');args=parser.parse_args()
    output=ROOT/'results'/args.run_name
    lock=json.loads((output/'protocol_lock.json').read_text(encoding='utf-8'))
    if lock.get('schema_version')==2:
        assert lock['source_sha256']==fingerprint(ROOT/'src/national_gan_v2.py')
        assert lock['helper_sha256']==fingerprint(ROOT/'src/national_gan.py')
        for name,expected in lock['cache_hashes'].items():assert fingerprint(output/'cache'/name)==expected
    else:
        assert lock['source_sha256']==fingerprint(ROOT/'src/national_gan.py')
    assert lock['base_cohort_sha256']==fingerprint(BASE/'cohort.parquet')
    assert lock['base_air_preprocessor_sha256']==fingerprint(BASE/'preprocessor_air.npz')
    assert lock['base_weather_preprocessor_sha256']==fingerprint(BASE/'preprocessor_weather.npz')
    base_config=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
    from national_train import DATA
    for filename,expected_hash in base_config['data_sha256'].items():
        assert fingerprint(DATA/filename)==expected_hash,f'Original data changed: {filename}'
    study=Study(output);pool=np.load(output/'cache/gan_pool_ids.npy');pool_lookup=pd.Index(pool)
    diagnostic=np.load(output/'cache/diagnostic_ids.npy')
    assert study.index.iloc[pool].split.eq('train').all() and study.index.iloc[diagnostic].split.eq('train').all()
    assert not np.intersect1d(pool,diagnostic).size
    meta=json.loads((output/'cache/metadata.json').read_text(encoding='utf-8'))
    assert meta['gan_pool_sha256']==fingerprint(output/'cache/gan_pool_ids.npy')
    assert not study.index.duplicated(['station','target_date']).any()
    clusters=np.load(output/'cache/gan_pool_clusters.npy')
    model_comparisons=[];generator_comparisons=[]
    for seed in lock['seeds']:
        if not args.generator_only:
            selection=json.loads((output/f'selection_{seed}.json').read_text(encoding='utf-8'));assert selection['status']=='complete'
        gan=json.loads((output/f'gan_{seed}.json').read_text(encoding='utf-8'));assert gan['status']=='complete' and gan['epochs']==lock['gan_epochs']
        synthetic=json.loads((output/f'synthetic_{seed}.json').read_text(encoding='utf-8'))
        assert synthetic['synthetic_sha256']==fingerprint(output/f'synthetic_{seed}_joint.npy')
        anchor=np.load(output/f'synthetic_{seed}_anchor_ids.npy');fake=np.load(output/f'synthetic_{seed}_joint.npy',mmap_mode='r')
        assert study.index.iloc[anchor].split.eq('train').all()
        assert (study.labels[anchor]>75).all() and np.isfinite(fake).all() and (fake>=0).all() and (fake[:,-1,0]>75).all()
        assert len(fake)==int(np.ceil(len(study.positions['train'])*.1))
        assert not np.array_equal(fake[:,-1,0],study.labels[anchor])
        saved=torch.load(output/f'generator_{seed}.pt',map_location='cuda',weights_only=True)
        if saved.get('architecture')=='tail_label_head_v2':
            from national_gan_v2 import TailGenerator
            g=TailGenerator(saved['stations'],saved['clusters'],saved['mean'],saved['std'],saved['label_mean'],saved['label_std']).cuda()
        else:
            g=SequenceGenerator(saved['stations'],saved['clusters'],saved['mean'],saved['std'],saved['high_scale']).cuda()
        g.load_state_dict(saved['state_dict']);g.eval()
        ids=torch.tensor(anchor[:2048],device='cuda');pidx=pool_lookup.get_indexer(anchor[:2048]);assert (pidx>=0).all()
        cluster=torch.tensor(clusters[pidx],device='cuda')
        rng=torch.Generator(device='cuda').manual_seed(seed+20000)
        with torch.inference_mode():
            z=g(torch.randn(2048,8,16,device='cuda',generator=rng),study.stations[ids],cluster,study.season[ids],
                torch.ones(2048,device='cuda'),gather(study.weather,study.days[ids],study.grids[ids])[:,:,:13])
            regenerated=g.inverse(z).cpu().numpy()
        np.testing.assert_allclose(regenerated,fake[:2048],rtol=1e-6,atol=1e-5)
        generator_comparisons.append(dict(seed=seed,n=2048,max_difference=float(np.max(abs(regenerated-fake[:2048]))),
                                          labels_differ_from_real_anchors=True,n_synthetic=len(fake)))
        del g;torch.cuda.empty_cache()
        if args.generator_only:continue
        for candidate in selection['candidates']:
            name=f'{candidate["kind"]}_{int(candidate["ratio"]*100):02d}'
            assert fingerprint(output/f'{name}_{seed}.pt')==candidate['checkpoint_sha256']
            saved=torch.load(output/f'{name}_{seed}.pt',map_location='cuda',weights_only=True)
            model=MatchedForecast(saved['stations'],38).cuda();model.load_state_dict(saved['state_dict'])
            for split in ['validation','development_test']:
                f=pd.read_parquet(output/f'{name}_{seed}_{split}.parquet').reset_index(drop=True)
                reference=pd.read_parquet(BASE/f'air_met_LSTM_{seed}_{split}.parquet').reset_index(drop=True)
                aligned(reference,f)
                prediction=study.predict(model,split)
                np.testing.assert_allclose(prediction,f.prediction,rtol=1e-6,atol=1e-5)
                if split=='validation':
                    for key,value in score(f.y,prediction).items():np.testing.assert_allclose(value,candidate['validation'][key],rtol=1e-9,atol=1e-9)
                model_comparisons.append(dict(name=name,seed=seed,split=split,n=len(f),max_difference=float(np.max(abs(prediction-f.prediction.to_numpy())))))
            del model;torch.cuda.empty_cache();print(f'PASS {name} seed={seed}',flush=True)
        for kind,chosen in selection['selections'].items():
            for split in ['validation','development_test']:
                source=BASE/f'air_met_LSTM_{seed}_{split}.parquet' if chosen['ratio']==0 else output/f'{chosen["model_name"]}_{seed}_{split}.parquet'
                assert fingerprint(source)==fingerprint(output/f'{kind}_selected_{seed}_{split}.parquet')
    write_json(output/'verification.json',dict(status='passed',source_and_preprocessors_locked=True,
                scope='generator_only' if args.generator_only else 'generators_and_forecasts',
                gan_pool_training_only=True,forecast_inputs='past seven days only; class condition absent from predictor',
                generator_replay=generator_comparisons,forecast_model_reload=model_comparisons))
    print(f'PASS: {len(generator_comparisons)} generators replayed; {len(model_comparisons)} complete-split forecast comparisons.')

if __name__=='__main__':main()
