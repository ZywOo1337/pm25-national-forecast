"""Conditional-law-preserving crossing of row/episode policies and phase/severity composition."""
import argparse
import json
import shutil
import numpy as np
import pandas as pd
import torch
from national_gan import ROOT, BASE, SEEDS, fingerprint, write_json
from national_event_sampling import EventStudy
from national_matched_train import MatchedForecast

OLD = ROOT / 'results/national_event_sampling_v1'
OUTPUT = ROOT / 'results/national_event_composition_v1'
ARMS = {'ROW_CROW':('ROW','ROW'), 'EPISODE_CROW':('EPISODE','ROW'),
        'ROW_CEPISODE':('ROW','EPISODE'), 'EPISODE_CEPISODE':('EPISODE','EPISODE')}
CLASSES = ['onset_mid','onset_extreme','persistent_high_mid','persistent_high_extreme']


def classify(inv):
    assert inv.stage.isin(['onset','persistent_high']).all()
    return np.char.add(inv.stage.to_numpy(dtype=str), np.where(inv.extreme.to_numpy(), '_extreme', '_mid'))


def sample_conditional(inv, policy, quota, seed):
    """Condition native row laws on strata, retaining WHOLE-unit sizes for episode mass."""
    assert policy in ['ROW', 'EPISODE'] and set(quota) == set(CLASSES)
    assert all(isinstance(q, (int, np.integer)) and q >= 0 for q in quota.values())
    ids = inv.cohort_index.to_numpy(dtype='int64')
    labels = classify(inv)
    if policy == 'EPISODE':
        _, inverse, sizes = np.unique(inv.episode_key, return_inverse=True, return_counts=True)
        weights = 1. / sizes[inverse]
    else: weights = np.ones(len(inv), dtype='float64')
    rng = np.random.default_rng(seed)
    draws = []
    for group in CLASSES:
        positions = np.flatnonzero(labels == group)
        assert len(positions), f'Empty training stratum {group}'
        cdf = np.cumsum(weights[positions], dtype='float64')
        cdf /= cdf[-1]
        draws.append(ids[positions[np.searchsorted(cdf, rng.random(quota[group]), side='right')]])
    anchor = np.concatenate(draws)
    return anchor[rng.permutation(len(anchor))]


def prepare():
    assert json.loads((OLD / 'verification.json').read_text(encoding='utf-8'))['status'] == 'passed'
    inv = pd.read_parquet(OLD / 'high_candidate_inventory.parquet')
    inv['stratum'] = classify(inv)
    lookup = inv.set_index('cohort_index')
    sources = ['src/national_event_composition.py','src/national_event_sampling.py',
        'src/national_gan.py','src/national_train.py','src/national_matched_train.py','EVENT_COMPOSITION_PROTOCOL.md']
    locked = dict(seeds=SEEDS, arms=ARMS, ratio=.10, classes=CLASSES,
        sources={p:fingerprint(ROOT/p) for p in sources},
        old_protocol_sha256=fingerprint(OLD/'protocol_lock.json'),
        inventory_sha256=fingerprint(OLD/'high_candidate_inventory.parquet'),
        cohort_sha256=fingerprint(BASE/'cohort.parquet'),
        air_stats_sha256=fingerprint(BASE/'preprocessor_air.npz'),
        met_stats_sha256=fingerprint(BASE/'preprocessor_weather.npz'))
    # JSON normalizes tuples to lists; normalize before checking resume.
    locked = json.loads(json.dumps(locked))
    lockpath = OUTPUT/'protocol_lock.json'
    if lockpath.exists(): assert json.loads(lockpath.read_text(encoding='utf-8')) == locked
    else:
        write_json(lockpath, locked)
        for p in sources: shutil.copy2(ROOT/p, OUTPUT/p.replace('/','_'))
    quotas = {}; provenance = []; summaries = []
    for seed in SEEDS:
        for composition in ['ROW','EPISODE']:
            anchor = np.load(OLD/composition/f'anchors_{seed}.npy')
            quota = lookup.loc[anchor].stratum.value_counts().reindex(CLASSES, fill_value=0)
            quotas[(composition,seed)] = {g:int(quota[g]) for g in CLASSES}
        for arm, (policy, composition) in ARMS.items():
            directory = OUTPUT/arm; directory.mkdir(exist_ok=True)
            quota = quotas[(composition,seed)]
            if policy == composition:
                native = OLD/policy
                names = [f'anchors_{seed}.npy',f'ROS_10_{seed}.pt',f'ROS_10_{seed}.json',
                    f'ROS_10_{seed}_history.csv',f'ROS_10_{seed}_validation.parquet',f'ROS_10_{seed}_development_test.parquet']
                for name in names:
                    source, dest = native/name, directory/name
                    digest = fingerprint(source)
                    if dest.exists(): assert fingerprint(dest) == digest
                    else: shutil.copy2(source, dest)
                    provenance.append(dict(arm=arm,seed=seed,source=str(source.relative_to(ROOT)),filename=name,sha256=digest))
                anchor = np.load(directory/f'anchors_{seed}.npy')
            else:
                anchor = sample_conditional(inv, policy, quota, seed)
                path = directory/f'anchors_{seed}.npy'
                if path.exists(): np.testing.assert_array_equal(np.load(path), anchor)
                else: np.save(path, anchor)
            picked = lookup.loc[anchor]
            actual = picked.stratum.value_counts().reindex(CLASSES, fill_value=0)
            assert all(int(actual[g]) == quota[g] for g in CLASSES)
            assert len(anchor) == 199248
            summaries.append(dict(arm=arm, policy=policy, composition=composition,seed=seed,
                n_extra=len(anchor), distinct_rows=len(np.unique(anchor)),
                onset_fraction=float(picked.stage.eq('onset').mean()),extreme_fraction=float(picked.extreme.mean()),
                fallback_fraction=float(picked.fallback.mean()), **quota,
                anchors_sha256=fingerprint(directory/f'anchors_{seed}.npy')))
    write_json(OUTPUT/'reuse_provenance.json',provenance)
    pd.DataFrame(summaries).to_csv(OUTPUT/'anchor_summary.csv',index=False)
    write_json(OUTPUT/'quotas.json',[dict(composition=c,seed=s,counts=q) for (c,s),q in quotas.items()])
    return inv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','train','evaluate','all'],default='all')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    prepare()
    if args.stage == 'prepare': return
    study = EventStudy(OUTPUT)
    if args.stage in ['all','train']:
        for seed in SEEDS:
            for arm, (policy, composition) in ARMS.items():
                if policy == composition: continue
                study.output, study.active_arm = OUTPUT/arm, arm
                anchor = torch.tensor(np.load(study.output/f'anchors_{seed}.npy'),device='cuda')
                study.fit_candidate(seed,'ROS',.10,anchor,None,None,None)
        baseline = pd.read_csv(BASE/'metrics.csv')
        choices = []
        for arm in ARMS:
            for seed in SEEDS:
                info = json.loads((OUTPUT/arm/f'ROS_10_{seed}.json').read_text(encoding='utf-8'))
                assert info['status'] == 'complete'
                base_score = float(baseline.loc[baseline.method.eq('air_met_LSTM') & baseline.seed.eq(seed)
                    & baseline.split.eq('validation'),'selection_score'].iloc[0])
                candidate = info['validation']['selection_score']
                choices.append(dict(arm=arm,seed=seed,ratio=.10 if candidate < base_score else 0.,
                    base_validation_score=base_score,candidate_validation_score=candidate))
        frozen = dict(status='frozen_before_new_development_predictions',choices=choices,
            note='Native reused 2023 predictions were already viewed; all 2023 remains development.')
        path = OUTPUT/'selection.json'
        if path.exists(): assert json.loads(path.read_text(encoding='utf-8')) == frozen
        else: write_json(path,frozen)
    if args.stage == 'train': return
    choices = json.loads((OUTPUT/'selection.json').read_text(encoding='utf-8'))['choices']
    for choice in choices:
        arm,seed = choice['arm'],choice['seed']
        study.output,study.active_arm = OUTPUT/arm,arm
        if ARMS[arm][0] != ARMS[arm][1]:
            state = torch.load(study.output/f'ROS_10_{seed}.pt',map_location='cuda',weights_only=True)
            model = MatchedForecast(state['stations'],38).cuda(); model.load_state_dict(state['state_dict'])
            study.save_predictions('ROS_10',seed,'development_test',study.predict(model,'development_test'))
            del model;torch.cuda.empty_cache()
        for split in ['validation','development_test']:
            source = study.output/f'ROS_10_{seed}_{split}.parquet' if choice['ratio'] else BASE/f'air_met_LSTM_{seed}_{split}.parquet'
            shutil.copy2(source,OUTPUT/f'{arm}_selected_{seed}_{split}.parquet')
    write_json(OUTPUT/'completion.json',dict(status='complete',new_fits=6,reused_fits=6))
    study.log('COMPOSITION CROSS COMPLETE: 6 new + 6 immutable reused fits')


if __name__ == '__main__': main()
