"""Train-only counting-unit controls; repeat real rows, with no new predictor features."""
import argparse
import json
import math
import shutil
import numpy as np
import pandas as pd
import torch
from national_gan import ROOT, DATA, BASE, Study, SEEDS, fingerprint, write_json, stamp
from national_matched_train import MatchedForecast
from audit_pollution_events import segments, stages
from national_train import score

ARMS = ['ROW', 'GRID_DAY', 'EPISODE']
OUTPUT = ROOT / 'results/national_event_sampling_v1'
AUDIT = ROOT / 'results/national_event_audit_v1'


def sample_units(row_ids, keys, count, seed):
    """Equal mass per unit, equal mass per row within unit; reproducible common uniforms."""
    row_ids = np.asarray(row_ids, dtype='int64')
    unique, inverse, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind='stable')
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    rng = np.random.default_rng(seed)
    units = np.floor(rng.random(count) * len(unique)).astype('int64')
    within = np.floor(rng.random(count) * sizes[units]).astype('int64')
    return row_ids[order[offsets[units] + within]], len(unique)


def inventory(index, raw):
    train = np.flatnonzero(index.split.eq('train'))
    high = train[index.label_pm25.to_numpy()[train] > 75]
    rows = index.iloc[high]
    assert rows.target_date.between('2015-01-01', '2021-12-31').all()
    date_axis = pd.DatetimeIndex(pd.read_parquet(DATA / 'tensor_dates.parquet').date)
    mapping = np.load(DATA / 'station_to_weather_grid.npy')
    days = rows.target_date_index.to_numpy()
    stations = rows.station_index.to_numpy()
    grids = rows.weather_grid_index.to_numpy()
    np.testing.assert_array_equal(grids, mapping[stations])
    np.testing.assert_array_equal(raw[days, stations, 0], rows.label_pm25)
    episodes = pd.read_parquet(AUDIT / 'training_grid_episodes.parquet')
    grid_episode = np.full((len(date_axis), int(mapping.max()) + 1), -1, dtype='int32')
    for e in episodes.itertuples(index=False):
        start, end = date_axis.get_indexer([e.start_date, e.end_date])
        assert start >= 0 and end >= start
        assert (grid_episode[start:end+1, e.grid_index] == -1).all()
        grid_episode[start:end+1, e.grid_index] = e.episode_id
    keys = grid_episode[days, grids].astype('int64')
    fallback = keys < 0
    period = (date_axis >= '2015-01-01') & (date_axis <= '2021-12-31')
    period_start = int(np.flatnonzero(period)[0])
    # Station segmentation reads only training calendar days; NaN and <=75 split runs.
    for station in np.unique(stations[fallback]):
        positions = np.flatnonzero(fallback & (stations == station))
        bounds = segments(np.asarray(raw[period, station, 0]))
        starts = np.array([a for a, b in bounds]) + period_start
        ends = np.array([b for a, b in bounds]) + period_start
        run = np.searchsorted(starts, days[positions], side='right') - 1
        assert (run >= 0).all() and (days[positions] < ends[run]).all()
        keys[positions] = -(int(station) * len(date_axis) + starts[run] + 1)
    assert (keys[fallback] < 0).all()
    previous = raw[days-1, stations, 0]
    assert np.isfinite(previous).all()
    result = pd.DataFrame(dict(cohort_index=high, station=rows.station.to_numpy(),
        target_date=rows.target_date.to_numpy(), row_key=high,
        grid_day_key=grids * len(date_axis) + days, episode_key=keys,
        fallback=fallback, stage=stages(rows.label_pm25.to_numpy(), previous),
        extreme=rows.label_pm25.to_numpy() > 150,
        label_pm25=rows.label_pm25.to_numpy()))
    metadata = dict(training_rows=len(train), high_candidate_rows=len(high),
        grid_day_units=int(result.grid_day_key.nunique()),
        eligible_grid_episode_units=int(result.loc[~fallback, 'episode_key'].nunique()),
        fallback_station_episode_units=int(result.loc[fallback, 'episode_key'].nunique()),
        episode_total_units=int(result.episode_key.nunique()), fallback_rows=int(fallback.sum()),
        cutoff=str(rows.target_date.max()), event_proxy_not_physical_independence=True)
    return result, metadata


class EventStudy(Study):
    def __init__(self, output):
        super().__init__(output)
        self.root_output = output
        self.active_arm = 'SETUP'

    def log(self, message):
        line = stamp() + ' ' + self.active_arm + ' ' + message
        print(line, flush=True)
        with (self.root_output / 'progress.log').open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'train', 'evaluate', 'all'], default='all')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = ['src/national_event_sampling.py', 'src/national_gan.py',
               'src/national_matched_train.py', 'src/national_train.py',
               'src/audit_pollution_events.py', 'EVENT_SAMPLING_PROTOCOL.md']
    locked = dict(seeds=SEEDS, arms=ARMS, extra_ratio=.10, no_GAN=True,
        cohort_sha256=fingerprint(BASE / 'cohort.parquet'),
        air_preprocessor_sha256=fingerprint(BASE / 'preprocessor_air.npz'),
        weather_preprocessor_sha256=fingerprint(BASE / 'preprocessor_weather.npz'),
        episodes_sha256=fingerprint(AUDIT / 'training_grid_episodes.parquet'),
        sources={p:fingerprint(ROOT / p) for p in sources})
    lockpath = OUTPUT / 'protocol_lock.json'
    if lockpath.exists():
        assert json.loads(lockpath.read_text(encoding='utf-8')) == locked, 'Changed source/protocol: new run needed'
    else:
        write_json(lockpath, locked)
        for p in sources:
            shutil.copy2(ROOT / p, OUTPUT / PathName(p))
    study = EventStudy(OUTPUT)
    inv, counts = inventory(study.index, study.raw)
    inventory_path = OUTPUT / 'high_candidate_inventory.parquet'
    if inventory_path.exists():
        pd.testing.assert_frame_equal(inv, pd.read_parquet(inventory_path))
    else:
        inv.to_parquet(inventory_path, index=False)
    count = math.ceil(.10 * counts['training_rows'])
    anchor_summary = []
    for arm, column in zip(ARMS, ['row_key', 'grid_day_key', 'episode_key']):
        directory = OUTPUT / arm
        directory.mkdir(exist_ok=True)
        for seed in SEEDS:
            anchor, units = sample_units(inv.cohort_index, inv[column], count, seed)
            path = directory / f'anchors_{seed}.npy'
            if path.exists(): np.testing.assert_array_equal(anchor, np.load(path))
            else: np.save(path, anchor)
            picked = inv.set_index('cohort_index').loc[anchor]
            anchor_summary.append(dict(arm=arm, seed=seed, n_extra=len(anchor), units=units,
                distinct_rows=len(np.unique(anchor)), distinct_units=int(picked[column].nunique()),
                onset_fraction=float(picked.stage.eq('onset').mean()),
                extreme_fraction=float(picked.extreme.mean()), fallback_fraction=float(picked.fallback.mean()),
                anchors_sha256=fingerprint(path)))
    pd.DataFrame(anchor_summary).to_csv(OUTPUT / 'anchor_summary.csv', index=False)
    write_json(OUTPUT / 'candidate_counts.json', counts)
    study.log('PREPARED ' + json.dumps(counts, ensure_ascii=False))
    if args.stage == 'prepare': return
    if args.stage in ['all', 'train']:
        for seed in SEEDS:
            for arm in ARMS:
                study.output = OUTPUT / arm
                study.active_arm = arm
                anchor = torch.tensor(np.load(study.output / f'anchors_{seed}.npy'), device='cuda')
                # Parent ROS branch repeats genuine inputs and targets. Separate arm dirs prevent collisions.
                study.fit_candidate(seed, 'ROS', .10, anchor, None, None, None)
        baseline = pd.read_csv(BASE / 'metrics.csv')
        selections = []
        for arm in ARMS:
            for seed in SEEDS:
                info = json.loads((OUTPUT / arm / f'ROS_10_{seed}.json').read_text(encoding='utf-8'))
                assert info['status'] == 'complete'
                base_score = float(baseline.loc[baseline.method.eq('air_met_LSTM') & baseline.seed.eq(seed)
                    & baseline.split.eq('validation'), 'selection_score'].iloc[0])
                augment = info['validation']['selection_score'] < base_score
                selections.append(dict(arm=arm, seed=seed, ratio=.10 if augment else 0.,
                    base_validation_score=base_score, candidate_validation_score=info['validation']['selection_score']))
        selection = dict(status='frozen_before_this_run_development_predictions', choices=selections,
            rule='2022 validation only; 2023 already viewed in earlier studies, hence development not blind')
        selection_path = OUTPUT / 'selection.json'
        if selection_path.exists(): assert json.loads(selection_path.read_text(encoding='utf-8')) == selection
        else: write_json(selection_path, selection)
    if args.stage == 'train': return
    selection = json.loads((OUTPUT / 'selection.json').read_text(encoding='utf-8'))
    for chosen in selection['choices']:
        arm, seed = chosen['arm'], chosen['seed']
        study.output, study.active_arm = OUTPUT / arm, arm
        state = torch.load(study.output / f'ROS_10_{seed}.pt', map_location='cuda', weights_only=True)
        model = MatchedForecast(state['stations'], 38).cuda()
        model.load_state_dict(state['state_dict'])
        study.save_predictions('ROS_10', seed, 'development_test', study.predict(model, 'development_test'))
        for split in ['validation', 'development_test']:
            source = study.output / f'ROS_10_{seed}_{split}.parquet' if chosen['ratio'] else BASE / f'air_met_LSTM_{seed}_{split}.parquet'
            shutil.copy2(source, OUTPUT / f'{arm}_selected_{seed}_{split}.parquet')
        del model
        torch.cuda.empty_cache()
    write_json(OUTPUT / 'completion.json', dict(status='complete', fits=9, selections=len(selection['choices'])))
    study.log('ALL FITS AND EVALUATION COMPLETE')


def PathName(p):
    return p.replace('/', '_')


if __name__ == '__main__': main()
