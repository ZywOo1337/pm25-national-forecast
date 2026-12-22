"""Stage 2: development rolling backtests and a weak ventilation-prior ablation.

No previously inspected 2023-2025 test records are evaluated by this script.
The prior is an observational sign regularizer, not a PDE or causal guarantee.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from run_experiments import ROOT, metrics

CITIES = ['changsha', 'zhuzhou', 'xiangtan']
METHODS = ['Persistence', 'Ridge_sequence', 'RF_sequence', 'LSTM', 'LSTM_weighted', 'LSTM_prior', 'LSTM_weighted_prior']


def season_index(dates):
    return (pd.DatetimeIndex(dates).month.to_numpy() % 12 // 3).astype('int64')


def read_raw(city):
    raw = pd.read_csv(ROOT / 'data' / f'{city}.csv', parse_dates=['date']).set_index('date').sort_index()
    # Stage 2 is explicitly a development study of 2020-2022.
    return raw.loc[:'2022-12-31'].reindex(pd.date_range(raw.index.min(), '2022-12-31', name='date'))


def build_sequences(raw, length=7):
    values = raw.to_numpy(dtype=np.float32)
    windows, labels, origins, targets = [], [], [], []
    for origin in range(length - 1, len(raw) - 1):
        target = values[origin + 1, raw.columns.get_loc('PM2.5')]
        if not np.isfinite(target):
            continue
        assert raw.index[origin + 1] - raw.index[origin] == pd.Timedelta(days=1)
        windows.append(values[origin - length + 1:origin + 1])
        labels.append(target)
        origins.append(raw.index[origin])
        targets.append(raw.index[origin + 1])
    return np.stack(windows), np.array(labels), pd.DatetimeIndex(origins), pd.DatetimeIndex(targets)


def prior_table(raw, train_origin_end, evaluation_year):
    # Shift on the full calendar BEFORE dropping incomplete observations.
    d = raw.copy()
    d['next_PM25'] = d['PM2.5'].shift(-1)
    d['WS10'] = np.hypot(d.U10, d.V10)
    d['VC10_proxy'] = d.BLH * d.WS10
    d['log_VC10'] = np.log1p(d.VC10_proxy.clip(lower=0))
    d['season'] = season_index(d.index)
    d = d.loc[:train_origin_end]
    rows, enabled = [], []
    for season, frame in d.groupby('season'):
        paired = frame[['next_PM25', 'log_VC10']].dropna()
        corr = paired.corr(method='pearson').iloc[0, 1]
        enabled.append(int(season)) if len(paired) >= 60 and corr <= -.05 else None
        for target in ['PM2.5', 'next_PM25']:
            for feature in ['BLH', 'WS10', 'VC10_proxy', 'MDA8']:
                pair = frame[[target, feature]].dropna()
                rows.append({'evaluation_year': evaluation_year, 'train_origin_end': str(train_origin_end.date()),
                    'season': int(season), 'target': target, 'feature': feature, 'n': len(pair),
                    'pearson': pair.corr(method='pearson').iloc[0, 1],
                    'spearman': pair.corr(method='spearman').iloc[0, 1],
                    'prior_enabled': int(season) in enabled})
    return rows, enabled


def sign_prior(prediction, ventilation, seasons, enabled):
    """Squared positive correlation hinge, computed within training seasons."""
    penalties, active = [], []
    for season in enabled:
        selected = (seasons == season) & torch.isfinite(ventilation)
        if int(selected.sum()) < 8:
            continue
        p, v = prediction[selected], ventilation[selected]
        p, v = p - p.mean(), v - v.mean()
        correlation = (p * v).mean() / torch.sqrt(p.square().mean() * v.square().mean() + 1e-8)
        penalties.append(torch.relu(correlation).square())
        active.append((correlation > 0).float())
    if not penalties:
        return prediction.sum() * 0, 0.
    return torch.stack(penalties).mean(), float(torch.stack(active).mean().detach())


class ResidualLSTM(nn.Module):
    def __init__(self, features, hidden=48):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, persistence):
        hidden, _ = self.encoder(x)
        return self.head(hidden[:, -1]).squeeze(-1) + persistence


def fit_lstm(x_train, y_train, base_train, vent_train, season_train,
             x_val, y_val, base_val, enabled, seed, weighted, prior, output, max_epochs=80):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ResidualLSTM(x_train.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    target_mean, target_std = float(y_train.mean()), float(y_train.std())
    target_std = max(target_std, 1.)
    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(a, dtype=dtype, device=device)
    tx, ty = tensor(x_train), tensor((y_train - target_mean) / target_std)
    tb = tensor((base_train - target_mean) / target_std)
    tv, ts = tensor(vent_train), tensor(season_train, torch.int64)
    weights = tensor(np.where(y_train > 75, 2., 1.) if weighted else np.ones(len(y_train)))
    vx, vb = tensor(x_val), tensor((base_val - target_mean) / target_std)
    best, best_state, stale = float('inf'), None, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(len(tx), device=device)
        batch_losses = []
        for batch in permutation.split(128):
            pred = model(tx[batch], tb[batch])
            mse = (weights[batch] * (pred - ty[batch]).square()).sum() / weights[batch].sum()
            penalty, active = sign_prior(pred, tv[batch], ts[batch], enabled)
            loss = mse + (.1 * penalty if prior else 0.)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite LSTM loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            batch_losses.append([float(mse.detach()), float(penalty.detach()), active])
        model.eval()
        with torch.no_grad():
            val_prediction = np.maximum(0, model(vx, vb).cpu().numpy() * target_std + target_mean)
        score = metrics(y_val, val_prediction)['selection_score']
        averages = np.mean(batch_losses, axis=0)
        history.append({'epoch': epoch, 'mse_loss': averages[0], 'prior_loss': averages[1],
                        'prior_active_fraction': averages[2], 'validation_score': score})
        if score < best - .001:
            best, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 20 and stale >= 12:
            break
    model.load_state_dict(best_state)
    model.eval()
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output / 'training.csv', index=False)
    torch.save({'state_dict': best_state, 'features': x_train.shape[-1], 'hidden': 48,
                'target_mean': target_mean, 'target_std': target_std, 'seed': seed,
                'best_epoch': best_epoch, 'weighted': weighted, 'prior': prior,
                'enabled_seasons': enabled}, output / 'model.pt')
    details = {'epochs_run': epoch, 'best_epoch': best_epoch, 'validation_score': best,
               'seconds': time.perf_counter() - start, 'prior_lambda': .1 if prior else 0.,
               'mean_prior_loss': float(np.mean([h['prior_loss'] for h in history])),
               'mean_prior_active_fraction': float(np.mean([h['prior_active_fraction'] for h in history])),
               'enabled_seasons': enabled, 'train_weight': 2. if weighted else 1.}
    (output / 'training_summary.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    def predict(x, base):
        with torch.no_grad():
            return np.maximum(0, model(tensor(x), tensor((base-target_mean)/target_std)).cpu().numpy()*target_std+target_mean)
    return predict, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='temporal_v1')
    parser.add_argument('--years', nargs='+', type=int, default=[2020, 2021, 2022])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2026])
    parser.add_argument('--cities', nargs='+', default=CITIES)
    parser.add_argument('--max-epochs', type=int, default=80)
    args = parser.parse_args()
    assert set(args.years).issubset({2020, 2021, 2022})
    output = ROOT / 'results' / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    metadata = {'arguments': vars(args), 'status': 'running', 'purpose': 'exploratory development rolling backtest',
        'fold_rule': 'evaluation Y; validation Y-1; train targets before Y-1',
        'selection_rule': 'validation mean of overall RMSE and RMSE(y>75)',
        'window_days': 7, 'seed_sd_is_not_confidence_interval': True,
        'prior': 'lambda=.1, within-origin-season positive correlation hinge against log1p(BLH*hypot(U10,V10)); training-only eligibility n>=60 and Pearson<=-.05',
        'not_implemented': ['LSTM GAN generator', 'affinity propagation clustering', 'chemical oxidant prior', 'PDE constraints'],
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'source_hash': json.loads((ROOT/'data/audit.json').read_text(encoding='utf-8'))['sha256']}
    snapshot = output / 'source_snapshot'
    snapshot.mkdir()
    for source in (ROOT/'src').glob('*.py'):
        shutil.copy2(source, snapshot/source.name)
    (output/'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    rows, sizes, priors = [], [], []
    start = time.perf_counter()
    try:
        for city in args.cities:
            raw = read_raw(city)
            x, y, origins, dates = build_sequences(raw)
            pm_index = raw.columns.get_loc('PM2.5')
            ventilation = np.log1p(np.maximum(0, x[:, -1, raw.columns.get_loc('BLH')] *
                np.hypot(x[:, -1, raw.columns.get_loc('U10')], x[:, -1, raw.columns.get_loc('V10')])))
            seasons = season_index(origins)
            for year in args.years:
                masks = {'train': dates.year < year-1, 'validation': dates.year == year-1, 'evaluation': dates.year == year}
                assert all(mask.any() for mask in masks.values())
                assert dates[masks['train']].max() < dates[masks['validation']].min()
                assert dates[masks['validation']].max() < dates[masks['evaluation']].min()
                last_train_origin = origins[masks['train']].max()
                learned_days = raw.loc[:last_train_origin]
                imputer = SimpleImputer(strategy='median').fit(learned_days)
                scale = StandardScaler().fit(imputer.transform(learned_days))
                filled = imputer.transform(pd.DataFrame(x.reshape(-1, x.shape[-1]), columns=raw.columns))
                transformed = scale.transform(filled).reshape(x.shape)
                transformed = np.concatenate([transformed, np.isnan(x).astype(float)], axis=-1).astype('float32')
                base = x[:, -1, pm_index].copy()
                base[np.isnan(base)] = imputer.statistics_[pm_index]
                fold_dir = output / city / str(year)
                fold_dir.mkdir(parents=True)
                joblib.dump({'imputer': imputer, 'scaler': scale, 'features': raw.columns.tolist(), 'window': 7}, fold_dir/'preprocessing.joblib')
                prior_rows, enabled = prior_table(raw, last_train_origin, year)
                priors.extend([{'city': city, **r} for r in prior_rows])
                for split, mask in masks.items():
                    sizes.append({'city': city, 'evaluation_year': year, 'split': split, 'n': int(mask.sum()),
                        'high_n': int((y[mask]>75).sum()), 'first_target': str(dates[mask].min().date()),
                        'last_target': str(dates[mask].max().date()), 'preprocessing_last_day': str(last_train_origin.date())})
                pd.DataFrame(sizes).to_csv(output/'split_counts.csv', index=False)
                pd.DataFrame(priors).to_csv(output/'prior_audit.csv', index=False)
                tr, va, ev = [masks[s] for s in ['train', 'validation', 'evaluation']]
                print(f'{city} {year}: train/val/eval={tr.sum()}/{va.sum()}/{ev.sum()}, prior seasons={enabled}', flush=True)
                def save(method, seed, predictor, details):
                    model_dir = fold_dir / str(seed) / method
                    model_dir.mkdir(parents=True, exist_ok=True)
                    for split in ['validation', 'evaluation']:
                        mask = masks[split]
                        predicted = np.asarray(predictor(transformed[mask], base[mask]))
                        result = metrics(y[mask], predicted)
                        rows.append({'city': city, 'evaluation_year': year, 'seed': seed, 'method': method,
                                     'split': split, **details, **result})
                        pd.DataFrame({'origin_date': origins[mask], 'target_date': dates[mask],
                                      'observed': y[mask], 'predicted': predicted}).to_csv(model_dir/f'{split}.csv', index=False)
                    pd.DataFrame(rows).to_csv(output/'metrics.csv', index=False)
                for seed in args.seeds:
                    seed_start = time.perf_counter()
                    save('Persistence', seed, lambda a,b:b, {})
                    flat_train, flat_val = transformed[tr].reshape(tr.sum(), -1), transformed[va].reshape(va.sum(), -1)
                    candidates = []
                    for alpha in [10., 100., 1000.]:
                        model = Ridge(alpha=alpha).fit(flat_train, y[tr])
                        candidates.append((metrics(y[va], np.maximum(0, model.predict(flat_val)))['selection_score'], alpha, model))
                    _, alpha, model = min(candidates, key=lambda r:r[0])
                    save('Ridge_sequence', seed, lambda a,b:np.maximum(0, model.predict(a.reshape(len(a), -1))), {'alpha': alpha})
                    joblib.dump(model, fold_dir/str(seed)/'Ridge_sequence/model.joblib')
                    model = RandomForestRegressor(n_estimators=200, max_features=.8, min_samples_leaf=3,
                                                   n_jobs=4, random_state=seed).fit(flat_train, y[tr])
                    save('RF_sequence', seed, lambda a,b:np.maximum(0, model.predict(a.reshape(len(a), -1))), {})
                    joblib.dump(model, fold_dir/str(seed)/'RF_sequence/model.joblib')
                    for method, weighted, prior in [('LSTM',False,False), ('LSTM_weighted',True,False),
                                                    ('LSTM_prior',False,True), ('LSTM_weighted_prior',True,True)]:
                        predictor, details = fit_lstm(transformed[tr], y[tr], base[tr], ventilation[tr], seasons[tr],
                            transformed[va], y[va], base[va], enabled, seed, weighted, prior,
                            fold_dir/str(seed)/method, args.max_epochs)
                        save(method, seed, predictor, details)
                        print(f'  {method} seed={seed}: epoch={details["best_epoch"]}/{details["epochs_run"]}, {details["seconds"]:.1f}s', flush=True)
                        del predictor
                    print(f'Completed {city} {year} seed={seed}; group {time.perf_counter()-seed_start:.1f}s; total {time.perf_counter()-start:.1f}s', flush=True)
        metadata['status'] = 'complete'
    except Exception:
        metadata['status'] = 'failed'
        raise
    finally:
        metadata['elapsed_seconds'] = time.perf_counter()-start
        (output/'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
