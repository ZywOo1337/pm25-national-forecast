"""Reproducible one-day-ahead PM2.5 baselines and augmentation pilots.

The experiment is retrospective: past-day ERA5 values are treated as available.
No test-period fitting, target imputation, random temporal split or future weather.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 75.0  # Research event cutoff inherited from proposal, not a regulatory classification.


def make_samples(raw):
    raw = raw.sort_index().reindex(pd.date_range(raw.index.min(), raw.index.max(), name='date'))
    x = raw.drop(columns='PM2.5').add_suffix('_lag0')
    for lag in range(7):
        x[f'PM2.5_lag{lag}'] = raw['PM2.5'].shift(lag)
    for window in [3, 7]:
        x[f'PM2.5_mean{window}'] = raw['PM2.5'].rolling(window, min_periods=1).mean()
        x[f'PM2.5_std{window}'] = raw['PM2.5'].rolling(window, min_periods=2).std()
    x['y'] = raw['PM2.5'].shift(-1)
    x['target_date'] = x.index + pd.Timedelta(days=1)
    # Seven calendar days of context. Labels remain observed values only.
    return x.iloc[6:].dropna(subset=['y'])


def split_samples(samples):
    date = samples['target_date']
    parts = [samples.loc[date < '2021-01-01'],
             samples.loc[(date >= '2021-01-01') & (date < '2023-01-01')],
             samples.loc[date >= '2023-01-01']]
    assert all(len(part) > 0 for part in parts)
    assert parts[0].target_date.max() < parts[1].target_date.min()
    assert parts[1].target_date.max() < parts[2].target_date.min()
    assert all((part.index < part.target_date).all() for part in parts)
    return parts


def metrics(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    assert np.isfinite(prediction).all() and np.isfinite(y).all()
    mask = y > THRESHOLD
    rmse = float(np.sqrt(mean_squared_error(y, prediction)))
    tail = float(np.sqrt(mean_squared_error(y[mask], prediction[mask]))) if mask.any() else float('nan')
    return {'RMSE': rmse, 'MAE': float(mean_absolute_error(y, prediction)),
            'R2': float(r2_score(y, prediction)), 'RMSE_above75': tail,
            'bias_above75': float((prediction[mask] - y[mask]).mean()) if mask.any() else float('nan'),
            'precision_above75': float(precision_score(mask, prediction > THRESHOLD, zero_division=0)),
            'recall_above75': float(recall_score(mask, prediction > THRESHOLD, zero_division=0)),
            'F1_above75': float(f1_score(mask, prediction > THRESHOLD, zero_division=0)),
            'n': len(y), 'n_above75': int(mask.sum()), 'selection_score': .5 * (rmse + tail)}


def rf(seed):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=.8,
                                 random_state=seed, n_jobs=4)


def train_gan(joint, seed, epochs, output):
    """Conditional WGAN-GP over tabular lag features and next-day target.

    Conditions are high/other next-day concentration. This is a pilot tabular
    generator, not LSTM, CTGAN, or a physical/chemical model.
    """
    import torch
    from torch import nn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    scaler = StandardScaler().fit(joint)
    data = torch.tensor(scaler.transform(joint), dtype=torch.float32, device=device)
    condition = torch.tensor((joint[:, -1] > THRESHOLD).astype('float32')[:, None], device=device)
    generator = nn.Sequential(nn.Linear(65, 128), nn.LeakyReLU(.2), nn.Linear(128, 128),
                             nn.LeakyReLU(.2), nn.Linear(128, joint.shape[1])).to(device)
    critic = nn.Sequential(nn.Linear(joint.shape[1] + 1, 128), nn.LeakyReLU(.2),
                          nn.Linear(128, 128), nn.LeakyReLU(.2), nn.Linear(128, 1)).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0., .9))
    opt_d = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0., .9))
    losses = []
    start = time.perf_counter()
    for epoch in range(epochs):
        epoch_losses = []
        for _ in range(max(1, int(np.ceil(len(data) / 128)))):
            for _ in range(3):
                idx = torch.randint(len(data), (128,), device=device)
                real, cond = data[idx], condition[idx]
                fake = generator(torch.cat([torch.randn(128, 64, device=device), cond], 1)).detach()
                epsilon = torch.rand(128, 1, device=device)
                mixed = (epsilon * real + (1 - epsilon) * fake).requires_grad_(True)
                mixed_score = critic(torch.cat([mixed, cond], 1))
                gradient = torch.autograd.grad(mixed_score.sum(), mixed, create_graph=True)[0]
                gp = ((gradient.norm(2, dim=1) - 1) ** 2).mean()
                d_loss = critic(torch.cat([fake, cond], 1)).mean() - critic(torch.cat([real, cond], 1)).mean() + 10 * gp
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                opt_d.step()
            for parameter in critic.parameters():
                parameter.requires_grad_(False)
            cond = condition[torch.randint(len(data), (128,), device=device)]
            fake = generator(torch.cat([torch.randn(128, 64, device=device), cond], 1))
            g_loss = -critic(torch.cat([fake, cond], 1)).mean()
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            for parameter in critic.parameters():
                parameter.requires_grad_(True)
            epoch_losses.append([d_loss.item(), g_loss.item(), gp.item()])
        values = np.mean(epoch_losses, axis=0)
        assert np.isfinite(values).all(), 'Non-finite GAN loss'
        losses.append({'epoch': epoch + 1, 'critic': values[0], 'generator': values[1], 'gradient_penalty': values[2]})
        if (epoch + 1) % 20 == 0:
            print(f'GAN {output.name}: {epoch+1}/{epochs}, elapsed {time.perf_counter()-start:.1f}s', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(losses).to_csv(output / 'losses.csv', index=False)
    torch.save({'generator': generator.state_dict(), 'critic': critic.state_dict(),
                'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                'seed': seed, 'epochs': epochs, 'noise_dim': 64, 'data_dim': joint.shape[1]}, output / 'checkpoint.pt')
    # Freeze a candidate pool; rejection thresholds come from training only.
    generator.eval()
    with torch.no_grad():
        arrays = []
        for _ in range(10):
            cond = torch.ones(1000, 1, device=device)
            arrays.append(generator(torch.cat([torch.randn(1000, 64, device=device), cond], 1)).cpu().numpy())
    pool = scaler.inverse_transform(np.concatenate(arrays))
    del generator, critic, opt_g, opt_d, data, condition
    if device == 'cuda':
        torch.cuda.empty_cache()
    return pool, {'device': device, 'seconds': time.perf_counter() - start, 'generated': len(pool)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2026])
    parser.add_argument('--cities', nargs='+', default=['changsha', 'zhuzhou', 'xiangtan'])
    parser.add_argument('--gan-epochs', type=int, default=80)
    parser.add_argument('--with-gan', action='store_true')
    parser.add_argument('--run-name', default='pilot_v1')
    args = parser.parse_args()
    out = ROOT / 'results' / args.run_name
    out.mkdir(parents=True, exist_ok=False)  # Never silently replace a run.
    started = time.perf_counter()
    metadata = {'args': vars(args), 'python': sys.version, 'executable': sys.executable,
                'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                'platform': platform.platform(), 'source_audit': json.loads((ROOT / 'data/audit.json').read_text(encoding='utf-8')),
                'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'status': 'running', 'split_by': 'target_date',
                'train': 'through 2020-12-31', 'validation': '2021-01-01 through 2022-12-31',
                'test': '2023-01-01 through source end',
                'selection': 'minimize mean of validation overall RMSE and validation RMSE(y>75)',
                'refit_on_validation': False, 'target_imputation': False}
    (out / 'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    rows, selections, counts = [], [], []
    try:
        for city in args.cities:
            raw = pd.read_csv(ROOT / 'data' / f'{city}.csv', parse_dates=['date']).set_index('date')
            train, val, test = split_samples(make_samples(raw))
            features = [c for c in train.columns if c not in ['y', 'target_date']]
            imputer = SimpleImputer(strategy='median')
            xt = imputer.fit_transform(train[features])
            xv, xe = imputer.transform(val[features]), imputer.transform(test[features])
            yt, yv, ye = (d.y.to_numpy() for d in [train, val, test])
            for name, frame in zip(['train', 'validation', 'test'], [train, val, test]):
                counts.append({'city': city, 'split': name, 'n': len(frame),
                               'n_above75': int((frame.y > THRESHOLD).sum()),
                               'first_target': str(frame.target_date.min().date()), 'last_target': str(frame.target_date.max().date())})
            pd.DataFrame(counts).to_csv(out / 'split_counts.csv', index=False)
            print(f'{city}: train/val/test={len(train)}/{len(val)}/{len(test)}; train high={(yt>75).sum()}', flush=True)
            city_out = out / city
            city_out.mkdir()
            joblib.dump({'imputer': imputer, 'features': features}, city_out / 'preprocessing.joblib')
            for seed in args.seeds:
                seed_out = city_out / str(seed)
                seed_out.mkdir()
                rng = np.random.default_rng(seed)
                candidates = {}
                for alpha in [1., 10., 100.]:
                    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(xt, yt)
                    candidates.setdefault('Ridge', []).append(({'alpha': alpha}, model))
                candidates['RF'] = [({}, rf(seed).fit(xt, yt))]
                for leaves in [7, 15]:
                    model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=leaves,
                        learning_rate=.05, l2_regularization=1., early_stopping=False, random_state=seed).fit(xt, yt)
                    candidates.setdefault('HistGB', []).append(({'max_leaf_nodes': leaves}, model))
                high_idx = np.flatnonzero(yt > THRESHOLD)
                # Include the no-augmentation option: validation can reject augmentation.
                candidates['RF_weighted'] = [({'weight': 1.}, candidates['RF'][0][1])]
                candidates['RF_oversample'] = [({'ratio': 0.}, candidates['RF'][0][1])]
                for weight in [2., 4.]:
                    model = rf(seed).fit(xt, yt, sample_weight=np.where(yt > THRESHOLD, weight, 1.))
                    candidates['RF_weighted'].append(({'weight': weight}, model))
                for ratio in [.5, 1., 2.]:
                    idx = rng.choice(high_idx, int(len(high_idx) * ratio), replace=True)
                    model = rf(seed).fit(np.concatenate([xt, xt[idx]]), np.concatenate([yt, yt[idx]]))
                    candidates['RF_oversample'].append(({'ratio': ratio}, model))
                if args.with_gan:
                    joint = np.column_stack([xt, yt])
                    pool, diagnostic = train_gan(joint, seed, args.gan_epochs, seed_out / 'gan')
                    # Broad empirical support filter; no claimed chemical consistency.
                    valid = np.isfinite(pool).all(axis=1) & (pool[:, -1] > THRESHOLD)
                    lower, upper = joint.min(axis=0), joint.max(axis=0)
                    span = upper - lower
                    valid &= ((pool >= lower - .1 * span) & (pool <= upper + .1 * span)).all(axis=1)
                    for j, col in enumerate(features + ['y']):
                        if col.startswith(('PM2.5', 'MDA8', 'NO2', 'BLH', 'RH', 'SLP', 'T2m', 'TCC')) or col == 'y':
                            valid &= pool[:, j] >= 0
                    accepted = pool[valid]
                    diagnostic.update({'accepted': len(accepted), 'acceptance_rate': float(valid.mean())})
                    (seed_out / 'gan/diagnostics.json').write_text(json.dumps(diagnostic, indent=2), encoding='utf-8')
                    pd.DataFrame(accepted, columns=features + ['y']).to_csv(seed_out / 'gan/synthetic_pool.csv', index=False)
                    candidates['RF_cWGAN'] = [({'ratio': 0., 'accepted': len(accepted)}, candidates['RF'][0][1])]
                    for ratio in [.5, 1., 2.]:
                        size = int(len(high_idx) * ratio)
                        if len(accepted) < size:
                            continue
                        synth = accepted[:size]
                        model = rf(seed).fit(np.concatenate([xt, synth[:, :-1]]), np.concatenate([yt, synth[:, -1]]))
                        candidates['RF_cWGAN'].append(({'ratio': ratio, 'accepted': len(accepted)}, model))
                for method, options in candidates.items():
                    scored = []
                    for params, model in options:
                        pred = np.maximum(0, model.predict(xv))
                        result = metrics(yv, pred)
                        selections.append({'city': city, 'seed': seed, 'method': method,
                                           'parameters': json.dumps(params), **result})
                        scored.append((result['selection_score'], params, model))
                    _, params, model = min(scored, key=lambda item: item[0])
                    joblib.dump(model, seed_out / f'{method}.joblib')
                    for split, frame, x, y in [('validation', val, xv, yv), ('test', test, xe, ye)]:
                        pred = np.maximum(0, model.predict(x))
                        rows.append({'city': city, 'seed': seed, 'method': method, 'split': split,
                                     'parameters': json.dumps(params), **metrics(y, pred)})
                        pd.DataFrame({'origin_date': frame.index, 'target_date': frame.target_date.to_numpy(),
                                      'observed': y, 'predicted': pred}).to_csv(seed_out / f'{method}_{split}.csv', index=False)
                for method, column in [('Persistence', 'PM2.5_lag0'), ('Mean7', 'PM2.5_mean7')]:
                    fill = float(train.y.median())
                    for split, frame in [('validation', val), ('test', test)]:
                        pred = frame[column].fillna(fill).to_numpy()
                        rows.append({'city': city, 'seed': seed, 'method': method, 'split': split,
                                     'parameters': '{}', **metrics(frame.y, pred)})
                        pd.DataFrame({'origin_date': frame.index, 'target_date': frame.target_date.to_numpy(),
                                      'observed': frame.y.to_numpy(), 'predicted': pred}).to_csv(seed_out / f'{method}_{split}.csv', index=False)
                pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
                pd.DataFrame(selections).to_csv(out / 'validation_candidates.csv', index=False)
                print(f'Completed {city} seed={seed}, total elapsed {time.perf_counter()-started:.1f}s', flush=True)
        result = pd.DataFrame(rows)
        numeric = ['RMSE', 'MAE', 'R2', 'RMSE_above75', 'bias_above75', 'precision_above75', 'recall_above75', 'F1_above75']
        result.groupby(['city', 'split', 'method'])[numeric].agg(['mean', 'std']).to_csv(out / 'summary.csv')
        metadata['status'] = 'complete'
    except Exception:
        metadata['status'] = 'failed'
        raise
    finally:
        metadata['elapsed_seconds'] = time.perf_counter() - started
        (out / 'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'COMPLETE: {out}', flush=True)


if __name__ == '__main__':
    main()
