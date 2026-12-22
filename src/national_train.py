"""Memory-bounded nationwide shared LSTM. Select exclusively on 2022 validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/national_v1'

def score(y, p):
    y, p = np.asarray(y, dtype='float64'), np.asarray(p, dtype='float64')
    error = p-y
    high = y > 75
    rmse = float(np.sqrt(np.mean(error**2)))
    high_rmse = float(np.sqrt(np.mean(error[high]**2)))
    return dict(n=len(y), n_high=int(high.sum()), RMSE=rmse,
                MAE=float(np.mean(abs(error))), RMSE_high=high_rmse,
                bias_high=float(error[high].mean()),
                R2=float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
                selection_score=.5*(rmse+high_rmse))

def fit_transform(raw, train):
    """Fit on unique station-days actually used as TRAIN inputs, not target days."""
    used = np.zeros(raw.shape[:2], dtype=bool)
    day = train.target_date_index.to_numpy()
    station = train.station_index.to_numpy()
    for lag in range(1, 8):
        used[day-lag, station] = True
    values = raw[used]
    median = np.nanmedian(values, axis=0)
    assert np.isfinite(median).all()
    clean = np.where(np.isfinite(values), values, median)
    mean = clean.mean(axis=0, dtype='float64').astype('float32')
    std = clean.std(axis=0, dtype='float64').astype('float32')
    std = np.maximum(std, 1e-6)
    missing = ~np.isfinite(raw)
    filled = np.where(missing, median, raw)
    x = np.concatenate([(filled-mean)/std, missing.astype('float32')], axis=-1)
    return x.astype('float32'), dict(median=median, mean=mean, std=std,
                                    unique_training_input_days=int(used.sum()))

class Forecast(nn.Module):
    def __init__(self, stations, hidden=48):
        super().__init__()
        self.embedding = nn.Embedding(stations, 8)
        self.lstm = nn.LSTM(22, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(hidden, 1))

    def forward(self, x, station, season, base):
        identity = self.embedding(station).unsqueeze(1).expand(-1, 7, -1)
        seasonal = season.unsqueeze(1).expand(-1, 7, -1)
        sequence, _ = self.lstm(torch.cat([x, identity, seasonal], dim=2))
        return base + self.head(sequence[:, -1]).squeeze(-1)

def gather(daily, days, stations):
    lags = torch.arange(7, 0, -1, device=daily.device)
    return daily[days[:, None]-lags, stations[:, None]]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='national_lstm_v1')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    args = parser.parse_args()
    output = ROOT/'results'/args.run_name
    output.mkdir(parents=True, exist_ok=False)
    def log(message):
        line = time.strftime('%Y-%m-%d %H:%M:%S')+' '+message
        print(line, flush=True)
        with (output/'progress.log').open('a', encoding='utf-8') as f:
            f.write(line+'\n')
    config = dict(status='running', arguments=vars(args), input='six air pollutants + missing masks + season + station embedding8',
        cohort='all 1311 stations selected by >=70% training-period label coverage, including unmapped codes',
        train='2015-2021', validation='2022', development_test='2023; previously partly viewed, not pristine blind test',
        selection='validation 0.5*(RMSE+RMSE_high), min10 epochs, patience8, improvement>0.001',
        architecture='shared residual LSTM hidden48, dropout0.1, station embedding8; seen-station future-date task',
        optimization='AdamW lr0.001 weight_decay0.0001, gradient clipping1; weighted loss weight2 if target>75, normalized by sum of weights',
        preprocessing='median/mean/std from unique station-days actually used in training histories only; target scale from training labels only',
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save_config():
        (output/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    save_config()
    shutil.copy2(__file__, output/'national_train_snapshot.py')
    shutil.copy2(ROOT/'NATIONAL_PROTOCOL.md', output/'protocol_snapshot.md')
    started = time.perf_counter()
    try:
        assert torch.cuda.is_available(), 'This full-cohort runner requires the measured CUDA configuration.'
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device = torch.device('cuda')
        pieces = []
        fingerprints = {}
        for year in range(2015, 2024):
            path = DATA/f'sample_index_{year}.parquet'
            part = pd.read_parquet(path)
            pieces.append(part.loc[part.train_eligible_70, ['station','station_index','target_date','target_date_index','label_pm25','split']])
            fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        index = pd.concat(pieces, ignore_index=True)
        index.to_parquet(output/'cohort.parquet', index=False)
        train = index.split.eq('train').to_numpy()
        val = index.split.eq('validation').to_numpy()
        test = index.split.eq('development_test').to_numpy()
        assert train.sum() == 2209174 and val.sum() == 342820 and test.sum() == 352244
        assert index.loc[train,'target_date'].max() < index.loc[val,'target_date'].min()
        assert index.loc[val,'target_date'].max() < index.loc[test,'target_date'].min()
        raw = np.load(DATA/'pollutant_daily.npy', mmap_mode='r')
        x, stats = fit_transform(raw, index.loc[train])
        scale = float(index.loc[train, 'label_pm25'].std(ddof=0))
        np.savez(output/'preprocessor.npz', **stats, target_scale=scale)
        for filename in ['pollutant_daily.npy','tensor_dates.parquet','tensor_stations.csv']:
            with (DATA/filename).open('rb') as handle:
                fingerprints[filename] = hashlib.file_digest(handle, 'sha256').hexdigest()
        config.update(data_sha256=fingerprints, samples={s:int(index.split.eq(s).sum()) for s in index.split.unique()},
                      target_scale=scale, unique_training_input_days=stats['unique_training_input_days'])
        save_config()
        daily = torch.from_numpy(x).to(device)
        del x
        days = torch.tensor(index.target_date_index.to_numpy(), device=device)
        stations = torch.tensor(index.station_index.to_numpy(), device=device)
        origins = pd.DatetimeIndex(index.target_date)-pd.Timedelta(days=1)
        season = torch.tensor(np.stack([np.sin(2*np.pi*origins.dayofyear/365.25), np.cos(2*np.pi*origins.dayofyear/365.25)], axis=1), dtype=torch.float32, device=device)
        labels = index.label_pm25.to_numpy(dtype='float32')
        y = torch.tensor(labels/scale, device=device)
        high_labels = torch.tensor(labels > 75, device=device)
        base_np = np.asarray(raw[index.target_date_index.to_numpy()-1, index.station_index.to_numpy(), 0]).copy()
        base = torch.tensor(base_np/scale, device=device)
        positions = {s:torch.tensor(np.flatnonzero(m), device=device) for s,m in [('train',train),('validation',val),('development_test',test)]}
        # Direct window/tensor audit before any gradient updates.
        pick = positions['train'][:16]
        actual = gather(daily, days[pick], stations[pick]).cpu().numpy()
        expected_raw = raw[index.target_date_index.to_numpy()[:16,None]-np.arange(7,0,-1),index.station_index.to_numpy()[:16,None]]
        expected_values = (np.where(np.isfinite(expected_raw),expected_raw,stats['median'])-stats['mean'])/stats['std']
        np.testing.assert_allclose(actual[:,:,:6],expected_values,rtol=1e-6)
        log(f'GPU={config["gpu"]}; train={train.sum():,}; validation={val.sum():,}; development_test={test.sum():,}; no training subsampling')
        records = []
        def save_prediction(method, seed, split, p):
            mask = val if split == 'validation' else test
            frame = index.loc[mask,['station','target_date']].copy()
            frame['y'] = labels[mask]; frame['prediction'] = p
            frame.to_parquet(output/f'{method}_{seed}_{split}.parquet', index=False)
            records.append(dict(method=method, seed=seed, split=split, **score(labels[mask],p)))
            pd.DataFrame(records).to_csv(output/'metrics.csv', index=False)
        for split,mask in [('validation',val),('development_test',test)]:
            save_prediction('Persistence',0,split,base_np[mask])
            d = index.loc[mask,'target_date_index'].to_numpy()
            s = index.loc[mask,'station_index'].to_numpy()
            mean7 = raw[d[:,None]-np.arange(7,0,-1),s[:,None],0].mean(axis=1,dtype='float64')
            save_prediction('Mean7',0,split,mean7)
        def predict(model, split):
            model.eval()
            chunks=[]
            with torch.inference_mode():
                for ids in positions[split].split(args.batch_size):
                    pred = model(gather(daily,days[ids],stations[ids]),stations[ids],season[ids],base[ids])
                    chunks.append((pred*scale).clamp(min=0).cpu().numpy())
            return np.concatenate(chunks)
        for seed in args.seeds:
            for weighted in [False, True]:
                method = 'LSTM_weighted' if weighted else 'LSTM'
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                model = Forecast(raw.shape[1]).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
                best = float('inf'); best_epoch = 0; history=[]
                torch.cuda.reset_peak_memory_stats()
                log(f'Training {method} seed={seed}')
                run_started = time.perf_counter()
                checkpoint = output/f'{method}_{seed}.pt'
                for epoch in range(1,args.epochs+1):
                    epoch_start = time.perf_counter()
                    model.train()
                    order = positions['train'][torch.randperm(len(positions['train']), device=device)]
                    loss_sum=torch.zeros((),device=device); weight_sum=torch.zeros((),device=device)
                    for ids in order.split(args.batch_size):
                        optimizer.zero_grad(set_to_none=True)
                        pred = model(gather(daily,days[ids],stations[ids]),stations[ids],season[ids],base[ids])
                        weights = 1+high_labels[ids].float() if weighted else torch.ones_like(pred)
                        numerator = ((pred-y[ids]).square()*weights).sum()
                        denominator = weights.sum()
                        loss = numerator/denominator
                        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); optimizer.step()
                        loss_sum += numerator.detach(); weight_sum += denominator
                    val_pred = predict(model,'validation')
                    metrics = score(labels[val],val_pred)
                    improved = metrics['selection_score'] < best-.001
                    if improved:
                        best=metrics['selection_score']; best_epoch=epoch
                        torch.save(dict(state_dict=model.state_dict(),stations=raw.shape[1],hidden=48,seed=seed,
                                        method=method,epoch=epoch,target_scale=scale,validation_score=best),checkpoint)
                    row=dict(epoch=epoch,train_normalized_loss=float(loss_sum/weight_sum),seconds=time.perf_counter()-epoch_start,
                             gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
                    history.append(row)
                    pd.DataFrame(history).to_csv(output/f'{method}_{seed}_history.csv',index=False)
                    log(f'{method} seed={seed} epoch={epoch} loss={row["train_normalized_loss"]:.4f} val_RMSE={metrics["RMSE"]:.3f} high={metrics["RMSE_high"]:.3f} best={best_epoch} seconds={row["seconds"]:.1f} GPU_peak={row["gpu_peak_allocated_mb"]:.0f}MB')
                    if epoch>=10 and epoch-best_epoch>=8: break
                saved = torch.load(checkpoint, map_location=device, weights_only=True)
                model.load_state_dict(saved['state_dict'])
                for split in ['validation','development_test']:
                    p = predict(model,split)
                    save_prediction(method,seed,split,p)
                    if split=='validation': np.testing.assert_allclose(score(labels[val],p)['selection_score'],best,rtol=1e-6)
                log(f'FINISHED {method} seed={seed}; best_epoch={best_epoch}; seconds={time.perf_counter()-run_started:.1f}; checkpoint reloaded and validation score verified')
                del model,optimizer
                torch.cuda.empty_cache()
        config.update(status='complete',seconds=time.perf_counter()-started)
        save_config()
        table=pd.DataFrame(records).round(4).to_markdown(index=False)
        report='# 全国空气输入 LSTM 首轮实验\n\n覆盖全部 1,311 个主队列站点，训练使用全部 2,209,174 条样本，没有抽样缩小训练集。采用过去七日六污染物预测次日 PM2.5，缺失填补与缩放只使用训练历史。普通与高浓度加权模型使用相同架构、随机种子和验证选择规则。\n\n'+table+'\n\n检查点按 2022 年验证集整体/高浓度 RMSE 的等权均值选择，再回顾评估 2023 年。2023 年不是完全独立盲测。首轮固定种子结果不提供训练随机性或时间泛化置信区间；不能据此认定全国泛化、气象增益或先验 GAN 有效。站点嵌入服务于已见站点未来日期预测，不代表未见地区泛化。\n\n每个 epoch 的训练损失、验证误差、耗时和 PyTorch 分配显存峰值保存在 history.csv 文件，模型重新载入后已复核验证选择分数。先验约束、聚类、序列 GAN 与气象消融尚未在本轮实现。\n'
        (output/'全国首轮训练结果.md').write_text(report,encoding='utf-8')
        log(f'COMPLETE seconds={config["seconds"]:.1f}')
    except Exception as exc:
        config.update(status='failed',error=repr(exc)); save_config(); log(f'FAILED {exc!r}'); raise

if __name__ == '__main__': main()
