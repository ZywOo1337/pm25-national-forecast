"""Training-only conditional transition audit, without modifying any finished GAN run."""
import json
import numpy as np
import pandas as pd
from national_gan import ROOT, DATA, BASE, SEEDS, fingerprint, write_json
from audit_pollution_events import stages


def describe(name, seed, y, previous, threshold):
    y, previous = np.asarray(y, dtype='float64'), np.asarray(previous, dtype='float64')
    delta = y-previous
    assert np.isfinite(y).all() and np.isfinite(previous).all() and (y > 75).all()
    stage = stages(y, previous)
    result = dict(method=name, seed=seed, n=len(y), onset_fraction=float(np.mean(stage == 'onset')),
        extreme_fraction=float(np.mean(y > 150)),
        rapid_rise_fraction=float(np.mean(delta > threshold)),
        label_previous_correlation=float(np.corrcoef(y, previous)[0, 1]),
        increment_mean=float(delta.mean()), increment_std=float(delta.std()),
        increment_q01=float(np.quantile(delta, .01)), increment_q50=float(np.quantile(delta, .50)),
        increment_q95=float(np.quantile(delta, .95)), increment_q99=float(np.quantile(delta, .99)))
    detail = []
    for group in ['onset', 'persistent_high']:
        mask = stage == group
        if not mask.any(): continue
        detail.append(dict(method=name, seed=seed, group=group, n=int(mask.sum()),
            label_mean=float(y[mask].mean()), label_std=float(y[mask].std()),
            label_q99=float(np.quantile(y[mask], .99)),
            increment_mean=float(delta[mask].mean()), increment_std=float(delta[mask].std()),
            increment_q95=float(np.quantile(delta[mask], .95)), increment_q99=float(np.quantile(delta[mask], .99)),
            extreme_fraction=float(np.mean(y[mask] > 150))))
    return result, detail


def main():
    output = ROOT / 'results/national_gan_transition_audit_v1'
    output.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(BASE / 'cohort.parquet')
    raw = np.load(DATA / 'pollutant_daily.npy', mmap_mode='r')
    threshold = json.loads((ROOT / 'results/national_event_audit_v1/metadata.json').read_text(encoding='utf-8'))['positive_training_increment_q95']
    train = np.flatnonzero(index.split.eq('train') & index.label_pm25.gt(75))
    previous = raw[index.iloc[train].target_date_index.to_numpy()-1, index.iloc[train].station_index.to_numpy(), 0]
    record, detail = describe('Real_full_high', 'reference', index.iloc[train].label_pm25, previous, threshold)
    rows, conditional, hashes = [record], detail, {}
    for seed in SEEDS:
        anchors = np.load(ROOT / f'results/national_gan_v1/synthetic_{seed}_anchor_ids.npy')
        real = index.iloc[anchors]
        assert real.split.eq('train').all() and real.target_date.max() <= pd.Timestamp('2021-12-31')
        previous = raw[real.target_date_index.to_numpy()-1, real.station_index.to_numpy(), 0]
        record, detail = describe('Real_matched_anchors', seed, real.label_pm25, previous, threshold)
        rows.append(record); conditional.extend(detail)
        for version in ['national_gan_v1', 'national_gan_v2']:
            directory = ROOT / 'results' / version
            np.testing.assert_array_equal(anchors, np.load(directory / f'synthetic_{seed}_anchor_ids.npy'))
            path = directory / f'synthetic_{seed}_joint.npy'
            metadata = json.loads((directory / f'synthetic_{seed}.json').read_text(encoding='utf-8'))
            digest = fingerprint(path)
            assert digest == metadata['synthetic_sha256']
            hashes[str(path.relative_to(ROOT))] = digest
            generated = np.load(path, mmap_mode='r')
            assert generated.shape == (len(anchors), 8, 6)
            record, detail = describe(version, seed, generated[:, -1, 0], generated[:, -2, 0], threshold)
            rows.append(record); conditional.extend(detail)
    table = pd.DataFrame(rows)
    conditional = pd.DataFrame(conditional)
    table.to_csv(output / 'transition_summary.csv', index=False)
    conditional.to_csv(output / 'conditional_stage_statistics.csv', index=False)
    report = '# GAN训练期条件转移审计\n\n'
    report += '只检查2015–2021真实训练高值及既有GAN高值合成池，不读取2022/2023标签或预测。合成序列的第7日为最后历史日，第8日为生成目标。真实锚点与合成锚点逐行匹配且v1/v2相同；但生成器重生成了整个历史，因此阶段由生成历史与生成目标重新判定，并不必然保留真实锚点的阶段。\n\n'
    report += f'快速上升阈值固定为训练正增量95%分位数 {threshold:.3f}。以下是生成分布审计，不是预测误差，也不是留出验证；完整真实高值是背景参照，匹配锚点才是同条件源样本对照。\n\n'
    report += table.round(4).to_markdown(index=False)
    report += '\n\n按生成/真实阶段的条件统计：\n\n' + conditional.round(4).to_markdown(index=False)
    report += '\n\n本审计不证明真实物理一致性或独立事件多样性。标签尾部接近真实而阶段/增量统计仍不同，只能提示联合关系可能存在缺口，需新生成器与同配额真实控制验证；不能直接视为已有GAN预测失效的因果证明。后续在真实历史状态条件下的增量生成需保持预测输入和训练/推理条件可用性的边界。原数据单位及ERA5关联仍待确认。\n'
    (output / 'GAN条件转移诊断.md').write_text(report, encoding='utf-8')
    write_json(output / 'verification.json', dict(status='passed', source_sha256=fingerprint(__file__),
        cohort_sha256=fingerprint(BASE / 'cohort.parquet'), synthetic_files_sha256=hashes,
        seeds=SEEDS, train_only=True, anchors_equal_between_versions=True, rapid_rise_threshold=threshold))
    print(table.to_string(index=False))


if __name__ == '__main__': main()
