"""Compact fixed-comparison chart exported from verified scene results."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scene_dependence import ROOT,OUTPUT


def main():
    assert json.loads((OUTPUT/'verification.json').read_text())['status']=='passed'
    d=pd.read_csv(OUTPUT/'paired_intervals.csv');destination=ROOT/'reports/scene_figures';destination.mkdir(exist_ok=True)
    pairs=[('NN_LABEL_W2 - DONOR_W2','Near-scene vs group donor (W2)'),
        ('NN_HOUR_MSE - NN_LABEL_MSE','Hour transfer vs label transfer (MSE)'),
        ('HCOV_MSE - GAN_MSE','Last-hour covariance vs original GAN'),
        ('RCOV_MSE - HCOV_MSE','Added regional covariance'),
        ('RCOV_MSE - GAN_MSE','All added covariance vs original GAN'),
        ('RCOV_MSE - NN_LABEL_MSE','Regional GAN vs near-scene donor')]
    fig,axes=plt.subplots(1,2,figsize=(13,7),sharey=True)
    for ax,group in zip(axes,['overall','high']):
        for i,(comparison,label) in enumerate(pairs):
            for split,offset,color,title in [('development_test',-.14,'#2467a4','2023'),('development_2024',.14,'#d97517','2024 Jan-Oct 26')]:
                r=d.loc[d.comparison.eq(comparison)&d.split.eq(split)&d.group.eq(group)&d.block_days.eq(14)].iloc[0]
                ax.hlines(i+offset,r.ci_low,r.ci_high,color=color,linewidth=2)
                ax.scatter(r.delta_RMSE,i+offset,color=color,s=32,label=title if i==0 else None)
        ax.axvline(0,color='#333333',linewidth=1);ax.grid(axis='x',alpha=.2);ax.legend(fontsize=8)
        ax.set(yticks=range(len(pairs)),yticklabels=[label for _,label in pairs],xlabel='Delta RMSE (micrograms / cubic metre)',
            title='Overall' if group=='overall' else 'Observed target >75')
    axes[0].invert_yaxis();fig.suptitle('Paired 14-day-block 95% intervals (unadjusted)\nNegative: left method has lower error',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(destination/f'scene_mechanism_intervals.{ext}',dpi=240)
    plt.close(fig);print('Verified scene PNG/PDF/SVG figure created',flush=True)


if __name__=='__main__':main()
