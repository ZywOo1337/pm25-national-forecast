"""Compact publication-export plots from verified core and dose comparisons."""
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from national_gan import ROOT

CORE=ROOT/'results/regional_generation_v2'
DOSE=ROOT/'results/regional_gate_dose_v1'
PLOTS=ROOT/'reports/regional_figures'


def main():
    for p in [CORE,DOSE]:assert json.loads((p/'verification.json').read_text())['status']=='passed'
    PLOTS.mkdir(exist_ok=True)
    intervals=pd.concat([pd.read_csv(CORE/'paired_intervals.csv'),pd.read_csv(DOSE/'paired_intervals.csv')],ignore_index=True)
    pairs=[('GAN_MSE - DONOR_MSE','GAN vs donor (MSE)'),('GAN_W2 - DONOR_W2','GAN vs donor (W2)'),
        ('GAN_GATE_MSE - GAN_SHAM_MSE','Residual vs random gate (GAN)'),('DONOR_GATE_MSE - DONOR_SHAM_MSE','Residual vs random gate (donor)')]
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
    for ax,group in zip(axes,['overall','high']):
        for i,(comparison,label) in enumerate(pairs):
            for split,offset,color,year in [('development_test',-.15,'#2367a6','2023'),('development_2024',.15,'#db7617','2024 Jan-Oct 26')]:
                row=intervals.loc[intervals.comparison.eq(comparison)&intervals.split.eq(split)&intervals.group.eq(group)&intervals.block_days.eq(14)].iloc[0]
                position=i+offset;ax.hlines(position,row.ci_low,row.ci_high,color=color,linewidth=2)
                ax.scatter(row.delta_RMSE,position,color=color,s=35,label=year if i==0 else None)
        ax.axvline(0,color='#333333',linewidth=1);ax.grid(axis='x',alpha=.2)
        ax.set(yticks=range(len(pairs)),yticklabels=[label for _,label in pairs],xlabel='Delta RMSE (micrograms / cubic metre)',
            title='Overall' if group=='overall' else 'Observed target >75')
        ax.legend(fontsize=8)
    axes[0].invert_yaxis();fig.suptitle('Paired 14-day-block 95% intervals (unadjusted)\nNegative: left method has lower error',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(PLOTS/f'core_mechanism_intervals.{ext}',dpi=240)
    plt.close(fig)
    metrics=pd.read_csv(DOSE/'metrics.csv');metrics=metrics.loc[metrics.seed.eq('ensemble')&metrics.split.ne('validation')]
    colors=plt.get_cmap('tab20').colors
    methods=metrics.kind.drop_duplicates().tolist();fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,split,title in zip(axes,['development_test','development_2024'],['2023 development','2024 Jan-Oct 26 development']):
        for i,method in enumerate(methods):
            row=metrics.loc[metrics.kind.eq(method)&metrics.split.eq(split)].iloc[0]
            marker='s' if 'SHAM' in method else ('^' if 'GATE' in method else 'o')
            ax.scatter(row.RMSE,row.RMSE_high,color=colors[i],marker=marker,s=48,label=method)
        ax.set(xlabel='Overall RMSE',ylabel='Target >75 RMSE',title=title);ax.grid(alpha=.2)
    axes[1].legend(loc='upper left',bbox_to_anchor=(1.02,1),fontsize=7);fig.suptitle('Same REGION information; three-seed ensembles',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(PLOTS/f'error_tradeoffs.{ext}',dpi=240)
    plt.close(fig);print('Verified compact PNG/PDF/SVG figures created',flush=True)


if __name__=='__main__':main()
