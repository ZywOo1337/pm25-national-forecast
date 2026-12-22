"""Scientific plots from independently verified OOF tables; no model re-selection."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from night_oof_last import OUTPUT
from national_gan import fingerprint,write_json

def main():
    assert json.loads((OUTPUT/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    m=pd.read_csv(OUTPUT/'fold_metrics.csv');c=pd.read_csv(OUTPUT/'main_train_support_coverage.csv');s=pd.read_csv(OUTPUT/'oof_stage_metrics.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    colors=dict(MSE='#4477aa',W2='#cc8844',Persistence='#999999',OriginLast='#66aa99')
    for ax,key in zip(axes[0],['RMSE','RMSE_high']):
        for method,part in m.groupby('method'):
            ax.plot(part.year,part[key],marker='o',label=method,color=colors[method])
        ax.set(xlabel='Outer year (past-only fit)',ylabel=key,title='OOF temporal performance');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    for group,label in [('all','All training rows'),('above75','Target >75'),('above150','Target >150')]:
        part=c.loc[c.loss.eq('MSE')&c.group.eq(group)&c.year.ne('all')].copy();part['year']=part.year.astype(int)
        axes[1,0].plot(part.year,part.fraction,marker='o',label=label)
    axes[1,0].set(xlabel='Main training target year',ylabel='Fraction with OOF support',ylim=(-.05,1.05),title='No fabricated support for 2015')
    axes[1,0].legend(fontsize=8);axes[1,0].grid(alpha=.2)
    groups=['onset_above150_last_low','onset_above150_last_high'];x=np.arange(2)
    for i,loss in enumerate(['MSE','W2']):
        part=s.loc[s.loss.eq(loss)].set_index('group').loc[groups]
        bars=axes[1,1].bar(x+(i-.5)*.35,part.RMSE,width=.35,label=loss,color=colors[loss])
        axes[1,1].bar_label(bars,fmt='%.1f',fontsize=9)
    n=s.loc[s.loss.eq('MSE')].set_index('group').loc[groups,'n'].to_numpy()
    axes[1,1].set(xticks=x,xticklabels=[f'Origin last <=75\nn={n[0]:,}',f'Origin last >75\nn={n[1]:,}'],ylabel='RMSE',
                   title='Severe daily onset >150 / OOF only')
    axes[1,1].legend(fontsize=8);axes[1,1].grid(axis='y',alpha=.2)
    fig.suptitle('Historical diagnostics: not final development/confirmation scores',fontsize=12)
    fig.tight_layout()
    for extension in ['png','pdf','svg']:fig.savefig(OUTPUT/f'oof_support_diagnostics.{extension}',dpi=220)
    plt.close(fig)
    report=OUTPUT/'历史滚动OOF核验报告.md';text=report.read_text(encoding='utf-8')
    if 'oof_support_diagnostics.png' not in text:
        report.write_text(text+'\n\n![历史外推与支持诊断](oof_support_diagnostics.png)\n\n同图提供PDF/SVG导出。阶段柱为点估计，不表示置信区间。\n',encoding='utf-8')
    write_json(OUTPUT/'plot_provenance.json',dict(status='complete',script_sha256=fingerprint(__file__),
        table_sha256={p:fingerprint(OUTPUT/p) for p in ['fold_metrics.csv','main_train_support_coverage.csv','oof_stage_metrics.csv']}))

if __name__=='__main__':main()
