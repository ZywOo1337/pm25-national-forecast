"""Read-only training-period preview while independent GAN fits continue."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root=Path(__file__).resolve().parents[1]
    output=root/'results/national_conditional_increment_v1'
    ctx=pd.read_parquet(output/'cache/high_context.parquet').set_index('cohort_index')
    index=pd.read_parquet(root/'results/national_matched_v1/cohort.parquet',columns=['target_date_index','station_index','label_pm25'])
    raw=np.load(root/'data/national_v1/pollutant_daily.npy',mmap_mode='r')
    rows=[]
    for seed in [42,123,2026]:
        anchor=np.load(output/f'anchors_{seed}.npy');q=index.iloc[anchor]
        previous=raw[q.target_date_index.to_numpy()-1,q.station_index.to_numpy(),0]
        category=ctx.loc[anchor].category.to_numpy()
        labels={'REAL':q.label_pm25.to_numpy()}
        for kind in ['CGAN_BASE','CGAN_DELTA']:
            if (output/f'{kind}_synthetic_{seed}.json').exists():labels[kind]=np.load(output/f'{kind}_synthetic_y_{seed}.npy')
        for kind,y in labels.items():
            for c in range(4):
                mask=category==c;delta=y[mask].astype('float64')-previous[mask]
                rows.append(dict(kind=kind,seed=seed,category=c,n=int(mask.sum()),delta_mean=float(delta.mean()),
                    delta_std=float(delta.std()),label_q99=float(np.quantile(y[mask],.99))))
    table=pd.DataFrame(rows);table.to_csv(output/'generation_preview.csv',index=False)
    print(table.round(3).to_string(index=False))


if __name__=='__main__':main()
