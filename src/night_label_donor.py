"""Simple non-neural label controls: identical recipients, quota, information and losses."""
import json
import shutil
import numpy as np
import pandas as pd
import torch
from national_gan import ROOT,BASE,SEEDS,fingerprint,write_json
from national_last_balancing import BalancingStudy,OUTPUT as BALANCE
from night_last_increment import OUTPUT as PRIMARY,NightStudy

OUTPUT=ROOT/'results/night_label_donor_v1'
KINDS=['CLASS_DONOR','GROUP_DONOR']
METHODS=[k+'_'+loss for k in KINDS for loss in ['MSE','W2']]


def donor_ids(seed,pool,index,raw,hour,anchor):
    positions=pd.Index(pool.cohort_index).get_indexer(anchor);assert (positions>=0).all()
    fit=pool.loc[~pool.diagnostic].copy()
    rows=index.iloc[fit.cohort_index.to_numpy()]
    fit['last_high']=hour[rows.target_date_index.to_numpy()-1,rows.station_index.to_numpy(),0]>75
    recipients=index.iloc[anchor]
    cat=pool.category.to_numpy()[positions];cluster=pool.cluster.to_numpy()[positions]
    high=hour[recipients.target_date_index.to_numpy()-1,recipients.station_index.to_numpy(),0]>75
    u,v=np.random.default_rng(seed+40000).random((2,len(anchor)))
    parents={int(c):f.cohort_index.to_numpy(dtype='int64') for c,f in fit.groupby('category')}
    unconditional=np.empty(len(anchor),dtype='int64')
    for c,ids in parents.items():
        mask=cat==c;unconditional[mask]=ids[(u[mask]*len(ids)).astype('int64')]
    conditional=unconditional.copy();used=np.zeros(len(anchor),bool);table=[]
    groups={tuple(key):f for key,f in fit.groupby(['category','cluster','last_high'])}
    keys=pd.DataFrame(dict(category=cat,cluster=cluster,last_high=high))
    for key,recipients_group in keys.groupby(['category','cluster','last_high']):
        ids=recipients_group.index.to_numpy();group=groups.get(tuple(key))
        n=0 if group is None else len(group);e=0 if group is None else int(group.episode_key.nunique())
        alpha=e/(e+32.) if n>=8 else 0.
        choose=ids[v[ids]<alpha]
        if len(choose):
            donors=group.cohort_index.to_numpy(dtype='int64');conditional[choose]=donors[(u[choose]*len(donors)).astype('int64')];used[choose]=True
        table.append(dict(category=int(key[0]),cluster=int(key[1]),origin_last_high=bool(key[2]),fit_rows=n,
                          fit_unique_proxy_episodes=e,alpha=alpha,recipient_rows=len(ids),conditional_draws=len(choose)))
    assert not np.isin(unconditional,pool.loc[pool.diagnostic,'cohort_index']).any()
    assert not np.isin(conditional,pool.loc[pool.diagnostic,'cohort_index']).any()
    lookup=pool.set_index('cohort_index')
    for ids in [unconditional,conditional]:np.testing.assert_array_equal(lookup.loc[ids].category.to_numpy(),cat)
    return {'CLASS_DONOR':unconditional,'GROUP_DONOR':conditional},pd.DataFrame(table)


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((PRIMARY/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    declaration=json.loads((OUTPUT/'declaration_time.json').read_text(encoding='utf-8'))
    assert fingerprint(ROOT/'LABEL_DONOR_PROTOCOL.md')==declaration['protocol_sha256']
    sources=['src/night_label_donor.py','src/night_last_increment.py','src/national_last_balancing.py',
             'src/national_evening_train.py','src/national_gan.py','LABEL_DONOR_PROTOCOL.md']
    lock=dict(seeds=SEEDS,methods=METHODS,kappa=32.,minimum_group_rows=8,sources={p:fingerprint(ROOT/p) for p in sources},
              primary_verification_sha256=fingerprint(PRIMARY/'verification.json'),cohort_sha256=fingerprint(BASE/'cohort.parquet'),
              pool_sha256=fingerprint(PRIMARY/'cache/high_context.parquet'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in sources:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    for filename in ['preprocessor_hour.npz']+[f'EPISODE_ROS_anchors_{s}.npy' for s in SEEDS]:
        source=BALANCE/filename;dest=OUTPUT/filename
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)
    pool=pd.read_parquet(PRIMARY/'cache/high_context.parquet');index=pd.read_parquet(BASE/'cohort.parquet')
    raw=np.load(ROOT/'data/national_v1/pollutant_daily.npy',mmap_mode='r')
    hour=np.load(ROOT/'data/national_evening_v1/hour_features.npy',mmap_mode='r')
    for seed in SEEDS:
        anchor=np.load(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy');ids,table=donor_ids(seed,pool,index,raw,hour,anchor)
        table.to_csv(OUTPUT/f'group_support_{seed}.csv',index=False)
        for kind in KINDS:
            label=index.iloc[ids[kind]].label_pm25.to_numpy(dtype='float32')
            for suffix,values in [('donor_ids',ids[kind]),('synthetic_y',label)]:
                dest=OUTPUT/f'{kind}_{suffix}_{seed}.npy'
                if dest.exists():np.testing.assert_array_equal(np.load(dest),values)
                else:np.save(dest,values)
    return pool


def main():
    prepare();study=BalancingStudy(OUTPUT)
    for seed in SEEDS:
        anchor=torch.tensor(np.load(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy'),device='cuda')
        for kind in KINDS:
            labels=np.load(OUTPUT/f'{kind}_synthetic_y_{seed}.npy')
            for weighted in [False,True]:
                method=kind+('_W2' if weighted else '_MSE')
                # Reuse exactly the primary fitting implementation, with non-neural replacement labels.
                NightStudy.fit_forecaster(study,seed,method,weighted,anchor,labels)
    choices=[]
    for seed in SEEDS:
        for method in METHODS:
            info=json.loads((OUTPUT/f'{method}_{seed}.json').read_text(encoding='utf-8'))
            choices.append(dict(method=method,seed=seed,best_epoch=info['best_epoch'],validation=info['validation']))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices)
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
    else:write_json(path,frozen)
    from national_matched_train import MatchedForecast
    for c in choices:
        state=torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True)
        model=MatchedForecast(study.raw.shape[1],50).cuda();model.load_state_dict(state['state_dict'])
        study.save_predictions(c['method'],c['seed'],'development_test',study.predict(model,'development_test'));del model
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=12,no_new_generators=True))
    study.log('NON-GAN LABEL DONOR CONTROLS COMPLETE')


if __name__=='__main__':main()
