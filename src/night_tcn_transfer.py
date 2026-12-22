"""Fixed second-architecture forecast study using the same frozen synthetic labels."""
import argparse
import json
import random
import shutil
import time
import numpy as np
import torch
import pandas as pd
from torch import nn
from national_gan import ROOT,BASE,SEEDS,fingerprint,write_json
from national_last_balancing import BalancingStudy,OUTPUT as BALANCE
from national_evening_train import initial_hash
from national_train import score
from night_last_increment import OUTPUT as GAN,GENERATORS

OUTPUT=ROOT/'results/night_tcn_transfer_v1'
METHODS=['PLAIN','WEIGHT2','LDS','EPISODE_ROS','EPISODE_ROS_W2']+[g+'_'+l for g in GENERATORS for l in ['MSE','W2']]


class CausalBlock(nn.Module):
    def __init__(self,inc,outc,dilation):
        super().__init__();self.padding=2*dilation
        self.conv1=nn.Conv1d(inc,outc,3,padding=self.padding,dilation=dilation)
        self.conv2=nn.Conv1d(outc,outc,3,padding=self.padding,dilation=dilation)
        self.norm1=nn.LayerNorm(outc);self.norm2=nn.LayerNorm(outc);self.drop=nn.Dropout(.1)
        self.shortcut=nn.Conv1d(inc,outc,1) if inc!=outc else nn.Identity()
    def layer(self,x,conv,norm):
        v=conv(x)[:,:,:-self.padding];v=norm(v.transpose(1,2)).transpose(1,2)
        return self.drop(torch.relu(v))
    def forward(self,x):
        return torch.relu(self.layer(self.layer(x,self.conv1,self.norm1),self.conv2,self.norm2)+self.shortcut(x))


class TCNForecast(nn.Module):
    def __init__(self,stations,input_features=50):
        super().__init__();self.embedding=nn.Embedding(stations,8)
        self.blocks=nn.Sequential(CausalBlock(input_features+10,32,1),CausalBlock(32,32,2),CausalBlock(32,32,4))
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,x,station,season,base):
        identity=self.embedding(station).unsqueeze(1).expand(-1,7,-1);season=season.unsqueeze(1).expand(-1,7,-1)
        v=self.blocks(torch.cat([x,identity,season],2).transpose(1,2))
        return base+self.head(v[:,:,-1]).squeeze(-1)


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    paths=['src/night_tcn_transfer.py','src/national_last_balancing.py','src/national_evening_train.py',
           'src/national_gan.py','src/national_train.py','src/national_lds.py','TCN_TRANSFER_PROTOCOL.md']
    lock=dict(seeds=SEEDS,methods=METHODS,architecture='TCN width32 three two-conv blocks dilation1/2/4 LayerNorm',
              sources={p:fingerprint(ROOT/p) for p in paths},gan_protocol_sha256=fingerprint(GAN/'protocol_lock.json'),
              balance_protocol_sha256=fingerprint(BALANCE/'protocol_lock.json'),cohort_sha256=fingerprint(BASE/'cohort.parquet'))
    path=OUTPUT/'protocol_lock.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==lock
    else:
        write_json(path,lock)
        for p in paths:shutil.copy2(ROOT/p,OUTPUT/p.replace('/','_'))
    for filename in ['preprocessor_hour.npz']+[f'EPISODE_ROS_anchors_{s}.npy' for s in SEEDS]:
        source=BALANCE/filename;dest=OUTPUT/filename
        if dest.exists():assert fingerprint(dest)==fingerprint(source)
        else:shutil.copy2(source,dest)


def copy_labels():
    checks=[]
    for seed in SEEDS:
        for kind in GENERATORS:
            meta=json.loads((GAN/f'{kind}_synthetic_{seed}.json').read_text(encoding='utf-8'))
            source=GAN/f'{kind}_synthetic_y_{seed}.npy';assert fingerprint(source)==meta['synthetic_y_sha256']
            dest=OUTPUT/source.name
            if dest.exists():assert fingerprint(dest)==fingerprint(source)
            else:shutil.copy2(source,dest)
            checks.append(dict(source=str(source.relative_to(ROOT)),filename=dest.name,sha256=fingerprint(source)))
    write_json(OUTPUT/'reuse_provenance.json',checks)


def fit(study,method,seed):
    marker=OUTPUT/f'{method}_{seed}.json'
    if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))['status']=='complete';return
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=TCNForecast(study.raw.shape[1]).cuda();init=initial_hash(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    train=study.positions['train'];n_real=len(train);n_extra=0
    synthetic=method.split('_')[0] in GENERATORS;expanded=synthetic or method.startswith('EPISODE_ROS')
    anchor=torch.tensor(np.load(OUTPUT/f'EPISODE_ROS_anchors_{seed}.npy'),device='cuda') if expanded else None
    ids_all=torch.cat([train,anchor]) if expanded else train
    if expanded:n_extra=len(anchor)
    labels=np.load(OUTPUT/f'{method.split("_")[0]}_synthetic_y_{seed}.npy') if synthetic else None
    fake=None if labels is None else torch.tensor(labels/study.scale,device='cuda')
    fake_high=None if labels is None else torch.tensor(labels>75,device='cuda')
    high=torch.tensor(study.labels>75,device='cuda');weighted=method=='WEIGHT2' or method.endswith('_W2')
    best=float('inf');best_epoch=0;history=[];checkpoint=OUTPUT/f'{method}_{seed}.pt';hp=OUTPUT/f'{method}_{seed}_history.csv'
    if hp.exists():shutil.copy2(hp,OUTPUT/f'{method}_{seed}_interrupted_{int(time.time())}.csv')
    for epoch in range(1,31):
        tick=time.perf_counter();model.train();rng=torch.Generator(device='cuda').manual_seed(seed*100000+epoch)
        order=torch.randperm(len(ids_all),device='cuda',generator=rng);num=torch.zeros((),device='cuda');den=torch.zeros_like(num)
        for positions in order.split(2048):
            ids=ids_all[positions];target=study.y[ids].clone();h=high[ids].clone()
            if fake is not None:
                mask=positions>=n_real;local=positions[mask]-n_real;target[mask]=fake[local];h[mask]=fake_high[local]
            w=study.lds[positions] if method=='LDS' else (torch.where(h,2.,1.) if weighted else torch.ones(len(ids),device='cuda'))
            optimizer.zero_grad(set_to_none=True);p=model(study.inputs(ids),study.stations[ids],study.season[ids],study.base[ids])
            numerator=((p-target).square()*w).sum();denominator=w.sum();loss=numerator/denominator
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite TCN loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();num+=numerator.detach();den+=denominator
        p=study.predict(model,'validation');m=score(study.labels[study.index.split.eq('validation')],p)
        if m['selection_score']<best-.001:
            best=m['selection_score'];best_epoch=epoch
            torch.save(dict(state_dict=model.state_dict(),stations=study.raw.shape[1],input_features=50,architecture='TCN',seed=seed,
                            method=method,epoch=epoch,initial_sha256=init),checkpoint)
        history.append(dict(epoch=epoch,train_normalized_loss=float(num/den),seconds=time.perf_counter()-tick,**m));pd.DataFrame(history).to_csv(hp,index=False)
        study.log(f'TCN {method} seed={seed} epoch={epoch} val={m["RMSE"]:.3f}/{m["RMSE_high"]:.3f}, best={best_epoch}, seconds={history[-1]["seconds"]:.1f}')
        if epoch>=10 and epoch-best_epoch>=8:break
    state=torch.load(checkpoint,map_location='cuda',weights_only=True);model.load_state_dict(state['state_dict'])
    m=study.save_predictions(method,seed,'validation',study.predict(model,'validation'));np.testing.assert_allclose(m['selection_score'],best,rtol=1e-6)
    write_json(marker,dict(status='complete',method=method,seed=seed,n_extra=n_extra,all_real_rows=n_real,
        initial_sha256=init,best_epoch=best_epoch,epochs_run=len(history),validation=m,checkpoint_sha256=fingerprint(checkpoint),
        parameter_count=sum(p.numel() for p in model.parameters())))
    del model,optimizer;torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait-for-gan',action='store_true');parser.add_argument('--stage',choices=['prepare','all'],default='all');args=parser.parse_args()
    prepare()
    if args.stage=='prepare':return
    if args.wait_for_gan:
        while not all((GAN/f'{g}_synthetic_{s}.json').exists() for s in SEEDS for g in GENERATORS):time.sleep(20)
    copy_labels();study=BalancingStudy(OUTPUT)
    for seed in SEEDS:
        for method in METHODS:fit(study,method,seed)
    choices=[]
    for seed in SEEDS:
        infos=[json.loads((OUTPUT/f'{k}_{seed}.json').read_text(encoding='utf-8')) for k in METHODS]
        assert len({i['initial_sha256'] for i in infos})==1
        for i in infos:choices.append(dict(method=i['method'],seed=seed,best_epoch=i['best_epoch'],validation=i['validation']))
    frozen=dict(status='frozen_before_new_development_predictions',choices=choices)
    path=OUTPUT/'selection.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==frozen
    else:write_json(path,frozen)
    for c in choices:
        state=torch.load(OUTPUT/f'{c["method"]}_{c["seed"]}.pt',map_location='cuda',weights_only=True)
        model=TCNForecast(study.raw.shape[1]).cuda();model.load_state_dict(state['state_dict'])
        study.save_predictions(c['method'],c['seed'],'development_test',study.predict(model,'development_test'));del model
    write_json(OUTPUT/'completion.json',dict(status='complete',new_forecasters=33,reused_synthetic_pools=9))
    study.log('TCN TRANSFER COMPLETE')


if __name__=='__main__':main()
