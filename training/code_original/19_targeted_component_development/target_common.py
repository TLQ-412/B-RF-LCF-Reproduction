from pathlib import Path
import sys,os,json,time,hashlib,gc
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'17_R1_initialization_ablation'))
import init_common as old
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss
from sklearn.preprocessing import StandardScaler
from resident_loader import ResidentLoader
atomic_json=old.atomic_json;digest=old.digest;DEVICE=old.DEVICE
OFFSETS=[0,1000,2000]
CONFIGS=[
 dict(id='Full_R1',route='baseline',selector='original',heads=4,dropout=.3,attention=True,readout='cls',cache='Full'),
 dict(id='NoL1_R1',route='control',selector='all',heads=4,dropout=.3,attention=True,readout='cls',cache='No L1 selection'),
 dict(id='NoTransformer_R1',route='control',selector='original',heads=4,dropout=.3,attention=False,readout='mean',cache='No Transformer'),
 *[dict(id=name,route='L1',selector='fixed_C',C=c,heads=4,dropout=.3,attention=True,readout='cls') for name,c in [('L1_C001',.01),('L1_C01',.1),('L1_C1',1.)]],
 *[dict(id=name,route='Transformer',selector='original',heads=h,dropout=d,attention=True,readout='cls') for name,h,d in [('Tr_h2_d03',2,.3),('Tr_h4_d01',4,.1),('Tr_h2_d01',2,.1)]],
 dict(id='Transformer_meanpool',route='mechanistic_control',selector='original',heads=4,dropout=.3,attention=True,readout='mean'),
 dict(id='NoTransformer_d01',route='matched_control',selector='original',heads=4,dropout=.1,attention=False,readout='mean')]
CONFIG_BY_ID={c['id']:c for c in CONFIGS}
PARAMS=dict(embed_dim=32,num_layers=1,gamma=2.,lr=.0005,weight_decay=.0001,batch_size=64,epochs=60)

class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed individual fits retained; unfinished fit restarts')

class TargetedConformer(old.AlignedConformer):
    def __init__(self,*args,readout='cls',**kwargs):
        super().__init__(*args,**kwargs);self.target_readout=readout
    def forward(self,x):
        if self.target_readout=='cls' or not self.use_transformer:return super().forward(x)
        x=x.index_select(1,self.selected_features)
        tokens=self.value_projection(x.unsqueeze(-1))+self.feature_embedding(self.selected_features).unsqueeze(0)
        if self.use_conv:
            local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        cls=self.cls_token.expand(tokens.shape[0],-1,-1)
        encoded=self.encoder(torch.cat([cls,tokens],dim=1))
        return self.classifier(encoded[:,1:].mean(dim=1)).squeeze(-1)

def build_model(selected,config,base_seed,offset):
    def construct():return TargetedConformer(selected_features=selected,embed_dim=32,nhead=config['heads'],num_layers=1,dropout=config['dropout'],total_features=19,use_conv=True,use_transformer=config['attention'],readout=config['readout']).to(DEVICE)
    old.ex.seed_everything(base_seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(base_seed+offset)
        if DEVICE.type=='cuda':torch.cuda.manual_seed_all(base_seed+offset)
        model=construct()
    del reference;return model

def load_species(species):
    safe=species.replace(' ','_');inputs=ROOT/'14_tuned_spatial_extension/00_inputs'
    all_data=pd.read_parquet(inputs/(safe+'.parquet'));z=np.load(inputs/'splits/origin_0_0'/safe/'fold00.npz')
    # Read only the archived OUTER-TRAIN sample subset for development. No outer-test predictions or metrics are loaded here.
    train=all_data.iloc[z['train']].reset_index(drop=True);del all_data
    archived=ROOT/'17_R1_initialization_ablation/01_cases'/safe/'fold00'
    frame=pd.read_parquet(archived/'training_oof.parquet')
    original={offset:frame[frame.Init_Offset.eq(offset)].set_index('Stable_Sample_ID').loc[train.Stable_Sample_ID].reset_index() for offset in OFFSETS}
    X=train[old.ex.BIO_COLS].to_numpy(np.float32);y=train.label.to_numpy(int)
    preps=[];splits=[]
    for j in range(2):
        a=z[f'inner{j}_fit'].copy();v=z[f'inner{j}_val'].copy();splits.append((a,v))
        with np.load(archived/'preprocessing'/f'inner{j}.npz') as saved:
            scaler=StandardScaler();scaler.mean_=saved['mean'].copy();scaler.scale_=saved['scale'].copy();scaler.var_=saved['var'].copy();scaler.n_features_in_=19;scaler.n_samples_seen_=len(a)
            selected=saved['selected'].copy()
        assert np.allclose(scaler.mean_,X[a].mean(axis=0,dtype=np.float64),atol=1e-8)
        for o in OFFSETS:
            assert np.array_equal(original[o].Observed.to_numpy(),y)
            assert np.all(original[o].Inner_Fold.to_numpy()[v]==j)
        preps.append(dict(scaler=scaler,selected=selected,scaled=scaler.transform(X[a]).astype(np.float32)))
    assert len(set(splits[0][1])&set(splits[1][1]))==0
    assert set(np.concatenate([v for a,v in splits]))==set(range(len(train)))
    return train,X,y,splits,preps,original

def selected_for(config,X,y,prep,seed):
    if config['selector']=='all':return np.arange(19)
    if config['selector']=='original':return prep['selected'].copy()
    s=LogisticRegression(C=config['C'],penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=seed)
    s.fit(prep['scaled'],y);selected=np.flatnonzero(s.coef_.ravel()!=0)
    # Retain the original fallback semantics; never force feature deletion to create an ablation effect.
    return selected if len(selected) else np.arange(19)

def cached_original(config,selected,prep,original,v):
    name=config.get('cache')
    if name is None and config['route']=='L1':
        if np.array_equal(selected,prep['selected']):name='Full'
        elif np.array_equal(selected,np.arange(19)):name='No L1 selection'
    if name is None:return None,None
    if name=='Full':neural=original['L-Conformer'].to_numpy()[v]
    else:neural=(2*original[name].to_numpy()-original.RF.to_numpy())[v]
    assert np.isfinite(neural).all() and neural.min()>-1e-7 and neural.max()<1+1e-7
    return np.clip(neural,0,1).astype(np.float32),name

def fit_predict(X,y,valX,prep,selected,config,seed,offset):
    pause_check();started=time.perf_counter();model=build_model(selected,config,seed,offset)
    criterion=old.ex.BinaryFocalLoss(float(np.mean(y==0)),2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=PARAMS['lr'],weight_decay=PARAMS['weight_decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=ResidentLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();total=0.;count=0
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(by);count+=len(by)
        losses.append(total/count);schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():prob=torch.sigmoid(model(torch.from_numpy(scaled).to(DEVICE))).cpu().numpy()
    del model;gc.collect()
    return prob,np.array(losses),time.perf_counter()-started

def fit_cached(path,X,y,valX,prep,selected,config,seed,offset,original,v):
    key=old.fingerprint(X,y,valX,selected,metadata=dict(config=config,seed=seed,offset=offset,code=digest(HERE/'target_common.py')))
    if path.exists():
        with np.load(path) as d:
            assert str(d['key'])==key;return d['neural'].copy(),str(d['origin']),float(d['seconds'])
    pause_check();prob,source=cached_original(config,selected,prep,original,v)
    if prob is None:prob,losses,seconds=fit_predict(X,y,valX,prep,selected,config,seed,offset);origin='NEW_FIT'
    else:losses=np.array([]);seconds=0.;origin='EXACT_REUSE:'+source
    assert np.isfinite(prob).all()
    old.save_npz(path,key=key,neural=prob,selected=selected,losses=losses,seconds=seconds,origin=origin)
    return prob,origin,seconds

def checked_protocol():
    protocol=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for f,h in protocol['code_sha256'].items():assert digest(HERE/f)==h,'Code changed: '+f
    for f,h in protocol['dependencies_sha256'].items():assert digest(ROOT/f)==h,'Dependency changed: '+f
    assert digest(HERE/'00_inputs/source_manifest.csv')==protocol['source_manifest_sha256']
    return protocol

def verify_species_sources(species):
    d=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for _,r in d[d.Species.eq(species)].iterrows():assert digest(ROOT/r.Path)==r.SHA256,r.Path

def complete(folder):
    p=folder/'completion.json'
    if not p.exists():return False
    c=json.loads(p.read_text(encoding='utf-8'));assert c['status']=='COMPLETE'
    for f,h in c['files_sha256'].items():assert digest(folder/f)==h
    return True
