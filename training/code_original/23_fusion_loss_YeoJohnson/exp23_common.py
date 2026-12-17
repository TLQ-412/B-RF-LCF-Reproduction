from pathlib import Path
import os,sys,json,time,gc,hashlib
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'19_targeted_component_development'))
import target_common as previous
import numpy as np,pandas as pd,torch,joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler,PowerTransformer
from resident_loader import ResidentLoader
old=previous.old;atomic_json=old.atomic_json;digest=old.digest;DEVICE=old.DEVICE
OFFSETS=[0,1000,2000]
CONFIGS=[dict(id='Original_R1',fusion_loss=.0,transform='standard'),dict(id='FusionLoss025',fusion_loss=.25,transform='standard'),dict(id='Neural_YeoJohnson',fusion_loss=.0,transform='yeo-johnson')]
CONFIG_BY_ID={c['id']:c for c in CONFIGS}
VARIANTS=['Full','No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0','Attention mean pooling control']
RF_PARAMS=dict(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=2)
PARAMS=dict(embed_dim=32,nhead=4,num_layers=1,dropout=.3,gamma=2.,lr=.0005,weight_decay=.0001,batch_size=64,epochs=60)
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Complete per-fit outputs retained; current unfinished fit restarts')

class NeuralPowerScaler:
    def fit(self,X):
        X=np.asarray(X,dtype=np.float64);self.standard=StandardScaler().fit(X)
        self.active=np.flatnonzero(X.std(axis=0)>1e-12)
        self.power=PowerTransformer(method='yeo-johnson',standardize=True).fit(X[:,self.active]) if len(self.active) else None
        return self
    def transform(self,X):
        X=np.asarray(X,dtype=np.float64);result=self.standard.transform(X)
        if len(self.active):result[:,self.active]=self.power.transform(X[:,self.active])
        assert np.isfinite(result).all(),'Nonfinite Yeo-Johnson output'
        return result.astype(np.float32)

class MeanControl(old.AlignedConformer):
    def forward(self,x):
        x=x.index_select(1,self.selected_features)
        tokens=self.value_projection(x.unsqueeze(-1))+self.feature_embedding(self.selected_features).unsqueeze(0)
        local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        cls=self.cls_token.expand(tokens.shape[0],-1,-1);encoded=self.encoder(torch.cat([cls,tokens],dim=1))
        return self.classifier(encoded[:,1:].mean(dim=1)).squeeze(-1)

def build_model(selected,variant,seed,offset):
    if variant!='Attention mean pooling control':return old.build_model(selected,variant,seed,offset,PARAMS)
    def construct():return MeanControl(selected_features=selected,embed_dim=32,nhead=4,num_layers=1,dropout=.3,total_features=19).to(DEVICE)
    old.ex.seed_everything(seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del reference;return model

def mixture_loss(logits,y,rftrain,criterion,beta):
    branch=criterion(logits,y)
    if beta==0:return branch
    probability=.5*rftrain.detach()+.5*torch.sigmoid(logits)
    fused_logit=torch.logit(probability.clamp(1e-6,1-1e-6))
    return (1-beta)*branch+beta*criterion(fused_logit,y)

def fit_predict(X,y,valX,prep,config,variant,seed,offset,rftrain):
    pause_check();started=time.perf_counter()
    selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    model=build_model(selected,variant,seed,offset)
    criterion=old.ex.BinaryFocalLoss(float(np.mean(y==0)),0. if variant=='Weighted BCE gamma0' else 2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(rftrain.astype(np.float32)))
    loader=ResidentLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();total=0.;count=0
        for bx,by,brf in loader:
            optimizer.zero_grad();loss=mixture_loss(model(bx),by,brf,criterion,config['fusion_loss']);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(by);count+=len(by)
        losses.append(total/count);schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():prob=torch.sigmoid(model(torch.from_numpy(scaled).to(DEVICE))).cpu().numpy()
    del model;gc.collect();return prob,np.array(losses),time.perf_counter()-started

def power_prep(X,original,cache):
    key=old.fingerprint(X,metadata=dict(method='yeo-johnson',source=digest(HERE/'exp23_common.py')))
    metadata=cache.with_suffix('.json')
    if cache.exists():
        m=json.loads(metadata.read_text(encoding='utf-8'));assert m['key']==key and digest(cache)==m['SHA256']
        scaler=joblib.load(cache)
    else:
        pause_check();scaler=NeuralPowerScaler().fit(X);cache.parent.mkdir(parents=True,exist_ok=True)
        temp=cache.with_suffix('.joblib.tmp');joblib.dump(scaler,temp);temp.replace(cache)
        atomic_json(dict(key=key,SHA256=digest(cache),active_features=scaler.active.tolist(),lambdas=scaler.power.lambdas_.tolist() if scaler.power is not None else [],constant_fallback='Original standardization only for constant fit columns'),metadata)
    return dict(scaler=scaler,scaled=scaler.transform(X),selected=original['selected'])

def guidance(species,j,X,y,a,v,folder):
    source=HERE/'00_inputs/nested_splits'/species.replace(' ','_')/f'inner{j}.npz'
    with np.load(source) as z:sub=[(z[f'sub{k}_fit'].copy(),z[f'sub{k}_val'].copy()) for k in range(int(z['n_sub']))]
    result=np.full(len(a),np.nan)
    for k,(b,w) in enumerate(sub):
        key=old.fingerprint(X[a[b]],y[a[b]],X[a[w]],metadata=dict(source=digest(source),params=RF_PARAMS,seed=5142+j*100+k,code=digest(HERE/'exp23_common.py')))
        file=folder/'rf_guidance'/f'inner{j}_sub{k}.npz'
        if file.exists():
            with np.load(file) as c:assert str(c['key'])==key;pred=c['probability'].copy()
        else:
            pause_check();t=time.perf_counter();scaler=StandardScaler().fit(X[a[b]])
            rf=RandomForestClassifier(**RF_PARAMS,random_state=5142+j*100+k).fit(scaler.transform(X[a[b]]).astype(np.float32),y[a[b]])
            pred=rf.predict_proba(scaler.transform(X[a[w]]).astype(np.float32))[:,1]
            old.save_npz(file,key=key,probability=pred,seconds=time.perf_counter()-t,fit_indices=a[b],validation_indices=a[w],excluded_inner_validation=v)
            del rf
        result[w]=pred
    assert np.isfinite(result).all();return result

def cached_fit(path,X,y,valX,prep,config,variant,seed,offset,rftrain,archived,v):
    key=old.fingerprint(X,y,valX,prep['selected'],rftrain,metadata=dict(config=config,variant=variant,seed=seed,offset=offset,code=digest(HERE/'exp23_common.py')))
    if path.exists():
        with np.load(path) as z:
            assert str(z['key'])==key;return z['neural'].copy(),str(z['origin']),float(z['seconds'])
    pause_check()
    if config['id']=='Original_R1':
        p=archived['L-Conformer'].to_numpy()[v] if variant=='Full' else (2*archived[variant].to_numpy()-archived.RF.to_numpy())[v]
        p=np.clip(p,0,1).astype(np.float32);origin='REUSE17_ORIGINAL';losses=np.array([]);seconds=0.
    else:p,losses,seconds=fit_predict(X,y,valX,prep,config,variant,seed,offset,rftrain);origin='NEW_FIT'
    assert np.isfinite(p).all()
    old.save_npz(path,key=key,neural=p,origin=origin,seconds=seconds,losses=losses,selected=np.arange(19) if variant=='No L1 selection' else prep['selected'])
    return p,origin,seconds

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for name,h in p['code_sha256'].items():assert digest(HERE/name)==h,'Code changed: '+name
    for name,h in p['dependency_sha256'].items():assert digest(ROOT/name)==h,'Dependency changed: '+name
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    assert digest(HERE/'00_inputs/nested_preflight.csv')==p['nested_preflight_sha256']
    return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path
def complete(folder):
    f=folder/'completion.json'
    if not f.exists():return False
    c=json.loads(f.read_text(encoding='utf-8'));assert c['status']=='COMPLETE'
    for name,h in c['files_sha256'].items():assert digest(folder/name)==h
    return True
