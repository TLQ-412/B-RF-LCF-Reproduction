from pathlib import Path
import os,sys,json,time,gc,hashlib
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'19_targeted_component_development'))
import target_common as previous
import numpy as np,pandas as pd,torch
from resident_loader import ResidentLoader
old=previous.old;atomic_json=old.atomic_json;digest=old.digest;DEVICE=old.DEVICE
OFFSETS=[0,1000,2000];VARIANTS=['Full','No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0','Attention mean pooling control']
CONFIGS=[dict(id='Original_R1',feature_slopes=False,decay='all'),dict(id='FeatureSlopes',feature_slopes=True,decay='all'),dict(id='GroupedDecay',feature_slopes=False,decay='grouped'),dict(id='FeatureSlopes_GroupedDecay',feature_slopes=True,decay='grouped')]
CONFIG_BY_ID={c['id']:c for c in CONFIGS}
PARAMS=dict(embed_dim=32,nhead=4,num_layers=1,dropout=.3,gamma=2.,lr=.0005,weight_decay=.0001,batch_size=64,epochs=60)
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed neural fit outputs retained; unfinished fit restarts')

class FeatureSlopeConformer(old.AlignedConformer):
    def __init__(self,*args,feature_slopes=False,mean_readout=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.feature_slopes=feature_slopes;self.mean_readout=mean_readout
        # Zero allocation consumes no RNG. t_j=(w+delta_j)*x_j+b+e_j,
        # preserving the original initial forward function exactly.
        self.feature_delta=torch.nn.Parameter(torch.zeros(19,PARAMS['embed_dim']),requires_grad=feature_slopes)
    def forward(self,x):
        if not self.feature_slopes and not self.mean_readout:return super().forward(x)
        x=x.index_select(1,self.selected_features)
        tokens=self.value_projection(x.unsqueeze(-1))
        tokens=tokens+self.feature_embedding(self.selected_features).unsqueeze(0)
        if self.feature_slopes:tokens=tokens+x.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        if self.use_conv:
            local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        if self.use_transformer:
            cls=self.cls_token.expand(tokens.shape[0],-1,-1)
            encoded=self.encoder(torch.cat([cls,tokens],dim=1))
            representation=encoded[:,1:].mean(dim=1) if self.mean_readout else encoded[:,0]
        else:representation=tokens.mean(dim=1)
        return self.classifier(representation).squeeze(-1)

def build_model(selected,config,variant,seed,offset):
    def construct():return FeatureSlopeConformer(selected_features=selected,embed_dim=32,nhead=4,num_layers=1,dropout=.3,total_features=19,use_conv=variant!='No local convolution',use_transformer=variant!='No Transformer',feature_slopes=config['feature_slopes'],mean_readout=variant=='Attention mean pooling control').to(DEVICE)
    old.ex.seed_everything(seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del reference;return model

def optimizer_for(model,config):
    if config['decay']=='all':return torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    norm_ids={id(p) for m in model.modules() if isinstance(m,torch.nn.LayerNorm) for p in m.parameters(recurse=False)}
    decay=[];no_decay=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        excluded=(name.startswith(('value_projection.','feature_embedding.')) or name in ['feature_delta','cls_token'] or name.endswith('.bias') or id(p) in norm_ids)
        (no_decay if excluded else decay).append(p)
    assert len({id(p) for p in decay+no_decay})==sum(p.requires_grad for p in model.parameters())
    return torch.optim.AdamW([dict(params=decay,weight_decay=.0001),dict(params=no_decay,weight_decay=0.)],lr=.0005)

def fit_predict(X,y,valX,prep,config,variant,seed,offset):
    pause_check();started=time.perf_counter();selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    model=build_model(selected,config,variant,seed,offset)
    criterion=old.ex.BinaryFocalLoss(float(np.mean(y==0)),0. if variant=='Weighted BCE gamma0' else 2.)
    optimizer=optimizer_for(model,config);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=ResidentLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();total=0.;count=0
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(by);count+=len(by)
        losses.append(total/count);schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():prob=torch.sigmoid(model(torch.from_numpy(scaled).to(DEVICE))).cpu().numpy()
    parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
    del model;gc.collect();return prob,np.array(losses),time.perf_counter()-started,parameters

def cached_fit(path,X,y,valX,prep,config,variant,seed,offset,archived,v):
    key=old.fingerprint(X,y,valX,prep['selected'],metadata=dict(config=config,variant=variant,seed=seed,offset=offset,code=digest(HERE/'exp21_common.py')))
    if path.exists():
        with np.load(path) as z:
            assert str(z['key'])==key;return z['neural'].copy(),str(z['origin']),float(z['seconds']),int(z['trainable_parameters'])
    pause_check()
    if config['id']=='Original_R1' and variant!='Attention mean pooling control':
        if variant=='Full':p=archived['L-Conformer'].to_numpy()[v]
        else:p=(2*archived[variant].to_numpy()-archived.RF.to_numpy())[v]
        p=np.clip(p,0,1).astype(np.float32);losses=np.array([]);seconds=0.;origin='REUSE17_ORIGINAL';parameters=-1
    else:p,losses,seconds,parameters=fit_predict(X,y,valX,prep,config,variant,seed,offset);origin='NEW_FIT'
    assert np.isfinite(p).all()
    old.save_npz(path,key=key,neural=p,origin=origin,seconds=seconds,trainable_parameters=parameters,selected=np.arange(19) if variant=='No L1 selection' else prep['selected'],losses=losses)
    return p,origin,seconds,parameters

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for name,h in p['code_sha256'].items():assert digest(HERE/name)==h,'Code changed: '+name
    for name,h in p['dependency_sha256'].items():assert digest(ROOT/name)==h,'Dependency changed: '+name
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path
def complete(folder):
    p=folder/'completion.json'
    if not p.exists():return False
    c=json.loads(p.read_text(encoding='utf-8'));assert c['status']=='COMPLETE'
    for name,h in c['files_sha256'].items():assert digest(folder/name)==h
    return True
