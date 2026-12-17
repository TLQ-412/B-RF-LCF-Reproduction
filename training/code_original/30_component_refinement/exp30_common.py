from pathlib import Path
import sys,os,json,time,gc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'28_runtime_acceleration'))
from exp28_runtime import EpochIndexLoader,core
import numpy as np,pandas as pd,torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
old=core.old;atomic_json=core.atomic_json;digest=core.digest
OFFSETS=[0,1000,2000];BASE_CONFIG=dict(id='H2_STD_SLOPES',heads=2,yeo=False,slopes=True)
CS=np.logspace(-4,4,10)
BASE='Current_Full';NO_L1='Current_NoL1';NO_TR='Current_NoTransformer'
CONFIGS=[dict(id=BASE,selector='original',readout='cls',variant='Full',eligible=False),
 dict(id=NO_L1,selector='original',readout='cls',variant='No L1 selection',eligible=False),
 dict(id=NO_TR,selector='original',readout='cls',variant='No Transformer',eligible=False),
 dict(id='SpatialL1_AP',selector='spatial_best',readout='cls',variant='Full',eligible=True),
 dict(id='SpatialL1_1SE',selector='spatial_1se',readout='cls',variant='Full',eligible=True),
 dict(id='GatedCLSMean',selector='original',readout='gated',variant='Full',eligible=True),
 dict(id='MeanpoolControl',selector='original',readout='mean',variant='Full',eligible=False)]
BY_ID={c['id']:c for c in CONFIGS};VARIANTS=['No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0']

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits and selector caches retained; unfinished fit restarts')

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,'Code changed: '+n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,'Dependency changed: '+n
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p

def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path

def complete(folder):return core.complete(folder)

def selector_path(species,j):return HERE/'02_shared'/species.replace(' ','_')/'selectors'/f'inner{j}.npz'

def select_spatial(species,j,train,X,y,a,original_prep):
    pause_check();XA=X[a];ya=y[a];groups=old.ex.make_spatial_groups(train,100000.)[a];seed=142+j
    key=old.fingerprint(XA,ya,groups,metadata=dict(Cs=CS.tolist(),seed=seed,code=digest(HERE/'exp30_common.py')))
    path=selector_path(species,j)
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key
        return
    cv=old.ex.valid_grouped_splits(XA,ya,groups,3,seed);scores=np.zeros((len(CS),len(cv)));splits={};audits=[]
    for k,(b,w) in enumerate(cv):
        assert not set(b)&set(w) and not set(groups[b])&set(groups[w])
        assert len(np.unique(ya[b]))==len(np.unique(ya[w]))==2
        scaler=StandardScaler().fit(XA[b]);XB=scaler.transform(XA[b]).astype(np.float32);XW=scaler.transform(XA[w]).astype(np.float32)
        splits[f'cv{k}_fit']=b;splits[f'cv{k}_val']=w
        audits.append(dict(Species=species,Inner_Fold=j,Selector_Fold=k,N_Fit=len(b),N_Validation=len(w),Fit_Presences=int(ya[b].sum()),Validation_Presences=int(ya[w].sum()),Group_Overlap=0,Scaler_Subtrain_Only=True))
        for i,C in enumerate(CS):
            pause_check();model=LogisticRegression(C=float(C),penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=seed)
            model.fit(XB,ya[b]);scores[i,k]=average_precision_score(ya[w],model.predict_proba(XW)[:,1])
    means=scores.mean(axis=1);se=scores.std(axis=1,ddof=1)/np.sqrt(len(cv));best=int(np.flatnonzero(means>=means.max()-1e-12)[0])
    threshold=float(means[best]-se[best]);one=int(np.flatnonzero(means>=threshold-1e-12)[0]);contents={}
    fitted={}
    for name,index in [('spatial_best',best),('spatial_1se',one)]:
        if index not in fitted:
            model=LogisticRegression(C=float(CS[index]),penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=seed)
            # The archived scaler was fitted only on this same actual A subset.
            model.fit(original_prep['scaled'],ya);coef=model.coef_.ravel().copy();selected=np.flatnonzero(coef!=0)
            fitted[index]=(coef,selected)
        coef,raw=fitted[index];selected=raw if len(raw) else np.arange(19)
        contents[name+'_selected']=selected;contents[name+'_coef']=coef;contents[name+'_C']=float(CS[index]);contents[name+'_fallback']=len(raw)==0
    path.parent.mkdir(parents=True,exist_ok=True)
    old.save_npz(path,key=key,Cs=CS,scores=scores,means=means,standard_errors=se,best_index=best,oneSE_index=one,oneSE_threshold=threshold,fit_indices_in_outer_train=a,groups_in_A=groups,**splits,**contents)
    pd.DataFrame(audits).to_csv(path.with_suffix('.audit.csv'),index=False)

def prep_for(prep,c,species,j):
    if c['selector']=='original':return dict(prep)
    with np.load(selector_path(species,j)) as z:selected=z[c['selector']+'_selected'].copy()
    return dict(prep,selected=selected)

class GatedSlopeConformer(core.embeddings.FeatureSlopeConformer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.readout_gate=torch.nn.Parameter(torch.zeros(()))
    def forward(self,x):
        if not self.use_transformer:return super().forward(x)
        x=x.index_select(1,self.selected_features)
        tokens=self.value_projection(x.unsqueeze(-1))+self.feature_embedding(self.selected_features).unsqueeze(0)
        tokens=tokens+x.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        if self.use_conv:
            local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        cls=self.cls_token.expand(tokens.shape[0],-1,-1);encoded=self.encoder(torch.cat([cls,tokens],dim=1))
        rep=encoded[:,0]+torch.tanh(self.readout_gate)*encoded[:,1:].mean(dim=1)
        return self.classifier(rep).squeeze(-1)

def build_model(selected,readout,variant,seed,offset):
    def construct():
        cls=GatedSlopeConformer if readout=='gated' else core.embeddings.FeatureSlopeConformer
        return cls(selected_features=selected,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=variant!='No local convolution',use_transformer=variant!='No Transformer',feature_slopes=True,mean_readout=readout=='mean').to(core.DEVICE)
    old.ex.seed_everything(seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        result=construct()
    del reference;return result

def fit_predict(X,y,valX,prep,readout,variant,seed,offset):
    torch.set_num_threads(1);pause_check();started=time.perf_counter()
    selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    model=build_model(selected,readout,variant,seed,offset)
    criterion=old.ex.BinaryFocalLoss(float((y==0).mean()),0. if variant=='Weighted BCE gamma0' else 2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=core.DEVICE)
    model.train();losses=[]
    for epoch in range(60):
        pause_check();pending=[];sizes=[]
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            pending.append(loss.detach());sizes.append(len(by))
        total=0.
        for value,n in zip(torch.stack(pending).cpu().tolist(),sizes):total+=float(value)*n
        losses.append(total/sum(sizes));schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(scaled).to(core.DEVICE))).cpu().numpy()
    gate=float(torch.tanh(model.readout_gate).detach().cpu()) if hasattr(model,'readout_gate') else None
    del model;gc.collect();return q,np.array(losses),time.perf_counter()-started,gate

def archived_fit(species,j,offset,X,y,V,selected,readout,variant):
    # Source reuse is based on the actual neural function, never selector C.
    if variant!='No Transformer' and readout!='cls':return None,None
    safe=species.replace(' ','_');candidates=[]
    if variant in ['Full','No L1 selection']:
        candidates=[('26_fixed_combination_all49','Full'),('27_matched_combination_ablation','No L1 selection')]
    else:candidates=[('27_matched_combination_ablation',variant)]
    for directory,source_variant in candidates:
        base=ROOT/directory/'01_cases'/safe/'fold00/neural_checkpoints'
        path=base/f'offset{offset}'/f'inner{j}.npz' if directory.startswith('26') else base/source_variant.replace(' ','_')/f'offset{offset}'/f'inner{j}.npz'
        with np.load(path) as z:
            if not np.array_equal(z['selected'],selected):continue
            if directory.startswith('26'):
                expected=old.fingerprint(X,y,V,selected,metadata=dict(config=BASE_CONFIG,variant='Full',seed=142+j,offset=offset,code=digest(ROOT/'24_combination_screen/exp24_common.py')))
            else:expected=old.fingerprint(X,y,V,selected,metadata=dict(config=BASE_CONFIG,variant=source_variant,seed=142+j,offset=offset,training_code=digest(ROOT/'24_combination_screen/exp24_common.py')))
            assert str(z['key'])==expected,path
            return z['neural'].copy(),'REUSE:'+str(path.relative_to(ROOT))
    return None,None

def cached_fit(X,y,V,prep,c,variant,offset,species,j):
    selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    effective_readout='no_attention_mean' if variant=='No Transformer' else c['readout']
    identity=dict(readout=effective_readout,conv=variant!='No local convolution',attention=variant!='No Transformer',gamma=0. if variant=='Weighted BCE gamma0' else 2.,seed=142+j,offset=offset,code=digest(HERE/'exp30_common.py'))
    key=old.fingerprint(X,y,V,selected,metadata=identity)
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'inner{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;gate=float(z['gate']) if np.isfinite(z['gate']) else None;return z['neural'].copy(),'REUSE_SHARED',0.,gate
    pause_check();q,origin=archived_fit(species,j,offset,X,y,V,selected,c['readout'],variant)
    if q is None:q,losses,seconds,gate=fit_predict(X,y,V,prep,c['readout'],variant,142+j,offset);origin='NEW_FIT'
    else:losses=np.array([]);seconds=0.;gate=None
    assert np.isfinite(q).all() and len(q)==len(V)
    old.save_npz(path,key=key,selected=selected,neural=q,losses=losses,seconds=seconds,origin=origin,gate=np.nan if gate is None else gate,identity=json.dumps(identity,sort_keys=True))
    return q,origin,seconds,gate
