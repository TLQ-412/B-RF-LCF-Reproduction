from pathlib import Path
import os,sys,json,time,gc,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'33_ROC_meanpool_replication'))
import exp33_common as prior
core=prior.core;old=prior.old;torch=prior.torch;np=prior.np;pd=prior.pd
atomic_json=prior.atomic_json;digest=prior.digest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss
from sklearn.exceptions import ConvergenceWarning
OFFSETS=[0,1000,2000]
CONTROLS=['CurrentCLS','NoL1CLS','MeanReference','NoTransformerMean']
CANDIDATES=['AdaptiveL1CLS','MeanFeatureDrop','MeanRDrop']
EXTRAS=['NoTrFeatureDrop','NoTrRDrop','MeanTwoPassFocal']
CS=np.array([.01,.1,1.,10.])

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed NN/selector caches retained; unfinished fit restarts')
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path
def complete(folder):return prior.complete(folder)

def adaptive_scale(x,y,seed):
    ridge=LogisticRegression(C=1.,penalty='l2',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=seed).fit(x,y)
    beta=ridge.coef_.ravel().copy();raw=np.abs(beta)+.05
    scale=np.clip(raw/np.median(raw),.25,4.)
    assert np.isfinite(scale).all() and scale.min()>=.25 and scale.max()<=4.
    return scale,beta

def adaptive_mask(species,j,train,X,y,A,prep):
    groups=old.ex.make_spatial_groups(train,100000.)[A];key=old.fingerprint(X[A],y[A],groups,metadata=dict(code=digest(__file__),Cs=CS.tolist(),seed=142+j))
    path=HERE/'02_shared'/species.replace(' ','_')/'selector'/f'j{j}.npz'
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['selected'].copy()
    pause_check();cv=old.ex.valid_grouped_splits(X[A],y[A],groups,3,142+j);scores=np.zeros((len(CS),len(cv)));audits=[];subsets={}
    for k,(b,w) in enumerate(cv):
        assert not set(groups[b])&set(groups[w])
        scaler=StandardScaler().fit(X[A][b]);xb=scaler.transform(X[A][b]).astype(np.float32);xw=scaler.transform(X[A][w]).astype(np.float32)
        scale,beta=adaptive_scale(xb,y[A][b],142+j)
        subsets[f'cv{k}_fit']=b;subsets[f'cv{k}_val']=w;subsets[f'cv{k}_scale']=scale;subsets[f'cv{k}_ridge_beta']=beta
        for i,C in enumerate(CS):
            pause_check();model=LogisticRegression(C=float(C),penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=142+j)
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter('always',ConvergenceWarning);model.fit(xb*scale,y[A][b])
            scores[i,k]=average_precision_score(y[A][w],model.predict_proba(xw*scale)[:,1])
            audits.append(dict(Species=species,J=j,CV_Fold=k,C=C,AP=scores[i,k],N_Subfit=len(b),N_Subval=len(w),Convergence_Warnings=sum(issubclass(t.category,ConvergenceWarning) for t in notes)))
    mean=scores.mean(axis=1);pick=int(np.flatnonzero(mean>=mean.max()-1e-12)[0]);scale,beta=adaptive_scale(prep['scaled'],y[A],142+j)
    model=LogisticRegression(C=float(CS[pick]),penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=142+j)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(prep['scaled']*scale,y[A])
    raw=np.flatnonzero(model.coef_.ravel()!=0);selected=raw if len(raw) else np.arange(19)
    old.save_npz(path,key=key,selected=selected,fallback_all19=len(raw)==0,coefficients=model.coef_.ravel(),scale=scale,ridge_beta=beta,Cs=CS,scores=scores,chosen_C=CS[pick],groups=groups,final_convergence_warnings=sum(issubclass(t.category,ConvergenceWarning) for t in notes),**subsets)
    pd.DataFrame(audits).to_csv(path.with_suffix('.cv.csv'),index=False);return selected

def signature(arm):
    return dict(mean=arm not in ['CurrentCLS','NoL1CLS','AdaptiveL1CLS'],attention=arm not in ['NoTransformerMean','NoTrFeatureDrop','NoTrRDrop'],token_drop=.1 if arm in ['MeanFeatureDrop','NoTrFeatureDrop'] else 0.,n_forward=2 if arm in ['MeanRDrop','NoTrRDrop','MeanTwoPassFocal'] else 1,KLcoef=1. if arm in ['MeanRDrop','NoTrRDrop'] else 0.)

class FeatureDropConformer(core.embeddings.FeatureSlopeConformer):
    def __init__(self,*args,token_drop=0.,**kwargs):super().__init__(*args,**kwargs);self.token_drop=token_drop
    def forward(self,x):
        if not self.training or self.token_drop==0:return super().forward(x)
        values=x.index_select(1,self.selected_features)
        tokens=self.value_projection(values.unsqueeze(-1))+self.feature_embedding(self.selected_features).unsqueeze(0)
        tokens=tokens+values.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        mask=(torch.rand((len(x),tokens.shape[1],1),device=x.device)>=self.token_drop).to(tokens.dtype)/(1-self.token_drop)
        tokens=tokens*mask
        if self.use_conv:
            local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        if self.use_transformer:
            cls=self.cls_token.expand(len(x),-1,-1);encoded=self.encoder(torch.cat([cls,tokens],dim=1));rep=encoded[:,1:].mean(dim=1) if self.mean_readout else encoded[:,0]
        else:rep=tokens.mean(dim=1)
        return self.classifier(rep).squeeze(-1)

def build_model(selected,arm,seed,offset):
    sig=signature(arm)
    def construct():return FeatureDropConformer(selected_features=selected,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=True,use_transformer=sig['attention'],feature_slopes=True,mean_readout=sig['mean'],token_drop=sig['token_drop']).to(core.DEVICE)
    old.ex.seed_everything(seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del reference;return model

def symmetric_kl(a,b):return (.5*(torch.sigmoid(a)-torch.sigmoid(b))*(a-b)).mean()

def fit_predict(X,y,V,prep,selected,arm,seed,offset):
    torch.set_num_threads(1);pause_check();started=time.perf_counter();model=build_model(selected,arm,seed,offset);sig=signature(arm)
    alpha=float((y==0).mean());focal=old.ex.BinaryFocalLoss(alpha,2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=core.DEVICE)
    model.train();losses=[]
    for epoch in range(60):
        pause_check();pending=[];sizes=[]
        for bx,by in loader:
            optimizer.zero_grad();a=model(bx);loss=focal(a,by)
            if sig['n_forward']==2:
                b=model(bx);loss=.5*(loss+focal(b,by))
                if sig['KLcoef']:loss=loss+sig['KLcoef']*2*alpha*(1-alpha)*symmetric_kl(a,b)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();pending.append(loss.detach());sizes.append(len(by))
        total=0.
        for value,n in zip(torch.stack(pending).cpu().tolist(),sizes):total+=value*n
        losses.append(total/sum(sizes));schedule.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert q.shape==(len(V),) and np.isfinite(q).all()
    seconds=time.perf_counter()-started;del model;gc.collect();return q,np.array(losses),seconds

def legacy_fit(species,j,offset,X,y,V,selected,sig):
    if sig['n_forward']!=1 or sig['token_drop'] or sig['KLcoef']:return None,None
    readout='mean' if sig['mean'] else 'cls';variant='Full' if sig['attention'] else 'No Transformer'
    key=prior.identity_key(X,y,V,selected,readout,variant,j,offset,digest(ROOT/'33_ROC_meanpool_replication/exp33_common.py'))
    path=ROOT/'33_ROC_meanpool_replication/02_shared'/species.replace(' ','_')/f'inner{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key and np.array_equal(z['selected'],selected);return z['neural'].copy(),'REUSE33'
    q,origin=prior.old30_cache(species,j,offset,X,y,V,selected,readout,variant)
    if q is not None:return q,origin
    return prior.previous.archived_fit(species,j,offset,X,y,V,selected,readout,variant)

def cached_fit(species,j,offset,X,y,V,prep,selected,arm):
    pause_check();sig=signature(arm);key=old.fingerprint(X,y,V,selected,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'inner{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q,origin=legacy_fit(species,j,offset,X,y,V,selected,sig);losses=np.array([]);seconds=0.
    if q is None:q,losses,seconds=fit_predict(X,y,V,prep,selected,arm,142+j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,selected=selected,signature=json.dumps(sig,sort_keys=True),losses=losses,seconds=seconds,origin=origin)
    return q,origin,seconds
