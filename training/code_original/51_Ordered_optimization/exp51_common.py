from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'45_Training_inference_gap'))
import exp45_common as previous
from exp45_worker import score_predictions
core=previous.core;old=previous.old;torch=previous.torch;np=previous.np;pd=previous.pd;atomic_json=previous.atomic_json;digest=previous.digest;metric_scores=previous.metric_scores
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
OFFSETS=[0,1000,2000];VARIANTS=['NoL1','NoConv','NoTransformer','BCE','AttentionMean'];PHASES=['A','B','C'];CS=[.01,.1,1.,10.]
def spec(id,phase,lam=0.,selector='original',ple=False,eligible=True):return dict(id=id,phase=phase,lam=lam,selector=selector,ple=ple,eligible=eligible)
BASE=spec('CurrentSeedMean50','base',eligible=False);LINEAR=spec('LinearBudget','B',selector='linear',eligible=False)
SPECS=dict(A=[spec('FusionBrier005','A',lam=.05),spec('FusionBrier010','A',lam=.1)],B=[LINEAR,spec('SplineBudget','B',selector='spline')],C=[spec('ResidualPLE4','C',ple=True)])
RF_PARAMS=dict(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=2)
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits retained; unfinished fit restarts')
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256'];return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for r in m[m.Species.eq(species)].itertuples():assert digest(ROOT/r.Path)==r.SHA256,r.Path
def complete(folder):return previous.complete(folder)
def nested(species,j,A,V):
    path=ROOT/'23_fusion_loss_YeoJohnson/00_inputs/nested_splits'/species.replace(' ','_')/f'inner{j}.npz'
    with np.load(path) as z:
        assert np.array_equal(A,z['a']) and np.array_equal(V,z['v']);groups=z['groups'].copy();parts=[(z[f'sub{k}_fit'].copy(),z[f'sub{k}_val'].copy()) for k in range(int(z['n_sub']))]
    count=np.zeros(len(A),int)
    for D,E in parts:
        assert not set(groups[A[D]])&set(groups[A[E]]) and not set(groups[A[D]])&set(groups[V]);assert not set(A[D])&set(V) and not set(A[E])&set(V);count[E]+=1
    assert (count==1).all();return path,parts
def guidance(species,j,X,y,A,V):
    source,parts=nested(species,j,A,V);result=np.full(len(A),np.nan)
    for k,(D,E) in enumerate(parts):
        pause_check();key=old.fingerprint(X[A[D]],y[A[D]],X[A[E]],metadata=dict(source=digest(source),params=RF_PARAMS,seed=5142+j*100+k,code=digest(ROOT/'23_fusion_loss_YeoJohnson/exp23_common.py')))
        name=f'inner{j}_sub{k}.npz';own=HERE/'02_shared'/species.replace(' ','_')/'rf_guidance'/name;legacy=ROOT/'23_fusion_loss_YeoJohnson/02_shared'/species.replace(' ','_')/'rf_guidance'/name;path=own if own.exists() else legacy
        if path.exists():
            with np.load(path) as z:
                assert str(z['key'])==key and np.array_equal(z['fit_indices'],A[D]) and np.array_equal(z['validation_indices'],A[E]) and np.array_equal(z['excluded_inner_validation'],V);q=z['probability'].copy()
        else:
            sc=StandardScaler().fit(X[A[D]]);rf=RandomForestClassifier(**RF_PARAMS,random_state=5142+j*100+k).fit(sc.transform(X[A[D]]).astype(np.float32),y[A[D]])
            q=rf.predict_proba(sc.transform(X[A[E]]).astype(np.float32))[:,1];old.save_npz(own,key=key,probability=q,fit_indices=A[D],validation_indices=A[E],excluded_inner_validation=V);print('RF_GUIDE_NEW',species,j,k,flush=True)
        assert q.shape==(len(E),) and np.isfinite(q).all() and ((q>=0)&(q<=1)).all();result[E]=q
    assert np.isfinite(result).all();return result
class ProxyBasis:
    def __init__(self,kind):self.kind=kind
    def fit(self,X):
        self.active=np.flatnonzero(np.ptp(X,axis=0)>1e-12);self.spline=None;self.fallback=[]
        if not len(self.active):return self
        a=X[:,self.active]
        if self.kind=='spline':
            knots=np.quantile(a,np.linspace(0,1,4),axis=0)
            for k in range(len(self.active)):
                if np.any(np.diff(knots[:,k])<=1e-12):knots[:,k]=np.linspace(a[:,k].min(),a[:,k].max(),4);self.fallback.append(int(self.active[k]))
            self.spline=SplineTransformer(knots=knots,degree=3,include_bias=False,extrapolation='linear').fit(a);a=self.spline.transform(a)
        self.scaler=StandardScaler().fit(a);self.width=a.shape[1]//len(self.active);return self
    def transform(self,X):
        if not len(self.active):return np.zeros((len(X),1))
        a=X[:,self.active];a=self.spline.transform(a) if self.spline is not None else a;return self.scaler.transform(a)
def selected_mask(species,j,X,y,A,V,prep,kind):
    if kind=='original':return prep['selected']
    source,parts=nested(species,j,A,V);key=old.fingerprint(X[A],y[A],prep['selected'],metadata=dict(kind=kind,splits=digest(source),Cs=CS,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'selectors'/f'j{j}_{kind}.npz'
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['selected'].copy()
    scores=np.zeros((len(CS),len(parts)))
    for k,(D,E) in enumerate(parts):
        pause_check();basis=ProxyBasis(kind).fit(X[A[D]]);xd=basis.transform(X[A[D]]);xe=basis.transform(X[A[E]])
        for i,C in enumerate(CS):
            m=LogisticRegression(C=C,penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=142+j).fit(xd,y[A[D]]);scores[i,k]=average_precision_score(y[A[E]],m.predict_proba(xe)[:,1])
    pick=int(np.flatnonzero(scores.mean(axis=1)>=scores.mean(axis=1).max()-1e-12)[0]);basis=ProxyBasis(kind).fit(X[A]);m=LogisticRegression(C=CS[pick],penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,random_state=142+j).fit(basis.transform(X[A]),y[A]);rank=np.zeros(19)
    if len(basis.active):rank[basis.active]=np.linalg.norm(m.coef_.ravel().reshape(len(basis.active),basis.width),axis=1)
    K=len(prep['selected']);chosen=np.lexsort((np.arange(19),-rank))[:K];chosen=np.sort(chosen)
    old.save_npz(path,key=key,selected=chosen,original_K=K,group_score=rank,Cs=CS,scores=scores,chosen_C=CS[pick],fallback_columns=np.array(basis.fallback),cv_topK_applied=False);return chosen
def recipe(s,variant):return dict(lam=s['lam'],ple=s['ple'],conv=variant!='NoConv',attention=variant!='NoTransformer',pool='mean' if variant in ['NoTransformer','AttentionMean'] else 'cls',gamma=0. if variant=='BCE' else 2.)
def ple_knots(prep):return np.quantile(prep['scaled'],np.linspace(0,1,5),axis=0).T.astype(np.float32)
class ResidualPLE(core.embeddings.FeatureSlopeConformer):
    def __init__(self,*args,knots,**kw):
        super().__init__(*args,**kw);self.register_buffer('ple_lo',torch.as_tensor(knots[:,:-1].copy()));self.register_buffer('ple_width',torch.as_tensor(np.maximum(np.diff(knots,axis=1),1e-5)));self.ple_delta=torch.nn.Parameter(torch.zeros(19,4,32))
    def forward(self,x):
        v=x.index_select(1,self.selected_features);t=self.value_projection(v.unsqueeze(-1));t=t+self.feature_embedding(self.selected_features).unsqueeze(0);t=t+v.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        basis=((v.unsqueeze(-1)-self.ple_lo[self.selected_features])/self.ple_width[self.selected_features]).clamp(0,1);t=t+torch.einsum('ntk,tkd->ntd',basis,self.ple_delta[self.selected_features])
        if self.use_conv:t=self.local_norm(t+self.local_conv(t.transpose(1,2)).transpose(1,2))
        if self.use_transformer:
            z=self.encoder(torch.cat([self.cls_token.expand(len(x),-1,-1),t],dim=1));rep=z[:,1:].mean(dim=1) if self.mean_readout else z[:,0]
        else:rep=t.mean(dim=1)
        return self.classifier(rep).squeeze(-1)
def build_model(mask,s,variant,seed,offset,knots):
    sig=recipe(s,variant)
    def make():
        kw=dict(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=sig['conv'],use_transformer=sig['attention'],feature_slopes=True,mean_readout=sig['pool']=='mean')
        return (ResidualPLE(**kw,knots=knots) if sig['ple'] else core.embeddings.FeatureSlopeConformer(**kw)).to(core.DEVICE)
    old.ex.seed_everything(seed);ref=make()
    if offset==0:return ref
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if devices:torch.cuda.manual_seed_all(seed+offset)
        model=make()
    del ref;return model
def torch_link(q,alpha,gamma):
    q=q.to(torch.float64).clamp(1e-7,1-1e-7)
    hp=(1-q)**gamma/q-gamma*(1-q)**(gamma-1)*q.log() if gamma else 1/q
    hn=q**gamma/(1-q)-gamma*q**(gamma-1)*torch.log1p(-q) if gamma else 1/(1-q)
    return (1-alpha)*hn/(alpha*hp+(1-alpha)*hn)
def fit_predict(X,y,V,prep,mask,s,variant,j,offset,guide,knots):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(s,variant);model=build_model(mask,s,variant,142+j,offset,knots);alpha=float((y==0).mean());focal=old.ex.BinaryFocalLoss(alpha,sig['gamma']);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(guide.astype(np.float32)));loader=previous.prior.prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(142+j),device=core.DEVICE);model.train();losses=[]
    for epoch in range(60):
        pause_check();values=[];sizes=[]
        for bx,by,brf in loader:
            opt.zero_grad();z=model(bx);loss=focal(z,by)
            if sig['lam']:loss=loss+sig['lam']*((.5*brf.detach()+.5*torch_link(torch.sigmoid(z),alpha,sig['gamma'])-by)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();values.append(loss.detach());sizes.append(len(by))
        losses.append(sum(v*n for v,n in zip(torch.stack(values).cpu().tolist(),sizes))/sum(sizes));sch.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert np.isfinite(q).all();del model;gc.collect();return q,np.array(losses),time.perf_counter()-start
def cached_nn(species,j,offset,X,y,V,prep,mask,s,variant,guide,knots):
    pause_check();sig=recipe(s,variant);g=guide if sig['lam'] else np.empty(0);kn=knots if sig['ple'] else np.empty(0);key=old.fingerprint(X,y,V,mask,g,kn,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)));path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q=None;origin=None;seconds=0.;losses=np.empty(0)
    if not sig['lam'] and not sig['ple']:q,origin=previous.legacy_nn(species,j,offset,X,y,V,mask,previous.BASE_SPEC,variant)
    if q is None:q,losses,seconds=fit_predict(X,y,V,prep,mask,s,variant,j,offset,guide,knots);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,mask=mask,signature=json.dumps(sig,sort_keys=True),origin=origin,seconds=seconds,losses=losses);return q,origin,seconds
