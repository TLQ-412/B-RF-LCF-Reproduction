from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'41_RDrop_AP_calibration'))
import exp41_common as previous
prior=previous.prior;core=previous.core;old=previous.old;torch=previous.torch;np=previous.np;pd=previous.pd
atomic_json=previous.atomic_json;digest=previous.digest;StandardScaler=previous.StandardScaler
from scipy.special import expit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegressionCV
OFFSETS=[0,1000,2000]
CAL_ARMS=previous.CAL_ARMS
SPECS=[dict(id='KLWarm20',pool='mean',balanced=False,ramp=True,selector='original'),dict(id='ClassBalancedKL',pool='mean',balanced=True,ramp=False,selector='original'),dict(id='DynamicPoolRDrop',pool='dynamic',balanced=False,ramp=False,selector='original'),dict(id='UnweightedL1RDrop',pool='mean',balanced=False,ramp=False,selector='unweighted')]
BASE_SPEC=dict(id='BaseRDrop',pool='mean',balanced=False,ramp=False,selector='original')

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits/calibrators retained; unfinished fit restarts')
prior.pause_check=pause_check
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for r in m[m.Species.eq(species)].itertuples():assert digest(ROOT/r.Path)==r.SHA256,r.Path
def complete(folder):return previous.complete(folder)
def split_path(species,j):return ROOT/'41_RDrop_AP_calibration/00_inputs/splits'/species.replace(' ','_')/f'j{j}.npz'
def logits(q):
    q=np.clip(np.asarray(q,float),1e-6,1-1e-6);return np.log(q)-np.log1p(-q)
def intercept_fit(q,y):
    z=logits(q);target=float(np.mean(y));assert 0<target<1
    f=lambda b:float(expit(z+b).mean()-target)
    assert f(-40)<=0<=f(40)
    b=float(brentq(f,-40.,40.,xtol=1e-12,rtol=1e-12,maxiter=1000));assert abs(f(b))<1e-10
    return dict(b=b,Residual=abs(f(b)),N=len(y),Positives=int(np.sum(y)),Clip_Fraction=float(np.mean((np.asarray(q)<1e-6)|(np.asarray(q)>1-1e-6))))
def intercept_apply(q,c):return expit(logits(q)+c['b'])
def recipe(spec,variant='Full'):
    return dict(pool=spec['pool'],balanced=spec['balanced'],ramp=spec['ramp'],attention=variant!='NoTransformer',n_forward=1 if spec['id']=='CurrentCLS' else 2,KLcoef=0. if spec['id'] in ['CurrentCLS','MeanTwoPassFocal'] else 1.)

class PoolConformer(prior.FeatureDropConformer):
    def __init__(self,*args,dynamic=False,**kwargs):
        super().__init__(*args,**kwargs);self.dynamic=dynamic
        if dynamic:self.pool_vector=torch.nn.Parameter(torch.zeros(32))
    def forward(self,x):
        if not self.dynamic:return super().forward(x)
        v=x.index_select(1,self.selected_features);tokens=self.value_projection(v.unsqueeze(-1))+self.feature_embedding(self.selected_features).unsqueeze(0)+v.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        local=self.local_conv(tokens.transpose(1,2)).transpose(1,2);tokens=self.local_norm(tokens+local)
        if self.use_transformer:
            cls=self.cls_token.expand(len(x),-1,-1);tokens=self.encoder(torch.cat([cls,tokens],dim=1))[:,1:]
        w=torch.softmax(torch.einsum('btd,d->bt',tokens,self.pool_vector)/np.sqrt(32.),dim=1)
        return self.classifier((tokens*w.unsqueeze(-1)).sum(dim=1)).squeeze(-1)

def build_model(mask,spec,variant,seed,offset):
    sig=recipe(spec,variant)
    def construct():return PoolConformer(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=True,use_transformer=sig['attention'],feature_slopes=True,mean_readout=spec['pool']!='cls',token_drop=0.,dynamic=spec['pool']=='dynamic').to(core.DEVICE)
    old.ex.seed_everything(seed);ref=construct()
    if offset==0:return ref
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del ref;return model

def kl_value(a,b,y,balanced):
    d=.5*(torch.sigmoid(a)-torch.sigmoid(b))*(a-b)
    if not balanced:return d.mean()
    return .5*((d*y).sum()/y.sum().clamp_min(1)+(d*(1-y)).sum()/(1-y).sum().clamp_min(1))
def ramp_weight(epoch):return min(1.,epoch/19.)

def fit_predict(X,y,V,prep,mask,spec,variant,j,offset):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(spec,variant);model=build_model(mask,spec,variant,142+j,offset);alpha=float((y==0).mean());loss_fn=old.ex.BinaryFocalLoss(alpha,2.)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=prior.prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(142+j),device=core.DEVICE)
    losses=[];missing_batches=0;model.train()
    for epoch in range(60):
        pause_check();pending=[];sizes=[];class_counts=[]
        for bx,by in loader:
            opt.zero_grad();a=model(bx);loss=loss_fn(a,by)
            if sig['n_forward']==2:
                b=model(bx);loss=.5*(loss+loss_fn(b,by))
                if sig['KLcoef']:
                    weight=ramp_weight(epoch) if sig['ramp'] else 1.
                    loss=loss+weight*2*alpha*(1-alpha)*kl_value(a,b,by,sig['balanced'])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();pending.append(loss.detach());sizes.append(len(by));class_counts.append(by.sum().detach())
        total=0.
        for value,n in zip(torch.stack(pending).cpu().tolist(),sizes):total+=value*n
        count=torch.stack(class_counts).cpu().numpy();missing_batches+=int(np.sum((count==0)|(count==np.asarray(sizes))))
        losses.append(total/sum(sizes));sch.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert np.isfinite(q).all();del model;gc.collect();return q,np.array(losses),time.perf_counter()-start,missing_batches

def old_profile(spec,variant):
    s=recipe(spec,variant)
    if s['pool']=='dynamic' or s['balanced'] or s['ramp']:return None
    if s['n_forward']==1:return 'CurrentCLS'
    if s['KLcoef']==0:return 'MeanTwoPassFocal'
    return 'MeanRDrop' if s['attention'] else 'NoTrRDrop'

def cached_nn(species,context,j,offset,X,y,V,prep,mask,spec,variant='Full',legacy=True):
    pause_check();sig=recipe(spec,variant);key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/context/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q=None;origin=None;seconds=0.;losses=np.array([]);missing=-1;profile=old_profile(spec,variant)
    if legacy and profile:
        ps=prior.signature(profile)
        ref=old.fingerprint(X,y,V,mask,metadata=dict(signature=ps,seed=142+j,offset=offset,code=digest(ROOT/'40_regularization_adaptive/exp40_common.py')))
        source=ROOT/'40_regularization_adaptive/02_shared'/species.replace(' ','_')/'nn'/f'inner{j}_offset{offset}'/(ref+'.npz')
        if source.exists():
            with np.load(source) as z:assert str(z['key'])==ref;q=z['q'].copy()
            origin='REUSE40'
        if q is None:
            ref=old.fingerprint(X,y,V,mask,metadata=dict(signature=ps,seed=142+j,offset=offset,train_code=digest(ROOT/'40_regularization_adaptive/exp40_common.py'),code=digest(ROOT/'41_RDrop_AP_calibration/exp41_common.py')))
            source=ROOT/'41_RDrop_AP_calibration/02_shared'/species.replace(' ','_')/'nn'/'final'/f'j{j}_offset{offset}'/(ref+'.npz')
            if source.exists():
                with np.load(source) as z:assert str(z['key'])==ref;q=z['q'].copy()
                origin='REUSE41'
        if q is None:q,origin=prior.legacy_fit(species,j,offset,X,y,V,mask,ps)
    if q is None:q,losses,seconds,missing=fit_predict(X,y,V,prep,mask,spec,variant,j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,mask=mask,signature=json.dumps(sig,sort_keys=True),origin=origin,seconds=seconds,losses=losses,missing_class_batches=missing);return q,origin,seconds

def unweighted_mask(species,j,X,y,prep):
    path=HERE/'02_shared'/species.replace(' ','_')/'selectors'/f'j{j}.npz';key=old.fingerprint(X,y,metadata=dict(seed=142+j,code=digest(__file__)))
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['selected'].copy()
    pause_check();minor=int(np.bincount(y.astype(int),minlength=2).min());assert minor>=2
    m=LogisticRegressionCV(Cs=10,cv=min(3,minor),penalty='l1',solver='liblinear',class_weight=None,scoring='average_precision',max_iter=3000,random_state=142+j).fit(prep['scaled'],y)
    raw=np.flatnonzero(m.coef_.ravel()!=0);selected=raw if len(raw) else np.arange(19)
    old.save_npz(path,key=key,selected=selected,coefficients=m.coef_.ravel(),chosen_C=m.C_,fallback_all19=len(raw)==0);return selected

def cal_spec(arm):
    s=dict(BASE_SPEC)
    if arm=='CurrentCLS':s.update(id=arm,pool='cls')
    elif arm=='MeanTwoPassFocal':s.update(id=arm)
    return s

def nested_oof(species,j,offset,arm,X,y,A,parts):
    qA=np.full(len(y),np.nan);count=np.zeros(len(y),int)
    for k,(D,E) in enumerate(parts):
        path=HERE/'02_shared'/species.replace(' ','_')/'preprocessing'/f'j{j}_cv{k}.npz';key=old.fingerprint(X[D],y[D],metadata=dict(seed=142+j,code=digest(__file__)))
        if path.exists():
            with np.load(path) as z:
                assert str(z['key'])==key;sc=StandardScaler();sc.mean_=z['mean'];sc.scale_=z['scale'];sc.var_=z['var'];sc.n_features_in_=19;sc.n_samples_seen_=len(D);mask=z['selected'].copy()
        else:
            sc=StandardScaler().fit(X[D]);mask=old.ex.select_features(sc.transform(X[D]).astype(np.float32),y[D],142+j);old.save_npz(path,key=key,mean=sc.mean_,scale=sc.scale_,var=sc.var_,selected=mask)
        prep=dict(scaler=sc,scaled=sc.transform(X[D]).astype(np.float32),selected=mask)
        if arm=='NoL1RDrop':mask=np.arange(19)
        q,origin,seconds=cached_nn(species,f'calcv{k}',j,offset,X[D],y[D],X[E],prep,mask,cal_spec(arm),variant='NoTransformer' if arm=='NoTrRDrop' else 'Full',legacy=False)
        qA[E]=q;count[E]+=1;print('NESTED_FIT_COMPLETE',species,j,offset,arm,k,origin,round(seconds,2),flush=True)
    assert np.all(count[A]==1) and np.all(count[np.setdiff1d(np.arange(len(y)),A)]==0) and np.isfinite(qA[A]).all()
    return qA[A]
