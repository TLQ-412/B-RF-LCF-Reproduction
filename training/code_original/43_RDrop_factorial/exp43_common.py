from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'42_RDrop_refinement'))
import exp42_common as previous
prior=previous.prior;core=previous.core;old=previous.old;torch=previous.torch;np=previous.np;pd=previous.pd
atomic_json=previous.atomic_json;digest=previous.digest;StandardScaler=previous.StandardScaler
from sklearn.linear_model import LogisticRegressionCV
OFFSETS=[0,1000,2000];WEIGHTS=[.25,.5]
SPECS=[dict(id=f'{label}_{pool.upper()}_K{suffix}',selector=selector,pool=pool,kl=kl) for selector,label in [('original','Balanced'),('unweighted','Unweighted')] for pool in ['mean','cls'] for kl,suffix in [(1.,'1'),(.25,'025')]]
BASE_SPEC=SPECS[0];PRODUCTION=dict(id='CurrentCLS',selector='original',pool='cls',kl=0.)

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits retained; unfinished fit restarts')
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
def recipe(spec,variant='Full'):
    attention=variant!='NoTransformer';pool='mean' if variant=='AttentionMean' or not attention else spec['pool']
    return dict(pool=pool,attention=attention,n_forward=1 if spec['id']=='CurrentCLS' else 2,KLcoef=float(spec['kl']))
def build_model(mask,spec,variant,seed,offset):
    sig=recipe(spec,variant)
    def construct():return core.embeddings.FeatureSlopeConformer(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=True,use_transformer=sig['attention'],feature_slopes=True,mean_readout=sig['pool']=='mean').to(core.DEVICE)
    old.ex.seed_everything(seed);ref=construct()
    if offset==0:return ref
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del ref;return model
def kl_value(a,b):return (.5*(torch.sigmoid(a)-torch.sigmoid(b))*(a-b)).mean()
def fit_predict(X,y,V,prep,mask,spec,variant,j,offset):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(spec,variant);model=build_model(mask,spec,variant,142+j,offset);alpha=float((y==0).mean());loss_fn=old.ex.BinaryFocalLoss(alpha,2.)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=prior.prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(142+j),device=core.DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();pending=[];sizes=[]
        for bx,by in loader:
            opt.zero_grad();a=model(bx);loss=loss_fn(a,by)
            if sig['n_forward']==2:
                b=model(bx);loss=.5*(loss+loss_fn(b,by))
                loss=loss+sig['KLcoef']*2*alpha*(1-alpha)*kl_value(a,b)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();pending.append(loss.detach());sizes.append(len(by))
        losses.append(sum(v*n for v,n in zip(torch.stack(pending).cpu().tolist(),sizes))/sum(sizes));sch.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert np.isfinite(q).all();del model;gc.collect();return q,np.array(losses),time.perf_counter()-start
def legacy_profile(spec,variant):
    sig=recipe(spec,variant)
    if sig['n_forward']==1:return 'CurrentCLS' if sig['pool']=='cls' and sig['attention'] and sig['KLcoef']==0 else None
    if sig['pool']!='mean' or sig['KLcoef']!=1.:return None
    return 'MeanRDrop' if sig['attention'] else 'NoTrRDrop'
def legacy_nn(species,j,offset,X,y,V,mask,spec,variant):
    profile=legacy_profile(spec,variant)
    if profile is None:return None,None
    safe=species.replace(' ','_');sig=prior.signature(profile)
    key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(ROOT/'40_regularization_adaptive/exp40_common.py')))
    paths=[(ROOT/'40_regularization_adaptive/02_shared'/safe/'nn'/f'inner{j}_offset{offset}'/(key+'.npz'),key,'REUSE40')]
    key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,train_code=digest(ROOT/'40_regularization_adaptive/exp40_common.py'),code=digest(ROOT/'41_RDrop_AP_calibration/exp41_common.py')))
    paths.append((ROOT/'41_RDrop_AP_calibration/02_shared'/safe/'nn'/'final'/f'j{j}_offset{offset}'/(key+'.npz'),key,'REUSE41'))
    s42=dict(id='CurrentCLS' if profile=='CurrentCLS' else 'BaseRDrop',pool='cls' if profile=='CurrentCLS' else 'mean',balanced=False,ramp=False,selector='original')
    sig42=previous.recipe(s42,'Full' if recipe(spec,variant)['attention'] else 'NoTransformer')
    key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig42,seed=142+j,offset=offset,code=digest(ROOT/'42_RDrop_refinement/exp42_common.py')))
    paths.append((ROOT/'42_RDrop_refinement/02_shared'/safe/'nn'/'final'/f'j{j}_offset{offset}'/(key+'.npz'),key,'REUSE42'))
    for path,key,origin in paths:
        if path.exists():
            with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),origin
    q,origin=prior.legacy_fit(species,j,offset,X,y,V,mask,sig)
    return q,origin
def cached_nn(species,j,offset,X,y,V,prep,mask,spec,variant='Full'):
    pause_check();sig=recipe(spec,variant);key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q,origin=legacy_nn(species,j,offset,X,y,V,mask,spec,variant);losses=np.array([]);seconds=0.
    if q is None:q,losses,seconds=fit_predict(X,y,V,prep,mask,spec,variant,j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,mask=mask,signature=json.dumps(sig,sort_keys=True),origin=origin,seconds=seconds,losses=losses)
    return q,origin,seconds
def unweighted_mask(species,j,X,y,prep):
    path=HERE/'02_shared'/species.replace(' ','_')/'selectors'/f'j{j}.npz';key=old.fingerprint(X,y,metadata=dict(seed=142+j,code=digest(__file__)))
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['selected'].copy()
    source=ROOT/'42_RDrop_refinement/02_shared'/species.replace(' ','_')/'selectors'/f'j{j}.npz'
    if source.exists():
        ref=old.fingerprint(X,y,metadata=dict(seed=142+j,code=digest(ROOT/'42_RDrop_refinement/exp42_common.py')))
        with np.load(source) as z:
            assert str(z['key'])==ref;values={n:z[n].copy() for n in z.files if n!='key'}
        old.save_npz(path,key=key,**values);return values['selected']
    pause_check();minor=int(np.bincount(y.astype(int),minlength=2).min());assert minor>=2
    m=LogisticRegressionCV(Cs=10,cv=min(3,minor),penalty='l1',solver='liblinear',class_weight=None,scoring='average_precision',max_iter=3000,random_state=142+j).fit(prep['scaled'],y)
    raw=np.flatnonzero(m.coef_.ravel()!=0);selected=raw if len(raw) else np.arange(19)
    old.save_npz(path,key=key,selected=selected,coefficients=m.coef_.ravel(),chosen_C=m.C_,fallback_all19=len(raw)==0);return selected
