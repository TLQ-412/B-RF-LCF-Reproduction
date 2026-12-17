from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'43_RDrop_factorial'))
import exp43_common as previous
prior=previous.prior;core=previous.core;old=previous.old;torch=previous.torch;np=previous.np;pd=previous.pd
atomic_json=previous.atomic_json;digest=previous.digest;StandardScaler=previous.StandardScaler
from sklearn.linear_model import LogisticRegressionCV
metric_scores=previous.previous.previous.metric_scores
OFFSETS=[0,1000,2000]
SPECS=[dict(id=f'{label}_G{gamma}',selector=selector,gamma=float(gamma)) for selector,label in [('original','Balanced'),('unweighted','Unweighted')] for gamma in [1,2,3]]
BASE_SPEC=next(s for s in SPECS if s['selector']=='original' and s['gamma']==2.)
VARIANTS=['NoL1','NoConv','NoTransformer','BCE','AttentionMean']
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
    return dict(pool='mean' if variant in ['NoTransformer','AttentionMean'] else 'cls',attention=variant!='NoTransformer',conv=variant!='NoConv',n_forward=1,gamma=0. if variant=='BCE' else float(spec['gamma']))
def build_model(mask,spec,variant,seed,offset):
    sig=recipe(spec,variant)
    def construct():return core.embeddings.FeatureSlopeConformer(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=sig['conv'],use_transformer=sig['attention'],feature_slopes=True,mean_readout=sig['pool']=='mean').to(core.DEVICE)
    old.ex.seed_everything(seed);ref=construct()
    if offset==0:return ref
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del ref;return model
def fit_predict(X,y,V,prep,mask,spec,variant,j,offset):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(spec,variant);model=build_model(mask,spec,variant,142+j,offset);alpha=float((y==0).mean());loss_fn=old.ex.BinaryFocalLoss(alpha,sig['gamma'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=prior.prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(142+j),device=core.DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();pending=[];sizes=[]
        for bx,by in loader:
            opt.zero_grad();loss=loss_fn(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();pending.append(loss.detach());sizes.append(len(by))
        losses.append(sum(v*n for v,n in zip(torch.stack(pending).cpu().tolist(),sizes))/sum(sizes));sch.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert np.isfinite(q).all();del model;gc.collect();return q,np.array(losses),time.perf_counter()-start
def legacy_nn(species,j,offset,X,y,V,mask,spec,variant):
    sig=recipe(spec,variant)
    # Old pure-Focal caches cover gamma2, plus actual gamma0 BCE; never RDrop.
    if sig['gamma'] not in [0.,2.]:return None,None
    if sig['gamma']==2. and sig['conv']:
        profile='NoTransformerMean' if not sig['attention'] else 'MeanReference' if sig['pool']=='mean' else 'CurrentCLS'
        if profile=='CurrentCLS':
            q,origin=previous.legacy_nn(species,j,offset,X,y,V,mask,previous.PRODUCTION,'Full')
            if q is not None:return q,origin
        q,origin=prior.legacy_fit(species,j,offset,X,y,V,mask,prior.signature(profile))
        if q is not None:return q,origin
    name='Weighted BCE gamma0' if sig['gamma']==0. else 'No local convolution' if not sig['conv'] else 'No Transformer' if not sig['attention'] else 'Full'
    if sig['pool']=='mean' and sig['attention']:return None,None
    return prior.prior.previous.archived_fit(species,j,offset,X,y,V,mask,'cls',name)
def cached_nn(species,j,offset,X,y,V,prep,mask,spec,variant='Full'):
    pause_check();sig=recipe(spec,variant);key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q,origin=legacy_nn(species,j,offset,X,y,V,mask,spec,variant);losses=np.array([]);seconds=0.
    if q is None:q,losses,seconds=fit_predict(X,y,V,prep,mask,spec,variant,j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,mask=mask,signature=json.dumps(sig,sort_keys=True),origin=origin,seconds=seconds,losses=losses);return q,origin,seconds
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
