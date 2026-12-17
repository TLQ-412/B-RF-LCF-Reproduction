from pathlib import Path
import os,sys,json,time,gc,copy
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'67_scheduler_stall_diagnostics'))
from exp67_io_runtime import install
install()
sys.path.insert(0,str(ROOT/'61_EMA_joint_ablation'))
import exp61_common as prior
np,pd,torch=prior.np,prior.pd,prior.torch
old,core,digest,atomic_json=prior.old,prior.core,prior.digest,prior.atomic_json
from scipy.cluster.hierarchy import linkage,leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss
VARIANTS=['Full','NoL1','NoConv','NoTransformer','BCE'];BASELINES=prior.BASELINES
REFERENCES=['Joint56 | Full','Joint61 | EMA Full'];PRIMARY,EXTRA=prior.PRIMARY,prior.EXTRA;METRICS=PRIMARY+EXTRA;OFFSETS=prior.OFFSETS
def name(v):return 'NestedCorrOrder72 | '+v
MAIN=name('Full');MODELS=[name(v) for v in VARIANTS]+REFERENCES+BASELINES
_PROTOCOL=None;_LEGACY=None
class Paused(Exception):pass
class BudgetExpired(Exception):pass
def protocol():
    global _PROTOCOL
    if _PROTOCOL is None:_PROTOCOL=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in _PROTOCOL['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in _PROTOCOL['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    return _PROTOCOL
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed case/NN outputs retained')
    if time.time()>protocol()['deadline']:raise BudgetExpired('Configured18hour wallclock budget reached; no complete-result claim for partial data')
def folder_for(species,fold):return HERE/'01_cases'/species.replace(' ','_')/f'fold{fold:02d}'
def complete(folder):return prior.complete(folder)
def verify_case(species,fold):
    for n,h in protocol()['case_sources'][species+'|'+str(fold)].items():assert digest(ROOT/n)==h,n
def legacy_manifest():
    global _LEGACY
    if _LEGACY is None:
        assert digest(HERE/'LEGACY_NN_MANIFEST.json')==protocol()['legacy_manifest_sha256']
        _LEGACY=json.loads((HERE/'LEGACY_NN_MANIFEST.json').read_text(encoding='utf-8'))
    return _LEGACY

def correlation_order(X_fit):
    """Only actual fit features. No y, validation rows or test inputs accepted."""
    assert X_fit.ndim==2 and X_fit.shape[1]==19 and np.isfinite(X_fit).all()
    with np.errstate(divide='ignore',invalid='ignore'):r=np.corrcoef(np.asarray(X_fit,dtype=np.float64),rowvar=False)
    r=np.nan_to_num(r,nan=0.,posinf=0.,neginf=0.);r=np.clip((r+r.T)/2,-1,1);np.fill_diagonal(r,1.)
    distance=np.clip(1-np.abs(r),0,1);np.fill_diagonal(distance,0.)
    tree=linkage(squareform(distance,checks=True),method='average',optimal_ordering=True);order=leaves_list(tree).astype(np.int64)
    if tuple(order[::-1])<tuple(order):order=order[::-1].copy()
    assert set(order)==set(range(19));return order
def ordered_mask(selected,order):
    chosen=set(np.asarray(selected,dtype=int).tolist());result=np.array([int(i) for i in order if int(i) in chosen],dtype=np.int64)
    assert set(result)==chosen;return result
def gate(natural,correlated,y,inner):
    """Train OOF only, identical rule/budget for Full and all ablations."""
    assert set(np.unique(inner))=={0,1}
    def score(p):return dict(AP=float(average_precision_score(y,p)),ROC=float(roc_auc_score(y,p)),LogLoss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])))
    a,b=score(natural),score(correlated);fold_delta=[]
    for j in [0,1]:
        take=inner==j;fold_delta.append(float(average_precision_score(y[take],correlated[take])-average_precision_score(y[take],natural[take])))
    accepted=b['AP']>=a['AP']+.001 and min(fold_delta)>=-1e-12 and b['ROC']>=a['ROC']-.001 and b['LogLoss']<=a['LogLoss']+.0002
    return dict(choice='Correlation' if accepted else 'Natural',natural=a,correlation=b,inner_AP_deltas=fold_delta,gate_passed=bool(accepted))

def load_training(species,fold):
    """Load features and outertrain labels; never loads outer-test labels/predictions."""
    safe=species.replace(' ','_');inputs=ROOT/'14_tuned_spatial_extension/00_inputs';data=pd.read_parquet(inputs/(safe+'.parquet'),columns=old.ex.BIO_COLS+['Stable_Sample_ID'])
    X=data[old.ex.BIO_COLS].to_numpy(np.float32)
    with np.load(inputs/'splits/origin_0_0'/safe/f'fold{fold:02d}.npz') as zz:z={k:zz[k].copy() for k in zz.files}
    train=pd.read_parquet(prior.HERE/'01_cases'/safe/f'fold{fold:02d}/training_oof.parquet')
    assert np.array_equal(train.Stable_Sample_ID,data.iloc[z['train']].Stable_Sample_ID)
    y=np.zeros(len(X),dtype=np.int64);y[z['train']]=train.Observed.to_numpy(np.int64)
    phases=[];preps={};orders={};random=np.random.default_rng(7242).permutation(19)
    for j in [0,1,2]:
        phase=f'inner{j}' if j<2 else 'final';A=z['train'][z[f'inner{j}_fit']] if j<2 else z['train'];V=z['train'][z[f'inner{j}_val']] if j<2 else z['test'];seed=142+100*fold+j if j<2 else 142+fold
        assert not set(A)&set(z['test']) and (j==2 or not set(V)&set(z['test']))
        assert j==2 or not set(z['groups'][A])&set(z['groups'][V])
        path=ROOT/'17_R1_initialization_ablation/01_cases'/safe/f'fold{fold:02d}/preprocessing'/(phase+'.npz')
        prep=prior.prev.prev.base.prep_features(X[A],y[A],seed,path);preps[phase]=prep;orders[phase]=dict(Correlation=correlation_order(X[A]),RandomControl=random.copy());phases.append((phase,A,V,seed))
    assert not set(z['train'])&set(z['test'])
    return data,X,y,z,train,phases,preps,orders

build_model=prior.build_model
def fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots,epochs=60):
    with torch.jit.optimized_execution(False):
        pause_check();torch.set_num_threads(1);start=time.perf_counter();model=build_model(mask,variant,seed,offset,knots);shadow=prior.ParameterEMA(model);runner=torch.jit.script(model)
        alpha=float((y==0).mean());gamma=prior.gamma_for(variant);params=tuple(model.parameters());opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        loader,_=prior.prepared(prep,y,guide,seed,60,alpha,True);values=[];epoch_sizes=[]
        for epoch in range(epochs):
            pause_check();model.train();runner.train();sizes=[]
            for bx,by,half_rf,weights,positive in loader.batches(epoch):
                opt.zero_grad();logit=runner(bx);bce=torch.nn.functional.binary_cross_entropy_with_logits(logit,by,reduction='none')
                if gamma==0:loss=(weights*bce).mean()
                else:q=torch.sigmoid(logit);pt=torch.where(positive,q,1-q);loss=(weights*(1-pt).pow(gamma)*bce).mean()
                loss=loss+.1*((half_rf.detach()+.5*prior.prev.prev.training.torch_link(torch.sigmoid(logit),alpha,gamma)-by)**2).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();shadow.update();values.append(loss.detach());sizes.append(len(by))
            epoch_sizes.append(sizes);sch.step()
        model.eval();runner.eval();shadow.model.eval();shadow.check_buffers(model);xx=torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE)
        with torch.no_grad():qe=torch.sigmoid(shadow.model(xx)).cpu().numpy();ql=torch.sigmoid(model(xx)).cpu().numpy()
        flat=torch.stack(values).cpu().tolist();losses=[];pos=0
        for sizes in epoch_sizes:part=flat[pos:pos+len(sizes)];pos+=len(sizes);losses.append(sum(v*n for v,n in zip(part,sizes))/sum(sizes))
        assert np.isfinite(qe).all() and np.isfinite(ql).all();return qe,ql,np.asarray(losses),time.perf_counter()-start,sum(p.numel() for p in params if p.requires_grad),shadow.updates
def legacy_nn(species,fold,phase,X,y,V,mask,variant,seed,offset,guide,knots):
    path=prior.checkpoint_path(species,fold,phase,variant,offset);assert path.exists();assert digest(path)==legacy_manifest()[str(path.relative_to(ROOT))]
    key=prior.cache_key(X,y,V,mask,variant,seed,offset,guide,knots)
    with np.load(path) as z:assert str(z['key'])==key and np.array_equal(z['selected'],mask);return z['q_ema'].copy(),path
def cache_key(X,y,V,mask,variant,seed,offset,guide,knots,kind):return old.fingerprint(X,y,V,mask,guide,knots,metadata=dict(kind=kind,variant=variant,seed=seed,offset=offset,epochs=60,EMA=.99,code=digest(__file__)))
def cached_nn(species,fold,phase,X,y,V,prep,mask,variant,seed,offset,guide,knots,kind):
    natural=np.arange(19) if variant=='NoL1' else prep['selected']
    if kind=='Natural' or np.array_equal(mask,natural):
        q,source=legacy_nn(species,fold,phase,X,y,V,natural,variant,seed,offset,guide,knots);return q,'LEGACY61_EXACT',0.,source
    path=HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'/kind/variant/f'offset{offset}'/(phase+'.npz');key=cache_key(X,y,V,mask,variant,seed,offset,guide,knots,kind)
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key and np.array_equal(z['selected'],mask);return z['q_ema'].copy(),'REUSE72',0.,path
    source=path.parent.parent.parent/'Full'/path.parent.name/path.name;equivalent=None
    if variant=='NoL1' and len(mask)==19 and source.exists():
        with np.load(source) as z:
            if np.array_equal(z['selected'],mask):
                assert str(z['key'])==cache_key(X,y,V,mask,'Full',seed,offset,guide,knots,kind);equivalent=(z['q_ema'].copy(),z['q_endpoint'].copy(),z['losses'].copy(),int(z['parameters']),int(z['ema_updates']))
    if equivalent is None:qe,ql,losses,seconds,parameters,updates=fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots);origin='NEW_FIT'
    else:qe,ql,losses,parameters,updates=equivalent;seconds=0.;origin='REUSE72_EQUIVALENT_FULL19'
    old.save_npz(path,key=key,q_ema=qe,q_endpoint=ql,losses=losses,selected=mask,parameters=parameters,seconds=seconds,ema_updates=updates,gamma=prior.gamma_for(variant),alpha=float((y==0).mean()))
    if equivalent is not None:atomic_json(dict(source=str(source.relative_to(ROOT)),source_sha256=digest(source),target_sha256=digest(path)),path.with_suffix('.equivalent.json'))
    print('FIT72',species,fold,phase,kind,variant,offset,origin,round(seconds,2),flush=True);return qe,origin,seconds,path
