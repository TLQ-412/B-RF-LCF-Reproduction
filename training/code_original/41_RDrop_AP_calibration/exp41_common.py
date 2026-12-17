from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'40_regularization_adaptive'))
import exp40_common as prior
core=prior.core;old=prior.old;torch=prior.torch;np=prior.np;pd=prior.pd
atomic_json=prior.atomic_json;digest=prior.digest;StandardScaler=prior.StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss
from scipy.optimize import minimize
from scipy.special import expit
OFFSETS=[0,1000,2000]
RAW_ARMS=['CurrentCLS','MeanRDrop','MeanTwoPassFocal','NoTrRDrop']
CAL_ARMS=RAW_ARMS+['NoL1RDrop']

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Saved NN/preparation/calibrator checkpoints retained; unfinished fit restarts')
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
def complete(folder):return prior.complete(folder)
def train_arm(arm):return 'MeanRDrop' if arm=='NoL1RDrop' else arm
def signature(arm):return prior.signature(train_arm(arm))
def split_path(species,j):return HERE/'00_inputs/splits'/species.replace(' ','_')/f'j{j}.npz'

def cached_nn(species,context,j,offset,X,y,V,prep,mask,arm,legacy=True):
    pause_check();sig=signature(arm)
    key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,train_code=digest(ROOT/'40_regularization_adaptive/exp40_common.py'),code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/context/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q=None;losses=np.array([]);seconds=0.;origin=None
    if legacy:
        ref=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(ROOT/'40_regularization_adaptive/exp40_common.py')))
        source=ROOT/'40_regularization_adaptive/02_shared'/species.replace(' ','_')/'nn'/f'inner{j}_offset{offset}'/(ref+'.npz')
        if source.exists():
            with np.load(source) as z:assert str(z['key'])==ref;q=z['q'].copy()
            origin='REUSE40'
        else:q,origin=prior.legacy_fit(species,j,offset,X,y,V,mask,sig)
    if q is None:q,losses,seconds=prior.fit_predict(X,y,V,prep,mask,train_arm(arm),142+j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all()
    old.save_npz(path,key=key,q=q,selected=mask,signature=json.dumps(sig,sort_keys=True),seconds=seconds,origin=origin,losses=losses)
    return q,origin,seconds

def nested_prep(species,j,k,X,y,D):
    path=HERE/'02_shared'/species.replace(' ','_')/'preprocessing'/f'j{j}_cv{k}.npz'
    key=old.fingerprint(X[D],y[D],metadata=dict(seed=142+j,code=digest(__file__)))
    if path.exists():
        with np.load(path) as z:
            assert str(z['key'])==key;values={n:z[n].copy() for n in z.files}
        scaler=StandardScaler();scaler.mean_=values['mean'];scaler.scale_=values['scale'];scaler.var_=values['var'];scaler.n_features_in_=19;scaler.n_samples_seen_=len(D)
        selected=values['selected']
    else:
        pause_check();scaler=StandardScaler().fit(X[D]);selected=old.ex.select_features(scaler.transform(X[D]).astype(np.float32),y[D],142+j)
        old.save_npz(path,key=key,mean=scaler.mean_,scale=scaler.scale_,var=scaler.var_,selected=selected)
    return dict(scaler=scaler,scaled=scaler.transform(X[D]).astype(np.float32),selected=selected)

def fit_calibrator(q,y):
    q=np.asarray(q,float);y=np.asarray(y,float);assert np.isfinite(q).all() and set(np.unique(y))=={0.,1.}
    z=np.log(np.clip(q,1e-6,1-1e-6)/np.clip(1-q,1e-6,1-1e-6));mu=float(z.mean());sd=float(z.std(ddof=0));sd=sd if sd>1e-8 else 1.;x=(z-mu)/sd;n=len(y)
    def objective(theta):
        a,b=theta;s=a*x+b;r=expit(s)-y
        value=float(np.mean(np.logaddexp(0,s)-y*s)+a*a/(2*n))
        grad=np.array([np.mean(r*x)+a/n,np.mean(r)])
        return value,grad
    prevalence=float(y.mean());initial=np.array([1.,np.log(prevalence/(1-prevalence))])
    result=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=[(0.,None),(None,None)],options=dict(maxiter=1000,ftol=1e-12,gtol=1e-8))
    assert result.success,'Calibration optimizer failed: '+str(result.message)
    assert np.isfinite(result.x).all() and result.x[0]>=0
    return dict(a=float(result.x[0]),b=float(result.x[1]),mean=mu,scale=sd,N=n,Positives=int(y.sum()),Objective_Fit=float(result.fun),Iterations=int(result.nit),Slope_Boundary=bool(result.x[0]<=1e-10))

def apply_calibrator(q,c):
    q=np.asarray(q,float);z=np.log(np.clip(q,1e-6,1-1e-6)/np.clip(1-q,1e-6,1-1e-6))
    return expit(c['a']*(z-c['mean'])/c['scale']+c['b'])

def crossfit_calibrator(species,j,offset,arm,train,X,y,A,parts):
    oof=np.full(len(y),np.nan);counts=np.zeros(len(y),int)
    for k,(D,E) in enumerate(parts):
        pause_check();assert set(D)|set(E)==set(A) and not set(D)&set(E)
        prep=nested_prep(species,j,k,X,y,D);mask=np.arange(19) if arm=='NoL1RDrop' else prep['selected']
        q,origin,seconds=cached_nn(species,f'calcv{k}',j,offset,X[D],y[D],X[E],prep,mask,arm,legacy=False)
        oof[E]=q;counts[E]+=1
        print('NESTED_FIT_COMPLETE',species,j,offset,arm,k,origin,round(seconds,2),flush=True)
    assert np.all(counts[A]==1) and np.isfinite(oof[A]).all() and np.all(counts[np.setdiff1d(np.arange(len(y)),A)]==0)
    qA=oof[A];key=old.fingerprint(qA,y[A],metadata=dict(C=1.,clip=1e-6,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'calibrators'/f'j{j}_offset{offset}'/(key+'.json')
    if path.exists():
        entry=json.loads(path.read_text(encoding='utf-8'));assert entry['key']==key;c=entry['parameters']
    else:
        pause_check();c=fit_calibrator(qA,y[A]);atomic_json(dict(key=key,parameters=c),path)
    return c,qA

def metric_scores(y,p):
    return dict(AP=float(average_precision_score(y,p)),ROC=float(roc_auc_score(y,p)),Brier=float(brier_score_loss(y,p)),Logloss=float(log_loss(y,np.clip(p,1e-7,1-1e-7))))
