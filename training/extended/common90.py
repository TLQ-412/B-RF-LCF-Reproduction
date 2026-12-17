from pathlib import Path
import os,sys,json,time
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import common89 as previous
ROOT=Path(os.environ['BR_RUN'])
HERE=ROOT/'nested'
OLD=ROOT/'forest'

np,pd=previous.np,previous.pd
base=previous.base;CORE=previous.CORE;MAIN=previous.MAIN;ex=previous.ex
atomic,digest=previous.atomic,previous.digest
complete,commit=previous.complete,previous.commit
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score,roc_auc_score
from statsmodels.stats.multitest import multipletests
class Paused(Exception):pass
def check_pause():
    if (HERE/'PAUSE.flag').exists():raise Paused()
def folder(job):return HERE/'01_tasks'/job['id']
CANDIDATES=['Identity']+['Intercept:'+str(w) for w in [.25,.5,1.]]+[f'{kind}:{lam}' for kind in ['Logit','Beta'] for lam in [.001,.01,.1]]
STRATEGIES=['NestedProper','NestedGuard']
def fit(p,y,name):
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7);y=np.asarray(y,float)
    if name=='Identity':return dict(kind='Identity')
    kind,value=name.split(':');value=float(value)
    if kind=='Intercept':
        a,_=previous.fit_calibration(p,y.astype(int),'InterceptOnly')
        return dict(kind='Logit',theta=[a*value,1.])
    if kind=='Logit':
        X=np.column_stack([np.ones(len(p)),previous.logit(p)]);origin=np.array([0.,1.]);bounds=[(-30,30),(.001,20)]
    else:
        X=np.column_stack([np.ones(len(p)),np.log(p),-np.log1p(-p)]);origin=np.array([0.,1.,1.]);bounds=[(-30,30),(.001,20),(.001,20)]
    def objective(t):
        z=X@t;delta=t-origin
        return float(np.mean(np.logaddexp(0,z)-y*z)+value*np.sum(delta**2)),X.T@(expit(z)-y)/len(y)+2*value*delta
    result=minimize(objective,origin,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=300,ftol=1e-11,gtol=1e-7))
    if not result.success:raise RuntimeError((name,result.message))
    return dict(kind=kind,theta=result.x.tolist())
def apply(p,pars):
    if pars['kind']=='Identity':return np.asarray(p,float).copy()
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7);t=pars['theta']
    z=t[0]+t[1]*previous.logit(p) if pars['kind']=='Logit' else t[0]+t[1]*np.log(p)-t[2]*np.log1p(-p)
    return expit(z)
def losses(y,p):
    p=np.clip(p,1e-7,1-1e-7);return -(y*np.log(p)+(1-y)*np.log1p(-p))
def select(p,y,groups):
    try:splits=ex.valid_inner_splits(np.zeros((len(y),1)),y,groups,3,142,False)
    except ValueError:return {s:'Identity' for s in STRATEGIES},dict(reason='INNER_INFEASIBLE')
    q={c:np.full(len(y),np.nan) for c in CANDIDATES}
    for A,V in splits:
        check_pause();assert not set(groups[A])&set(groups[V])
        if min(y[A].sum(),(y[A]==0).sum())<3:return {s:'Identity' for s in STRATEGIES},dict(reason='INNER_MINORITY_INSUFFICIENT')
        for c in CANDIDATES:q[c][V]=apply(p[V],fit(p[A],y[A],c))
    assert all(np.isfinite(v).all() for v in q.values())
    stats={}
    for c,v in q.items():
        block=pd.DataFrame(dict(g=groups,loss=losses(y,v))).groupby('g').loss.mean()
        stats[c]=dict(LL=float(block.mean()),AP=float(average_precision_score(y,v)),ROC=float(roc_auc_score(y,v)))
    def choose(names):return min(names,key=lambda c:stats[c]['LL'])
    ref=stats['Identity'];eligible=[c for c in CANDIDATES if stats[c]['AP']>=ref['AP']-.01 and stats[c]['ROC']>=ref['ROC']-.01 and stats[c]['LL']<=ref['LL']+1e-12]
    return dict(NestedProper=choose(CANDIDATES),NestedGuard=choose(eligible)),dict(inner_scores=stats,guard_eligible=eligible)
