from pathlib import Path
import os,sys,json,time,gc
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import common85 as base
ROOT=Path(os.environ['BR_RUN'])
HERE=ROOT/'forest'
OLD=ROOT/'forest'

import jobs85 as oldjobs
np,pd,torch=base.np,base.pd,base.torch
digest,atomic,ex=base.digest,base.atomic,base.ex
prior=base.prior
CORE,MAIN,METRICS=base.CORE,base.MAIN,base.METRICS
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
class Paused(Exception):pass
def check_pause():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed individual model fits and predictions retained')
# Scoped to each89 Python process; historical source files remain immutable.
base.check_pause=check_pause;oldjobs.check_pause=check_pause
def folder(job):return HERE/'01_tasks'/job['id']
complete=base.complete;commit=base.commit
def logit(p):
    p=np.clip(np.asarray(p,float),1e-7,1-1e-7);return np.log(p)-np.log1p(-p)
def fit_calibration(p,y,method):
    y=np.asarray(y,int);z=logit(p)
    if method=='Identity':return 0.,1.
    if method=='InterceptOnly':
        a=brentq(lambda a:float(expit(a+z).mean()-y.mean()),-80,80);return float(a),1.
    if method=='MonoLogit':
        from brflcf.calibration_context import _fit_monotone_calibrator
        a,b,_=_fit_monotone_calibrator(z,y,1.);return a,b
    raise ValueError(method)
def apply_calibration(p,pars):
    if pars[0]==0. and pars[1]==1.:return np.asarray(p,float).copy()
    return expit(pars[0]+pars[1]*logit(p))
def choose_nested(p,y,groups):
    methods=['Identity','InterceptOnly','MonoLogit']
    try:inner=ex.valid_inner_splits(np.zeros((len(y),1)),y,groups,3,142,False)
    except ValueError:return 'Identity',dict(reason='INNER_SPATIAL_INFEASIBLE_IDENTITY_FALLBACK')
    scores={m:[] for m in methods}
    for A,V in inner:
        if min(int(y[A].sum()),int((y[A]==0).sum()))<3:return 'Identity',dict(reason='INNER_CLASS_COUNTS_INSUFFICIENT_IDENTITY_FALLBACK')
        assert not set(groups[A])&set(groups[V])
        for m in methods:
            q=apply_calibration(p[V],fit_calibration(p[A],y[A],m))
            losses=-(y[V]*np.log(np.clip(q,1e-7,1-1e-7))+(1-y[V])*np.log1p(-np.clip(q,1e-7,1-1e-7)))
            scores[m].extend(pd.DataFrame(dict(g=groups[V],loss=losses)).groupby('g').loss.mean().tolist())
    means={m:float(np.mean(v)) for m,v in scores.items()};best=min(means.values())
    choice=next(m for m in methods if means[m]<=best+1e-12)
    return choice,dict(mean_inner_block_logloss=means,tie_order=methods)
def probability_metrics(y,p):
    result=base.metrics(y,p)
    result['TSS']=np.nan;result['F1']=np.nan
    result['ECE']=float(base.equal_count_calibration_curve(y,p,10)[0]);return result
def block_difference(y,cal,raw,groups):
    """Conditional uncertainty for fixed crossfit predictions, not refitting all calibrators."""
    raw=np.clip(raw,1e-7,1-1e-7);cal=np.clip(cal,1e-7,1-1e-7)
    losses={'Brier_Score':(cal-y)**2-(raw-y)**2,
        'Log_Loss':-(y*np.log(cal)+(1-y)*np.log1p(-cal))+(y*np.log(raw)+(1-y)*np.log1p(-raw))}
    rows=[]
    for m,d in losses.items():
        g=pd.DataFrame(dict(group=groups,d=d)).groupby('group').agg(total=('d','sum'),n=('d','size'));G=len(g)
        rng=np.random.default_rng(142);index=rng.integers(0,G,(5000,G));boot=g.total.to_numpy()[index].sum(axis=1)/g.n.to_numpy()[index].sum(axis=1)
        lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(Metric=m,N_Blocks=G,Mean_Difference=float(d.mean()),CI95_Low=float(lo),CI95_High=float(hi),Uncertainty='100kmblockbootstrap conditionalonfixedcrossfitpredictions;notfullrefituncertainty'))
    return rows
