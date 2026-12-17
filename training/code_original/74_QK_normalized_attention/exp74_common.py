from pathlib import Path
import os,sys,json,time,math,gc
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'72_Nested_correlation_order'))
import exp72_common as base
np,pd,torch=base.np,base.pd,base.torch
prior,old,core,digest,atomic_json=base.prior,base.old,base.core,base.digest,base.atomic_json
VARIANTS=base.VARIANTS;BASELINES=base.BASELINES;OFFSETS=base.OFFSETS;PRIMARY,EXTRA=base.PRIMARY,base.EXTRA;METRICS=PRIMARY+EXTRA
REFERENCES=['Joint56 | Full','Joint61 | EMA Full','NestedCorrOrder72 | Full']
def name(v):return 'QKNorm74 | '+v
MAIN=name('Full');MODELS=[name(v) for v in VARIANTS]+REFERENCES+BASELINES
_PROTOCOL=None
class Paused(Exception):pass
class BudgetExpired(Exception):pass

def protocol():
    global _PROTOCOL
    if _PROTOCOL is None:_PROTOCOL=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in _PROTOCOL['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in _PROTOCOL['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    return _PROTOCOL
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed fit caches retained; unfinished fit restarts')
    p=_PROTOCOL if _PROTOCOL is not None else protocol()
    if time.time()>p['deadline']:raise BudgetExpired('Fixed16hour wallclock budget expired; partial outputs retained')
def folder_for(species,fold):return HERE/'01_cases'/species.replace(' ','_')/f'fold{fold:02d}'
def complete(folder):return base.complete(folder)
def verify_case(species,fold):
    for n,h in protocol()['case_sources'][species+'|'+str(fold)].items():assert digest(ROOT/n)==h,n
load_training=base.load_training

class QKEncoder(torch.nn.Module):
    """Original pre-norm encoder block; only replace QK dot-product normalization/scale."""
    def __init__(self,layer):
        super().__init__();self.layer=layer;self.heads=2;self.width=16
        self.temperature_raw=torch.nn.Parameter(torch.full((2,),math.log(math.expm1(4.)),device=layer.norm1.weight.device))
    def forward(self,x):
        z=self.layer.norm1(x);b,n,d=z.shape
        qkv=torch.nn.functional.linear(z,self.layer.self_attn.in_proj_weight,self.layer.self_attn.in_proj_bias)
        q,k,v=qkv.chunk(3,dim=-1)
        q=q.reshape(b,n,self.heads,self.width).transpose(1,2);k=k.reshape(b,n,self.heads,self.width).transpose(1,2);v=v.reshape(b,n,self.heads,self.width).transpose(1,2)
        q=torch.nn.functional.normalize(q,p=2.,dim=-1,eps=1e-6);k=torch.nn.functional.normalize(k,p=2.,dim=-1,eps=1e-6)
        temperature=torch.nn.functional.softplus(self.temperature_raw)+1e-6
        weights=torch.softmax(torch.matmul(q,k.transpose(-2,-1))*temperature.view(1,self.heads,1,1),dim=-1)
        weights=torch.nn.functional.dropout(weights,p=self.layer.self_attn.dropout,training=self.training)
        attended=torch.matmul(weights,v).transpose(1,2).contiguous().reshape(b,n,d)
        attended=torch.nn.functional.linear(attended,self.layer.self_attn.out_proj.weight,self.layer.self_attn.out_proj.bias)
        x=x+self.layer.dropout1(attended)
        z=self.layer.norm2(x);ff=self.layer.linear2(self.layer.dropout(self.layer.activation(self.layer.linear1(z))))
        return x+self.layer.dropout2(ff)

def build_model(mask,variant,seed,offset,knots):
    model=prior.build_model(mask,variant,seed,offset,knots)
    if variant!='NoTransformer':
        assert len(model.encoder.layers)==1 and model.encoder.norm is None and model.encoder.layers[0].norm_first
        model.encoder=QKEncoder(model.encoder.layers[0])
    return model

def fit_predict(*args,**kwargs):
    # Scoped dispatch preserves the exact verified optimizer/EMA/sampler implementation.
    previous_build,previous_pause=base.build_model,base.pause_check
    base.build_model,base.pause_check=build_model,pause_check
    try:return base.fit_predict(*args,**kwargs)
    finally:base.build_model,base.pause_check=previous_build,previous_pause

def cache_key(X,y,V,mask,variant,seed,offset,guide,knots):
    return old.fingerprint(X,y,V,mask,guide,knots,metadata=dict(variant=variant,seed=seed,offset=offset,epochs=60,EMA=.99,QKNorm='perhead_l2_eps1e-6_softplus_temp_init4',code=digest(__file__)))
def cached_nn(species,fold,phase,X,y,V,prep,mask,variant,seed,offset,guide,knots):
    pause_check()
    if variant=='NoTransformer':
        q,path=base.legacy_nn(species,fold,phase,X,y,V,mask,variant,seed,offset,guide,knots)
        return q,'LEGACY61_IDENTICAL_NO_TRANSFORMER',0.,path
    path=HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'/variant/f'offset{offset}'/(phase+'.npz');key=cache_key(X,y,V,mask,variant,seed,offset,guide,knots)
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key and np.array_equal(z['selected'],mask);return z['q_ema'].copy(),'REUSE74',0.,path
    equivalent=None;source=path.parent.parent.parent/'Full'/path.parent.name/path.name
    if variant=='NoL1' and len(mask)==19 and source.exists():
        with np.load(source) as z:
            if np.array_equal(z['selected'],mask):
                assert str(z['key'])==cache_key(X,y,V,mask,'Full',seed,offset,guide,knots)
                equivalent=(z['q_ema'].copy(),z['q_endpoint'].copy(),z['losses'].copy(),int(z['parameters']),int(z['ema_updates']))
    if equivalent is None:qe,ql,losses,seconds,parameters,updates=fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots);origin='NEW_FIT'
    else:qe,ql,losses,parameters,updates=equivalent;seconds=0.;origin='REUSE74_EQUIVALENT_FULL19'
    old.save_npz(path,key=key,q_ema=qe,q_endpoint=ql,losses=losses,selected=mask,parameters=parameters,seconds=seconds,ema_updates=updates,gamma=prior.gamma_for(variant),alpha=float((y==0).mean()))
    if equivalent is not None:atomic_json(dict(source=str(source.relative_to(ROOT)),source_sha256=digest(source),target_sha256=digest(path)),path.with_suffix('.equivalent.json'))
    print('FIT74',species,fold,phase,variant,offset,origin,round(seconds,2),flush=True)
    return qe,origin,seconds,path
