from pathlib import Path
import os,sys,json,time,gc,copy
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'56_Joint_complete_ablation'))
import exp56_common as prev
sys.path.insert(0,str(ROOT/'57_Runtime_loss_preparation'))
from exp57_runtime import prepared,clear_cache
np,pd,torch=prev.np,prev.pd,prev.torch
old,core,digest,atomic_json=prev.old,prev.core,prev.digest,prev.atomic_json
PRIMARY,EXTRA,OFFSETS=prev.PRIMARY,prev.EXTRA,prev.OFFSETS
VARIANTS=['Full','NoL1','NoConv','NoTransformer','BCE'];ABLATIONS=VARIANTS[1:]
DECAY=.99;SPEC=prev.SPEC;REFERENCE='Joint56 | Full';BASELINES=prev.prev.BASELINES
def name(v):return 'JointEMA099 | '+v
MAIN=name('Full');MODELS=[name(v) for v in VARIANTS]+[REFERENCE]+BASELINES
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed fit checkpoints retained; unfinished fit restarts')
def complete(folder):return prev.complete(folder)
def folder_for(species,fold):return HERE/'01_cases'/species.replace(' ','_')/f'fold{fold:02d}'
def shared(species,fold):return HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/case_manifest.csv')==p['case_manifest_sha256']
    return p
def verify_case(species,fold):
    m=pd.read_csv(HERE/'00_inputs/case_manifest.csv');r=m[m.Species.eq(species)&m.Fold.eq(fold)].iloc[0]
    for n,h in json.loads(r.Sources_JSON).items():assert digest(ROOT/n)==h,n
def load_case(species,fold):return prev.load_case(species,fold)
def gamma_for(v):return 0. if v=='BCE' else 2.
def build_model(mask,variant,seed,offset,knots):return prev.build_model(mask,variant,seed,offset,knots)
def mapped(q,labels,variant):return prev.prev.base.core.posterior(q,float((labels==0).mean()),gamma_for(variant))

class ParameterEMA:
    """Equivalent to torch AveragedModel EMA for this model's constant buffers."""
    def __init__(self,model,decay=DECAY):
        self.model=copy.deepcopy(model);self.current=tuple(model.parameters());self.averaged=tuple(self.model.parameters())
        self.decay=decay;self.updates=0
        assert len(self.current)==len(self.averaged)
        self.original_buffers={k:v.detach().clone() for k,v in model.named_buffers()}
    @torch.no_grad()
    def update(self):
        if self.updates==0:torch._foreach_copy_(self.averaged,self.current)
        else:torch._foreach_lerp_(self.averaged,self.current,1-self.decay)
        self.updates+=1
    def check_buffers(self,model):
        now=dict(model.named_buffers());averaged=dict(self.model.named_buffers())
        assert now.keys()==averaged.keys()==self.original_buffers.keys()
        assert all(torch.equal(v,now[k]) and torch.equal(v,averaged[k]) for k,v in self.original_buffers.items())

def source_raw_path(species,fold,phase,variant,offset):
    if variant in ['Full','NoL1','NoTransformer']:
        return prev.prev.shared(species,fold)/'nn/JointAuxPLE'/variant/f'offset{offset}'/(phase+'.npz')
    return prev.HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'/variant/f'offset{offset}'/(phase+'.npz')
def original_raw(species,fold,phase,X,y,V,mask,variant,seed,offset,guide,knots):
    path=source_raw_path(species,fold,phase,variant,offset);assert path.exists()
    signature=prev.recipe(variant)
    if variant in ['Full','NoL1','NoTransformer']:
        meta=dict(signature=signature,seed=seed,offset=offset,code=digest(ROOT/'54_Revive_all49/exp54_common.py'))
    else:meta=dict(signature=signature,seed=seed,offset=offset,epochs=60,batch=64,lr=.0005,code=digest(ROOT/'56_Joint_complete_ablation/exp56_common.py'))
    key=old.fingerprint(X,y,V,mask,guide,knots,metadata=meta)
    with np.load(path) as zz:
        assert str(zz['key'])==key and np.array_equal(zz['selected'],mask),str(path)
        return zz['q'].copy(),path

def _fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots,*,script=True,epochs=60,reference_ema=False):
    pause_check();torch.set_num_threads(1);started=time.perf_counter();model=build_model(mask,variant,seed,offset,knots)
    shadow=ParameterEMA(model)
    builtin=None
    if reference_ema:
        from torch.optim.swa_utils import AveragedModel,get_ema_multi_avg_fn
        builtin=AveragedModel(model,multi_avg_fn=get_ema_multi_avg_fn(DECAY))
    runner=torch.jit.script(model) if script else model
    # Scripting shares each Parameter with the eager model; optimizer and EMA refer to the same live weights.
    assert all(a.data_ptr()==b.data_ptr() for a,b in zip(runner.parameters(),model.parameters()))
    alpha=float((y==0).mean());gamma=gamma_for(variant)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    loader,_=prepared(prep,y,guide,seed,60,alpha,True)
    values=[];sizes_by_epoch=[]
    with torch.jit.optimized_execution(False):
        for epoch in range(epochs):
            pause_check();model.train();runner.train();sizes=[]
            for bx,by,half_rf,weights,positive in loader.batches(epoch):
                opt.zero_grad();logit=runner(bx)
                bce=torch.nn.functional.binary_cross_entropy_with_logits(logit,by,reduction='none')
                if gamma==0:loss=(weights*bce).mean()
                else:
                    q=torch.sigmoid(logit);pt=torch.where(positive,q,1-q)
                    loss=(weights*(1-pt).pow(gamma)*bce).mean()
                loss=loss+.1*((half_rf.detach()+.5*prev.prev.training.torch_link(torch.sigmoid(logit),alpha,gamma)-by)**2).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();shadow.update()
                if builtin is not None:builtin.update_parameters(model)
                values.append(loss.detach());sizes.append(len(by))
            sizes_by_epoch.append(sizes);sch.step()
        model.eval();runner.eval();shadow.model.eval();shadow.check_buffers(model)
        xx=torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE)
        with torch.no_grad():
            q_last=torch.sigmoid(model(xx)).cpu().numpy()
            q_ema=torch.sigmoid(shadow.model(xx)).cpu().numpy()
        if builtin is not None:
            builtin.eval();a=shadow.model.state_dict();b=builtin.module.state_dict()
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
            with torch.no_grad():assert np.array_equal(q_ema,torch.sigmoid(builtin(xx)).cpu().numpy())
    flat=torch.stack(values).cpu().tolist();losses=[];pos=0
    for sizes in sizes_by_epoch:
        part=flat[pos:pos+len(sizes)];pos+=len(sizes);losses.append(sum(v*n for v,n in zip(part,sizes))/sum(sizes))
    assert pos==len(flat) and shadow.updates==sum(len(v) for v in sizes_by_epoch)
    assert np.isfinite(q_last).all() and np.isfinite(q_ema).all()
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    return q_ema,q_last,np.array(losses),time.perf_counter()-started,params,shadow.updates

def fit_predict(*args,**kwargs):
    with torch.jit.optimized_execution(False):return _fit_predict(*args,**kwargs)

def cache_key(X,y,V,mask,variant,seed,offset,guide,knots):
    return old.fingerprint(X,y,V,mask,guide,knots,metadata=dict(variant=variant,signature=prev.recipe(variant),seed=seed,offset=offset,epochs=60,decay=DECAY,ema_every='optimizer_step_first_copy',code=digest(__file__)))
def checkpoint_path(species,fold,phase,variant,offset):return shared(species,fold)/variant/f'offset{offset}'/(phase+'.npz')
def cached_nn(species,fold,phase,X,y,V,prep,mask,variant,seed,offset,guide,knots):
    pause_check();key=cache_key(X,y,V,mask,variant,seed,offset,guide,knots);path=checkpoint_path(species,fold,phase,variant,offset)
    if path.exists():
        with np.load(path) as zz:assert str(zz['key'])==key and np.array_equal(zz['selected'],mask);return zz['q_ema'].copy(),'REUSE61',0.,path
    oldq,oldpath=original_raw(species,fold,phase,X,y,V,mask,variant,seed,offset,guide,knots)
    equivalent=checkpoint_path(species,fold,phase,'Full',offset)
    source=None
    if variant=='NoL1' and np.array_equal(mask,np.arange(19)) and equivalent.exists():
        expected=cache_key(X,y,V,mask,'Full',seed,offset,guide,knots)
        with np.load(equivalent) as zz:
            assert str(zz['key'])==expected and np.array_equal(zz['q_endpoint'],oldq)
            qe=zz['q_ema'].copy();ql=zz['q_endpoint'].copy();losses=zz['losses'].copy();params=int(zz['parameters']);updates=int(zz['ema_updates'])
        seconds=0.;origin='REUSE61_EQUIVALENT_FULL_ALL19';source=equivalent
    else:
        qe,ql,losses,seconds,params,updates=fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots)
        assert np.array_equal(ql,oldq),(species,fold,phase,variant,offset,'Endpoint no longer matches original56 trajectory')
        origin='NEW_FIT'
    old.save_npz(path,key=key,q_ema=qe,q_endpoint=ql,losses=losses,selected=mask,parameters=params,seconds=seconds,ema_updates=updates,gamma=gamma_for(variant),alpha=float((y==0).mean()),raw_source_sha256=digest(oldpath))
    if source is not None:atomic_json(dict(source=str(source.relative_to(ROOT)),source_sha256=digest(source),target_sha256=digest(path)),path.with_suffix('.equivalent.json'))
    print('FIT_COMPLETE',species,fold,phase,variant,offset,origin,round(seconds,2),flush=True)
    return qe,origin,seconds,path
