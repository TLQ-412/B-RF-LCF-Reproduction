from pathlib import Path
import sys,json,time,gc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'56_Joint_complete_ablation'))
import exp56_common as science
np,pd,torch=science.np,science.pd,science.torch
ORIGINAL=science.fit_predict
_CACHE=None;_CACHE_KEY=None
def clear_cache():
    global _CACHE,_CACHE_KEY
    _CACHE=None;_CACHE_KEY=None
class Prepared:
    def __init__(self,ds,seed,epochs,alpha):
        self.packed=science.PackedEpochLoader(ds,seed,epochs)
        x,y,r=self.packed.tensors
        self.positive=y==1
        self.weights=torch.where(self.positive,torch.full_like(y,alpha),torch.full_like(y,1-alpha))
        # Preserve original float32->device->multiply.5 before float64 promotion.
        self.half_rf=.5*r
    def batches(self,epoch):
        x,y,_=self.packed.tensors
        for start,n in self.packed.epochs[epoch]:
            yield x.narrow(0,start,n),y.narrow(0,start,n),self.half_rf.narrow(0,start,n),self.weights.narrow(0,start,n),self.positive.narrow(0,start,n)
def prepared(prep,y,guide,seed,epochs,alpha,use_cache):
    global _CACHE,_CACHE_KEY
    yy=y.astype(np.float32);rr=guide.astype(np.float32)
    key=science.old.fingerprint(prep['scaled'],yy,rr,metadata=dict(seed=seed,epochs=epochs,alpha=alpha,batch=64,device=str(science.core.DEVICE),loader=digest_runtime()))
    if use_cache and _CACHE_KEY==key:return _CACHE,True
    if use_cache:clear_cache()
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(yy),torch.from_numpy(rr))
    loader=Prepared(ds,seed,epochs,alpha)
    if use_cache:_CACHE=loader;_CACHE_KEY=key
    return loader,False
def digest_runtime():return science.digest(__file__)
def fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots,*,fast=True,epochs=60,mode='bce_cache'):
    if not fast or mode=='reference':return ORIGINAL(X,y,V,prep,mask,variant,seed,offset,guide,knots,fast=fast,epochs=epochs)
    science.pause_check();torch.set_num_threads(1);started=time.perf_counter();sig=science.recipe(variant)
    model=science.build_model(mask,variant,seed,offset,knots);alpha=float((y==0).mean());gamma=sig['gamma']
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    loader,hit=prepared(prep,y,guide,seed,epochs,alpha,use_cache=mode.endswith('_cache'))
    all_values=[];epoch_sizes=[];model.train()
    for epoch in range(epochs):
        science.pause_check();values=[];sizes=[]
        for bx,by,half_rf,weights,positive in loader.batches(epoch):
            opt.zero_grad();logit=model(bx);bce=torch.nn.functional.binary_cross_entropy_with_logits(logit,by,reduction='none')
            if gamma==0 and mode=='bce_cache':loss=(weights*bce).mean()
            else:
                probabilities=torch.sigmoid(logit);pt=torch.where(positive,probabilities,1-probabilities)
                loss=(weights*(1-pt).pow(gamma)*bce).mean()
            # Keep this sigmoid separate from the primary-loss sigmoid for gamma2.
            loss=loss+.1*((half_rf.detach()+.5*science.prev.training.torch_link(torch.sigmoid(logit),alpha,gamma)-by)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();values.append(loss.detach());sizes.append(len(by))
        all_values.extend(values);epoch_sizes.append(sizes);schedule.step()
    flat=torch.stack(all_values).cpu().tolist();pos=0;losses=[]
    for sizes in epoch_sizes:
        part=flat[pos:pos+len(sizes)];pos+=len(sizes);losses.append(sum(v*n for v,n in zip(part,sizes))/sum(sizes))
    assert pos==len(flat);model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(science.core.DEVICE))).cpu().numpy()
    params=sum(p.numel() for p in model.parameters() if p.requires_grad);assert np.isfinite(q).all();del model
    return q,np.array(losses),time.perf_counter()-started,params
def verify_extension():
    p=json.loads((HERE/'EXECUTION_EXTENSION.json').read_text(encoding='utf-8'))
    assert science.digest(science.HERE/'PROTOCOL.json')==p['science_protocol_sha256']
    for n,h in p['code_sha256'].items():assert science.digest(HERE/n)==h,n
    assert science.digest(HERE/'DECISION.json')==p['decision_sha256'] and science.digest(HERE/'STATE_QA.json')==p['state_qa_sha256']
    science.protocol();return p
def install():
    p=verify_extension();original=science.cached_nn
    if p['mode']!='reference':
        def accelerated(*a,**kw):return fit_predict(*a,**kw,mode=p['mode'])
        science.fit_predict=accelerated
    def cached(*a,**kw):
        result=original(*a,**kw);q,origin,seconds,path=result
        if origin=='NEW_FIT':science.atomic_json(dict(runtime_extension_sha256=science.digest(HERE/'EXECUTION_EXTENSION.json'),mode=p['mode'],workers=4,science_key_unchanged=True,checkpoint_sha256=science.digest(path),seconds=seconds),path.with_suffix('.runtime57.json'))
        return result
    science.cached_nn=cached;return p
