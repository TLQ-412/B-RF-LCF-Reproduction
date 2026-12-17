from pathlib import Path
import sys,json,time,gc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'54_Revive_all49'))
import exp54_common as science
np,pd,torch=science.np,science.pd,science.torch
class PackedEpochLoader:
    """Original CPU sampler; pre-gather each batch, with batch-aligned padding."""
    def __init__(self,dataset,seed,epochs):
        generator=torch.Generator().manual_seed(seed);self.generator=generator
        sampler=torch.utils.data.DataLoader(range(len(dataset)),batch_size=64,shuffle=True,generator=generator,collate_fn=list)
        flat=[];self.epochs=[]
        for _ in range(epochs):
            slices=[]
            for batch in sampler:
                start=len(flat);n=len(batch);flat.extend(batch);flat.extend([0]*(64-n));slices.append((start,n))
            self.epochs.append(slices)
        index=torch.tensor(flat,dtype=torch.long,device=science.core.DEVICE)
        self.tensors=tuple(t.to(science.core.DEVICE).index_select(0,index) for t in dataset.tensors)
        self.position=0
    def __iter__(self):
        slices=self.epochs[self.position];self.position+=1
        for start,n in slices:yield tuple(t.narrow(0,start,n) for t in self.tensors)
def fit_predict(X,y,V,prep,mask,s,variant,seed,offset,guide,knots,epochs=60,*,packed=True):
    science.pause_check();torch.set_num_threads(1);start=time.perf_counter()
    model=science.build_model(mask,s,variant,seed,offset,knots);alpha=float((y==0).mean())
    focal=science.old.ex.BinaryFocalLoss(alpha,2.);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(guide.astype(np.float32)))
    loader=PackedEpochLoader(ds,seed,epochs) if packed else science.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=science.core.DEVICE)
    model.train();all_values=[];epoch_sizes=[]
    for epoch in range(epochs):
        science.pause_check();sizes=[]
        for bx,by,brf in loader:
            opt.zero_grad();logit=model(bx);loss=focal(logit,by)
            if s['lam']:loss=loss+s['lam']*((.5*brf.detach()+.5*science.training.torch_link(torch.sigmoid(logit),alpha,2.)-by)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            all_values.append(loss.detach());sizes.append(len(by))
        epoch_sizes.append(sizes);schedule.step()
    # Preserve every original float32 batch value and sequential Python-double sum.
    values=torch.stack(all_values).cpu().tolist();losses=[];position=0
    for sizes in epoch_sizes:
        part=values[position:position+len(sizes)];position+=len(sizes)
        losses.append(sum(v*n for v,n in zip(part,sizes))/sum(sizes))
    assert position==len(values)
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(science.core.DEVICE))).cpu().numpy()
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert np.isfinite(q).all();del model
    # Function-local references release normally. Original case wrapper collects GC.
    return q,np.array(losses),time.perf_counter()-start,params
def verify_extension():
    path=HERE/'EXECUTION_EXTENSION.json';p=json.loads(path.read_text(encoding='utf-8'))
    assert science.digest(science.HERE/'PROTOCOL.json')==p['science_protocol_sha256']
    for n,h in p['code_sha256'].items():assert science.digest(HERE/n)==h,n
    decision=json.loads((HERE/'DECISION.json').read_text(encoding='utf-8'))
    assert decision['status']=='PASS' and science.digest(HERE/'DECISION.json')==p['decision_sha256']
    science.protocol();return p
def install():
    p=verify_extension();original=science.cached_nn
    if p['profile']['implementation']!='original':
        def accelerated(*args,**kw):return fit_predict(*args,**kw,packed=p['profile']['implementation']=='packed')
        science.fit_predict=accelerated
    def cached(*args,**kwargs):
        result=original(*args,**kwargs);q,origin,seconds,path=result
        if origin=='NEW_FIT':
            science.atomic_json(dict(execution_extension_sha256=science.digest(HERE/'EXECUTION_EXTENSION.json'),implementation=p['profile']['implementation'],workers=p['profile']['workers'],science_key_unchanged=True,checkpoint_sha256=science.digest(path),seconds=seconds),path.with_suffix('.runtime.json'))
        return result
    science.cached_nn=cached
    return p
