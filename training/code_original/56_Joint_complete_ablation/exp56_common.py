from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'54_Revive_all49'))
import exp54_common as prev
sys.path.insert(0,str(ROOT/'55_Runtime_acceleration'))
from exp55_runtime import PackedEpochLoader
np,pd,torch=prev.np,prev.pd,prev.torch
old,core,digest,atomic_json=prev.old,prev.core,prev.digest,prev.atomic_json
SPEC=prev.SPECS[2].copy();PRIMARY=prev.PRIMARY;EXTRA=prev.EXTRA;OFFSETS=prev.OFFSETS
VARIANTS=['NoL1','NoConv','NoTransformer','BCE'];NEW=['NoConv','BCE'];REUSED=['Full','NoL1','NoTransformer']
def name(v):return prev.name('JointAuxPLE',v)
MAIN=name('Full');MODELS=[MAIN]+[name(v) for v in VARIANTS]
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed per-fit checkpoints retained; incomplete fit restarts')
def complete(folder):return prev.complete(folder)
def folder_for(species,fold):return HERE/'01_cases'/species.replace(' ','_')/f'fold{fold:02d}'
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
def guidance(species,fold,phase,X,y,A,V,rf_oof):
    # Strictly read-only: never invoke the54 RF training/cache writer or pause flag.
    path=prev.shared(species,fold)/'rf_guidance'/(phase+'.npz');assert path.exists()
    code=digest(ROOT/'54_Revive_all49/exp54_common.py')
    if phase=='final':key=old.fingerprint(X[A],y[A],X[V],rf_oof,metadata=dict(rule='archived_outertrain_RF_OOF',code=code))
    else:
        source=prev.split_file(species,fold,phase)
        with np.load(source) as zz:assert np.array_equal(zz['a'],A) and np.array_equal(zz['v'],V);seed0=int(zz['rf_seed0'])
        key=old.fingerprint(X[A],y[A],X[V],metadata=dict(split=digest(source),rf=prev.RF_PARAMS,seed=seed0,code=code))
    with np.load(path) as zz:
        assert str(zz['key'])==key and np.array_equal(zz['fit_pool'],A) and np.array_equal(zz['excluded_validation'],V)
        q=zz['probability'].copy()
    assert q.shape==(len(A),) and np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
    return q
def recipe(variant):return prev.training.recipe(SPEC,variant)
def mapped(q,labels,variant):return prev.base.core.posterior(q,float((labels==0).mean()),recipe(variant)['gamma'])
def build_model(mask,variant,seed,offset,knots):return prev.build_model(mask,SPEC,variant,seed,offset,knots)
def fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots,*,fast=True,epochs=60):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(variant)
    model=build_model(mask,variant,seed,offset,knots);alpha=float((y==0).mean());gamma=sig['gamma']
    criterion=old.ex.BinaryFocalLoss(alpha,gamma);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(guide.astype(np.float32)))
    loader=PackedEpochLoader(ds,seed,epochs) if fast else prev.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=core.DEVICE)
    model.train();losses=[];all_values=[];epoch_sizes=[]
    for epoch in range(epochs):
        pause_check();values=[];sizes=[]
        for bx,by,brf in loader:
            opt.zero_grad();logit=model(bx);loss=criterion(logit,by)
            loss=loss+.1*((.5*brf.detach()+.5*prev.training.torch_link(torch.sigmoid(logit),alpha,gamma)-by)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            values.append(loss.detach());sizes.append(len(by))
        if fast:all_values.extend(values);epoch_sizes.append(sizes)
        else:losses.append(sum(v*n for v,n in zip(torch.stack(values).cpu().tolist(),sizes))/sum(sizes))
        schedule.step()
    if fast:
        flat=torch.stack(all_values).cpu().tolist();pos=0
        for sizes in epoch_sizes:
            part=flat[pos:pos+len(sizes)];pos+=len(sizes);losses.append(sum(v*n for v,n in zip(part,sizes))/sum(sizes))
        assert pos==len(flat)
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    params=sum(p.numel() for p in model.parameters() if p.requires_grad);assert np.isfinite(q).all();del model
    if not fast:gc.collect()
    return q,np.array(losses),time.perf_counter()-start,params
def cached_nn(species,fold,phase,X,y,V,prep,variant,seed,offset,guide,knots):
    pause_check();mask=prep['selected'];sig=recipe(variant)
    key=old.fingerprint(X,y,V,mask,guide,knots,metadata=dict(signature=sig,seed=seed,offset=offset,epochs=60,batch=64,lr=.0005,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'/variant/f'offset{offset}'/(phase+'.npz')
    if path.exists():
        with np.load(path) as zz:assert str(zz['key'])==key and np.array_equal(zz['selected'],mask);return zz['q'].copy(),'REUSE56',0.,path
    q,losses,seconds,params=fit_predict(X,y,V,prep,mask,variant,seed,offset,guide,knots)
    assert q.shape==(len(V),) and ((q>=0)&(q<=1)).all()
    old.save_npz(path,key=key,q=q,selected=mask,losses=losses,parameters=params,seconds=seconds,gamma=sig['gamma'],signature=json.dumps(sig,sort_keys=True))
    print('FIT_COMPLETE',species,fold,variant,offset,phase,'NEW_FIT',round(seconds,2),flush=True)
    return q,'NEW_FIT',seconds,path
def load_reused(species,fold,tm,em):
    metrics=[];op={};tp={}
    for stage,variants in [('main',['Full']),('matched',['NoL1','NoTransformer'])]:
        folder=prev.folder_for(species,fold,stage);assert complete(folder)
        for filename,meta,out in [('training_oof.parquet',tm,op),('predictions.parquet',em,tp)]:
            data=pd.read_parquet(folder/filename);assert not data.Stable_Sample_ID.duplicated().any()
            assert set(data.Stable_Sample_ID)==set(meta.Stable_Sample_ID)
            data=data.set_index('Stable_Sample_ID').loc[meta.Stable_Sample_ID]
            assert np.array_equal(data.Observed,meta.Observed)
            for variant in variants:out[name(variant)]=data[name(variant)].to_numpy().copy()
        table=pd.read_csv(folder/'metrics.csv')
        for variant in variants:
            row=table[table.Model.eq(name(variant))];assert len(row)==1
            metrics.extend(row.to_dict('records'))
    return op,tp,metrics
