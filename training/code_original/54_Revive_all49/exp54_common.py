from pathlib import Path
import os, sys, json, time, gc
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'53_Generalized_probability_pool'))
import exp53_common as archive
sys.path.insert(0,str(ROOT/'51_Ordered_optimization'))
import exp51_common as training
sys.path.insert(0,str(ROOT/'26_fixed_combination_all49'))
import exp26_common as base
sys.path.insert(0,str(ROOT/'28_runtime_acceleration'))
from exp28_runtime import EpochIndexLoader
np,pd,torch=training.np,training.pd,training.torch
old,core,digest,atomic_json=training.old,training.core,training.digest,training.atomic_json
PRIMARY,EXTRA=archive.PRIMARY,archive.EXTRA
BASELINES=archive.BASELINES; REFERENCE=archive.REFERENCE
OFFSETS=[0,1000,2000]
SPECS=[dict(id='FusionBrier010',lam=.1,ple=False),dict(id='ResidualPLE4',lam=0.,ple=True),dict(id='JointAuxPLE',lam=.1,ple=True)]
TARGET_VARIANTS=['NoL1','NoTransformer']
def name(arm,variant='Full'):return arm+' | '+variant
MAIN_MODELS=[name(s['id'],v) for s in SPECS for v in ['Full','Neural','Own Equal3','Own Weighted3']]+BASELINES+[REFERENCE]
MODELS=MAIN_MODELS+[name('JointAuxPLE',v) for v in TARGET_VARIANTS]
RF_PARAMS=training.RF_PARAMS
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Per-fit checkpoints retained; unfinished fit restarts')
def complete(folder):return archive.complete(folder)
def folder_for(species,fold,stage):return HERE/'01_cases'/stage/species.replace(' ','_')/f'fold{fold:02d}'
def shared(species,fold):return HERE/'02_shared'/species.replace(' ','_')/f'fold{fold:02d}'
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/case_manifest.csv')==p['case_manifest_sha256']
    assert digest(HERE/'00_inputs/legacy_cache_manifest.csv')==p['legacy_cache_manifest_sha256']
    return p
def verify_legacy(path):
    manifest=pd.read_csv(HERE/'00_inputs/legacy_cache_manifest.csv').set_index('Path')
    relative=str(path.relative_to(ROOT));assert relative in manifest.index,relative
    assert digest(path)==manifest.loc[relative,'SHA256'],relative
def verify_case(species,fold):
    m=pd.read_csv(HERE/'00_inputs/case_manifest.csv'); r=m[m.Species.eq(species)&m.Fold.eq(fold)].iloc[0]
    for n,h in json.loads(r.Sources_JSON).items():assert digest(ROOT/n)==h,n
def load_case(species,fold):
    safe=species.replace(' ','_'); inputs=ROOT/'14_tuned_spatial_extension/00_inputs'
    data=pd.read_parquet(inputs/(safe+'.parquet'))
    with np.load(inputs/'splits/origin_0_0'/safe/f'fold{fold:02d}.npz') as zz:z={k:zz[k].copy() for k in zz.files}
    X=data[old.ex.BIO_COLS].to_numpy(np.float32);y=data.label.to_numpy(int)
    original=ROOT/'17_R1_initialization_ablation/01_cases'/safe/f'fold{fold:02d}/preprocessing'
    phases=[]
    for j in range(2):phases.append((f'inner{j}',z['train'][z[f'inner{j}_fit']],z['train'][z[f'inner{j}_val']],142+100*fold+j))
    phases.append(('final',z['train'],z['test'],142+fold))
    preps={phase:base.prep_features(X[A],y[A],seed,original/(phase+'.npz')) for phase,A,V,seed in phases}
    (tm,tr),(em,te),_=archive.read_sources(species,fold)
    assert np.array_equal(tm.Stable_Sample_ID,data.iloc[z['train']].Stable_Sample_ID) and np.array_equal(em.Stable_Sample_ID,data.iloc[z['test']].Stable_Sample_ID)
    assert np.array_equal(tm.Observed,y[z['train']]) and np.array_equal(em.Observed,y[z['test']])
    return data,X,y,z,phases,preps,tm,tr,em,te
def split_file(species,fold,phase):return HERE/'00_inputs/rf_subsplits'/species.replace(' ','_')/f'fold{fold:02d}'/(phase+'.npz')
def get_guidance(species,fold,phase,X,y,A,V,train_rf):
    pause_check(); path=shared(species,fold)/'rf_guidance'/(phase+'.npz')
    if phase=='final':
        key=old.fingerprint(X[A],y[A],X[V],train_rf,metadata=dict(rule='archived_outertrain_RF_OOF',code=digest(__file__)))
        if path.exists():
            with np.load(path) as zz:assert str(zz['key'])==key;return zz['probability'].copy()
        q=np.asarray(train_rf,float).copy();assert len(q)==len(A)
        old.save_npz(path,key=key,probability=q,fit_pool=A,excluded_validation=V,origin='Archived48 own outertrain RF OOF')
        return q
    source=split_file(species,fold,phase)
    with np.load(source) as zz:
        assert np.array_equal(A,zz['a']) and np.array_equal(V,zz['v'])
        parts=[(zz[f'sub{k}_fit'].copy(),zz[f'sub{k}_val'].copy()) for k in range(int(zz['n_sub']))]
        seed0=int(zz['rf_seed0']); legacy_source=str(zz['legacy_source'])
        legacy_a=zz['legacy_local_a'].copy();legacy_v=zz['legacy_local_v'].copy()
    key=old.fingerprint(X[A],y[A],X[V],metadata=dict(split=digest(source),rf=RF_PARAMS,seed=seed0,code=digest(__file__)))
    if path.exists():
        with np.load(path) as zz:assert str(zz['key'])==key and np.array_equal(zz['fit_pool'],A) and np.array_equal(zz['excluded_validation'],V);return zz['probability'].copy()
    q=np.full(len(A),np.nan);counts=np.zeros(len(A),int)
    for k,(D,E) in enumerate(parts):
        pause_check(); subpath=path.with_name(f'{phase}_sub{k}.npz')
        subkey=old.fingerprint(X[A[D]],y[A[D]],X[A[E]],metadata=dict(seed=seed0+k,rf=RF_PARAMS,code=digest(__file__)))
        recovered=False
        if subpath.exists():
            with np.load(subpath) as zz:assert str(zz['key'])==subkey;part=zz['probability'].copy()
            recovered=True
        elif legacy_source:
            oldkey=old.fingerprint(X[A[D]],y[A[D]],X[A[E]],metadata=dict(source=digest(ROOT/legacy_source),params=RF_PARAMS,seed=seed0+k,code=digest(ROOT/'23_fusion_loss_YeoJohnson/exp23_common.py')))
            for directory in ['23_fusion_loss_YeoJohnson','51_Ordered_optimization','52_Controlled_combinations']:
                legacy=ROOT/directory/'02_shared'/species.replace(' ','_')/'rf_guidance'/f'{phase}_sub{k}.npz'
                if legacy.exists():
                    verify_legacy(legacy)
                    with np.load(legacy) as zz:
                        assert str(zz['key'])==oldkey and np.array_equal(zz['fit_indices'],legacy_a[D]) and np.array_equal(zz['validation_indices'],legacy_a[E]) and np.array_equal(zz['excluded_inner_validation'],legacy_v)
                        part=zz['probability'].copy()
                    recovered=True;break
        if not recovered:
            sc=training.StandardScaler().fit(X[A[D]])
            rf=training.RandomForestClassifier(**RF_PARAMS,random_state=seed0+k).fit(sc.transform(X[A[D]]).astype(np.float32),y[A[D]])
            part=rf.predict_proba(sc.transform(X[A[E]]).astype(np.float32))[:,1]
        assert len(part)==len(E) and np.isfinite(part).all()
        old.save_npz(subpath,key=subkey,probability=part,fit_indices=A[D],validation_indices=A[E],excluded_inner_validation=V,origin='REUSE' if recovered else 'NEW_RF')
        q[E]=part;counts[E]+=1
    assert (counts==1).all() and np.isfinite(q).all()
    old.save_npz(path,key=key,probability=q,fit_pool=A,excluded_validation=V)
    return q
def build_model(mask,s,variant,seed,offset,knots):return training.build_model(mask,s,variant,seed,offset,knots)
def fit_predict(X,y,V,prep,mask,s,variant,seed,offset,guide,knots,epochs=60):
    pause_check();torch.set_num_threads(1);start=time.perf_counter()
    model=build_model(mask,s,variant,seed,offset,knots);alpha=float((y==0).mean())
    focal=old.ex.BinaryFocalLoss(alpha,2.);opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(guide.astype(np.float32)))
    loader=EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=core.DEVICE)
    model.train();losses=[]
    for epoch in range(epochs):
        pause_check();values=[];sizes=[]
        for bx,by,brf in loader:
            opt.zero_grad();logit=model(bx);loss=focal(logit,by)
            if s['lam']:loss=loss+s['lam']*((.5*brf.detach()+.5*training.torch_link(torch.sigmoid(logit),alpha,2.)-by)**2).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();values.append(loss.detach());sizes.append(len(by))
        losses.append(sum(v*n for v,n in zip(torch.stack(values).cpu().tolist(),sizes))/sum(sizes));schedule.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert np.isfinite(q).all();del model;gc.collect()
    return q,np.array(losses),time.perf_counter()-start,params
def cached_nn(species,fold,phase,X,y,V,prep,mask,s,variant,seed,offset,guide,knots):
    pause_check();g=guide if s['lam'] else np.empty(0);kn=knots if s['ple'] else np.empty(0)
    signature=training.recipe(s,variant)
    key=old.fingerprint(X,y,V,mask,g,kn,metadata=dict(signature=signature,seed=seed,offset=offset,code=digest(__file__)))
    path=shared(species,fold)/'nn'/s['id']/variant/f'offset{offset}'/(phase+'.npz')
    if path.exists():
        with np.load(path) as zz:assert str(zz['key'])==key and np.array_equal(zz['selected'],mask);return zz['q'].copy(),'REUSE54',0.,path
    q=None;origin=None;seconds=0.;losses=np.empty(0);params=-1
    if variant=='NoL1' and np.array_equal(mask,prep['selected']):
        fullpath=shared(species,fold)/'nn'/s['id']/'Full'/f'offset{offset}'/(phase+'.npz')
        if fullpath.exists():
            with np.load(fullpath) as zz:assert str(zz['key'])==key;q=zz['q'].copy()
            origin='REUSE54_FULL_FUNCTIONALLY_IDENTICAL'
    # Only fold0 inner phases are eligible for the legacy development caches.
    if q is None and fold==0 and phase.startswith('inner') and variant=='Full':
        j=int(phase[-1]);assert seed==142+j
        key51=old.fingerprint(X,y,V,mask,g,kn,metadata=dict(signature=signature,seed=seed,offset=offset,code=digest(ROOT/'51_Ordered_optimization/exp51_common.py')))
        sig52=dict(lam=s['lam'],ple=s['ple'],tanh=False,ffn=64,conv=True,attention=True,pool='cls',gamma=2.)
        key52=old.fingerprint(X,y,V,mask,g,kn,np.empty(0),metadata=dict(signature=sig52,seed=seed,offset=offset,code=digest(ROOT/'52_Controlled_combinations/exp52_common.py')))
        for directory,k in [('51_Ordered_optimization',key51),('52_Controlled_combinations',key52)]:
            source=ROOT/directory/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(k+'.npz')
            if source.exists():
                verify_legacy(source)
                with np.load(source) as zz:assert str(zz['key'])==k;q=zz['q'].copy()
                origin='REUSE:'+str(source.relative_to(ROOT));break
    if q is None:
        q,losses,seconds,params=fit_predict(X,y,V,prep,mask,s,variant,seed,offset,guide,knots);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
    old.save_npz(path,key=key,q=q,selected=mask,origin=origin,seconds=seconds,parameters=params,losses=losses,signature=json.dumps(signature,sort_keys=True))
    print('FIT_COMPLETE',species,fold,s['id'],variant,offset,phase,origin,round(seconds,2),flush=True)
    return q,origin,seconds,path
