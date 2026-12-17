from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'44_Focal_strength_selector'))
import exp44_common as previous
prior=previous.prior;core=previous.core;old=previous.old;torch=previous.torch;np=previous.np;pd=previous.pd
atomic_json=previous.atomic_json;digest=previous.digest;StandardScaler=previous.StandardScaler
from sklearn.linear_model import LogisticRegressionCV
metric_scores=previous.metric_scores
OFFSETS=[0,1000,2000]
TRAIN_SPECS=[dict(id=f'LR{tag}_E{epochs}',selector='original',gamma=2.,lr=lr,epochs=epochs) for lr,tag in [(.00025,'025'),(.0005,'050')] for epochs in [60,120]]
BASE_TRAIN=next(s for s in TRAIN_SPECS if s['lr']==.0005 and s['epochs']==60)
MODES=['Single','SeedMean'];WEIGHTS=[.25,.5,.75]
SPECS=[dict(**s,model_id=s['id']+'_'+mode+'_W'+str(int(w*100)),mode=mode,weight=w) for s in TRAIN_SPECS for mode in MODES for w in WEIGHTS]
BASE_SPEC=next(s for s in SPECS if s['id']==BASE_TRAIN['id'] and s['mode']=='Single' and s['weight']==.5)
VARIANTS=['NoL1','NoConv','NoTransformer','BCE','AttentionMean']
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits retained; unfinished fit restarts')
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
def complete(folder):return previous.complete(folder)
def recipe(spec,variant='Full'):
    return dict(pool='mean' if variant in ['NoTransformer','AttentionMean'] else 'cls',attention=variant!='NoTransformer',conv=variant!='NoConv',n_forward=1,gamma=0. if variant=='BCE' else 2.,lr=float(spec['lr']),epochs=int(spec['epochs']))
def build_model(mask,spec,variant,seed,offset):
    sig=recipe(spec,variant)
    def construct():return core.embeddings.FeatureSlopeConformer(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,total_features=19,use_conv=sig['conv'],use_transformer=sig['attention'],feature_slopes=True,mean_readout=sig['pool']=='mean').to(core.DEVICE)
    old.ex.seed_everything(seed);ref=construct()
    if offset==0:return ref
    devices=list(range(torch.cuda.device_count())) if core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if core.DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del ref;return model
def fit_predict(X,y,V,prep,mask,spec,variant,j,offset):
    pause_check();torch.set_num_threads(1);start=time.perf_counter();sig=recipe(spec,variant);model=build_model(mask,spec,variant,142+j,offset);alpha=float((y==0).mean());loss_fn=old.ex.BinaryFocalLoss(alpha,sig['gamma'])
    opt=torch.optim.AdamW(model.parameters(),lr=sig['lr'],weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sig['epochs'])
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=prior.prior.previous.EpochIndexLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(142+j),device=core.DEVICE)
    losses=[];model.train()
    for epoch in range(sig['epochs']):
        pause_check();pending=[];sizes=[]
        for bx,by in loader:
            opt.zero_grad();loss=loss_fn(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();pending.append(loss.detach());sizes.append(len(by))
        losses.append(sum(v*n for v,n in zip(torch.stack(pending).cpu().tolist(),sizes))/sum(sizes));sch.step()
    model.eval()
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(prep['scaler'].transform(V).astype(np.float32)).to(core.DEVICE))).cpu().numpy()
    assert np.isfinite(q).all();del model;gc.collect();return q,np.array(losses),time.perf_counter()-start
def legacy_nn(species,j,offset,X,y,V,mask,spec,variant):
    if spec['lr']!=.0005 or spec['epochs']!=60:return None,None
    return previous.legacy_nn(species,j,offset,X,y,V,mask,previous.BASE_SPEC,variant)
def cached_nn(species,j,offset,X,y,V,prep,mask,spec,variant='Full'):
    pause_check();sig=recipe(spec,variant);key=old.fingerprint(X,y,V,mask,metadata=dict(signature=sig,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['q'].copy(),'REUSE_SHARED',0.
    q,origin=legacy_nn(species,j,offset,X,y,V,mask,spec,variant);losses=np.array([]);seconds=0.
    if q is None:q,losses,seconds=fit_predict(X,y,V,prep,mask,spec,variant,j,offset);origin='NEW_FIT'
    assert q.shape==(len(V),) and np.isfinite(q).all();old.save_npz(path,key=key,q=q,mask=mask,signature=json.dumps(sig,sort_keys=True),origin=origin,seconds=seconds,losses=losses);return q,origin,seconds
