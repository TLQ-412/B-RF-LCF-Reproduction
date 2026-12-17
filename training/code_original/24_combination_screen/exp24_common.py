from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'21_literature_microtuning'))
import exp21_common as embeddings
sys.path.insert(0,str(ROOT/'23_fusion_loss_YeoJohnson'))
import exp23_common as transforms
from exp24_probability_screen import posterior
import numpy as np,pandas as pd,torch,joblib
from resident_loader import ResidentLoader
old=embeddings.old;previous=embeddings.previous;atomic_json=old.atomic_json;digest=old.digest;DEVICE=old.DEVICE
OFFSETS=[0,1000,2000];BASE='H4_STD_SHARED'
CONFIGS=[dict(id=f'H{h}_{"YJ" if y else "STD"}_{"SLOPES" if s else "SHARED"}',heads=h,yeo=bool(y),slopes=bool(s)) for h in [4,2] for y in [0,1] for s in [0,1]]
CONFIG_BY_ID={c['id']:c for c in CONFIGS};LINKS=['Raw','PosteriorMap']
VARIANTS=['Full','No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0','Attention mean pooling control']
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed individual fits retained; unfinished fit restarts')

def build_model(selected,c,variant,seed,offset):
    def construct():return embeddings.FeatureSlopeConformer(selected_features=selected,embed_dim=32,nhead=c['heads'],num_layers=1,dropout=.3,total_features=19,use_conv=variant!='No local convolution',use_transformer=variant!='No Transformer',feature_slopes=c['slopes'],mean_readout=variant=='Attention mean pooling control').to(DEVICE)
    old.ex.seed_everything(seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed+offset)
        model=construct()
    del reference;return model

def power_prep(X,original,species,j):
    path=ROOT/'23_fusion_loss_YeoJohnson/02_shared'/species.replace(' ','_')/'power'/f'inner{j}.joblib'
    m=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    key=old.fingerprint(X,metadata=dict(method='yeo-johnson',source=digest(ROOT/'23_fusion_loss_YeoJohnson/exp23_common.py')))
    assert key==m['key'] and digest(path)==m['SHA256']
    scaler=joblib.load(path)
    return dict(scaler=scaler,scaled=scaler.transform(X),selected=original['selected'])

def source_cache(c,variant,species,j,offset,X,y,valX,prep,archived,v):
    # No new prediction or label-derived tuning is used in these exact-fit cache checks.
    if c['id']==BASE and variant!='Attention mean pooling control':
        q=archived['L-Conformer'].to_numpy()[v] if variant=='Full' else (2*archived[variant].to_numpy()-archived.RF.to_numpy())[v]
        return np.clip(q,0,1).astype(np.float32),'REUSE17'
    if variant!='Full':return None,None
    safe=species.replace(' ','_');source=None;expected=None
    if c['id']=='H2_STD_SHARED':
        root=ROOT/'19_targeted_component_development';p=json.loads((root/'PROTOCOL.json').read_text(encoding='utf-8'));cfg=next(x for x in p['configurations'] if x['id']=='Tr_h2_d03')
        source=root/'01_cases'/safe/'fit_checkpoints/Tr_h2_d03'/f'inner{j}_offset{offset}.npz'
        expected=old.fingerprint(X,y,valX,prep['selected'],metadata=dict(config=cfg,seed=142+j,offset=offset,code=p['code_sha256']['target_common.py']))
    elif c['id']=='H4_STD_SLOPES':
        root=ROOT/'21_literature_microtuning';p=json.loads((root/'PROTOCOL.json').read_text(encoding='utf-8'));cfg=next(x for x in p['configs'] if x['id']=='FeatureSlopes')
        source=root/'01_cases/stage1'/safe/'fit_checkpoints/FeatureSlopes/Full'/f'inner{j}_offset{offset}.npz'
        expected=old.fingerprint(X,y,valX,prep['selected'],metadata=dict(config=cfg,variant='Full',seed=142+j,offset=offset,code=p['code_sha256']['exp21_common.py']))
    elif c['id']=='H4_YJ_SHARED':
        root=ROOT/'23_fusion_loss_YeoJohnson';p=json.loads((root/'PROTOCOL.json').read_text(encoding='utf-8'));cfg=next(x for x in p['configs'] if x['id']=='Neural_YeoJohnson')
        source=root/'01_cases/development'/safe/'fit_checkpoints/Neural_YeoJohnson/Full'/f'inner{j}_offset{offset}.npz'
        expected=old.fingerprint(X,y,valX,prep['selected'],np.zeros(len(y),dtype=np.float32),metadata=dict(config=cfg,variant='Full',seed=142+j,offset=offset,code=p['code_sha256']['exp23_common.py']))
    if source is not None and source.exists():
        with np.load(source) as z:
            assert str(z['key'])==expected
            assert np.array_equal(z['selected'],prep['selected'])
            return z['neural'].copy(),'REUSE:'+str(source.relative_to(ROOT))
    return None,None

def fit_predict(X,y,valX,prep,c,variant,seed,offset):
    pause_check();started=time.perf_counter();selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    model=build_model(selected,c,variant,seed,offset)
    criterion=old.ex.BinaryFocalLoss(float(np.mean(y==0)),0. if variant=='Weighted BCE gamma0' else 2.)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=60)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=ResidentLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed),device=DEVICE)
    losses=[];model.train()
    for epoch in range(60):
        pause_check();total=0.;count=0
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(by);count+=len(by)
        losses.append(total/count);schedule.step()
    model.eval();scaled=prep['scaler'].transform(valX).astype(np.float32)
    with torch.no_grad():q=torch.sigmoid(model(torch.from_numpy(scaled).to(DEVICE))).cpu().numpy()
    del model;gc.collect();return q,np.array(losses),time.perf_counter()-started

def cached_fit(path,X,y,valX,prep,c,variant,seed,offset,species,j,archived,v):
    key=old.fingerprint(X,y,valX,prep['selected'],metadata=dict(config=c,variant=variant,seed=seed,offset=offset,code=digest(HERE/'exp24_common.py')))
    if path.exists():
        with np.load(path) as z:
            assert str(z['key'])==key;return z['neural'].copy(),str(z['origin']),float(z['seconds'])
    pause_check();q,origin=source_cache(c,variant,species,j,offset,X,y,valX,prep,archived,v)
    if q is None:q,losses,seconds=fit_predict(X,y,valX,prep,c,variant,seed,offset);origin='NEW_FIT'
    else:losses=np.array([]);seconds=0.
    assert np.isfinite(q).all()
    old.save_npz(path,key=key,neural=q,origin=origin,seconds=seconds,losses=losses,selected=np.arange(19) if variant=='No L1 selection' else prep['selected'])
    return q,origin,seconds

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for name,h in p['code_sha256'].items():assert digest(HERE/name)==h,'Code changed: '+name
    for name,h in p['dependency_sha256'].items():assert digest(ROOT/name)==h,'Dependency changed: '+name
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path
def complete(folder):
    f=folder/'completion.json'
    if not f.exists():return False
    p=json.loads(f.read_text(encoding='utf-8'));assert p['status']=='COMPLETE'
    for name,h in p['files_sha256'].items():assert digest(folder/name)==h
    return True
