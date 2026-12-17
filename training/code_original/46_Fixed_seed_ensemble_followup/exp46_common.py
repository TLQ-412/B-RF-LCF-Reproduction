from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'45_Training_inference_gap'))
import exp45_common as parent
from exp45_worker import score_predictions
core=parent.core;old=parent.old;np=parent.np;pd=parent.pd;torch=parent.torch
atomic_json=parent.atomic_json;digest=parent.digest;metric_scores=parent.metric_scores;OFFSETS=parent.OFFSETS;VARIANTS=parent.VARIANTS
SPECS=[dict(**parent.BASE_TRAIN,model_id=f'{mode}_W{int(w*100)}',mode=mode,weight=w) for mode in ['Single','SeedMean'] for w in [.5,.75]]
BASE=next(s for s in SPECS if s['mode']=='Single' and s['weight']==.5)
FIXED=next(s for s in SPECS if s['mode']=='SeedMean' and s['weight']==.75)
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Cached inputs and completed species retained')
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256'];return p
def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for r in m[m.Species.eq(species)].itertuples():assert digest(ROOT/r.Path)==r.SHA256,r.Path
def complete(folder):return parent.complete(folder)
def cached_raw(species,j,offset,X,y,V,mask,variant):
    signature=parent.recipe(FIXED,variant);key=old.fingerprint(X,y,V,mask,metadata=dict(signature=signature,seed=142+j,offset=offset,code=digest(__file__)))
    path=HERE/'02_shared'/species.replace(' ','_')/'nn'/f'j{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key and np.array_equal(z['mask'],mask);return z['q'].copy(),str(z['source_origin']),path
    q,origin=parent.legacy_nn(species,j,offset,X,y,V,mask,FIXED,variant)
    if q is None:raise RuntimeError(f'Missing exact pure-Focal cache: {species}/{j}/{offset}/{variant}; no automatic retraining')
    assert q.shape==(len(V),) and np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
    old.save_npz(path,key=key,q=q,mask=mask,source_origin=origin,signature=json.dumps(signature,sort_keys=True));return q,origin,path
