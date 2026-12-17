from pathlib import Path
import sys,json,time,gc,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'30_component_refinement'))
import exp30_common as previous
core=previous.core;old=previous.old
import numpy as np,pandas as pd,torch
atomic_json=previous.atomic_json;digest=previous.digest;OFFSETS=previous.OFFSETS
BASE='Current_CLS';FULL='MeanFull';NO_L1='Mean_NoL1';NO_TR='Mean_NoTransformer'
PLANS={BASE:dict(readout='cls',variant='Full'),FULL:dict(readout='mean',variant='Full'),NO_L1:dict(readout='mean',variant='No L1 selection'),NO_TR:dict(readout='mean',variant='No Transformer'), 'Mean_NoConv':dict(readout='mean',variant='No local convolution'),'Mean_BCE':dict(readout='mean',variant='Weighted BCE gamma0')}

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed fits retained; unfinished fit restarts')
previous.pause_check=pause_check

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    previous.read_protocol()
    for name,h in p['code_sha256'].items():assert digest(HERE/name)==h,'Code changed: '+name
    assert digest(HERE/'00_inputs/source_manifest.csv')==p['source_manifest_sha256']
    return p

def verify_sources(species):
    m=pd.read_csv(HERE/'00_inputs/source_manifest.csv')
    for row in m[m.Species.eq(species)].itertuples():assert digest(ROOT/row.Path)==row.SHA256,row.Path

def complete(folder):return previous.complete(folder)

def identity_key(X,y,V,selected,readout,variant,j,offset,code):
    identity=dict(readout='no_attention_mean' if variant=='No Transformer' else readout,conv=variant!='No local convolution',attention=variant!='No Transformer',gamma=0. if variant=='Weighted BCE gamma0' else 2.,seed=142+j,offset=offset,code=code)
    return old.fingerprint(X,y,V,selected,metadata=identity)

def old30_cache(species,j,offset,X,y,V,selected,readout,variant):
    key=identity_key(X,y,V,selected,readout,variant,j,offset,digest(ROOT/'30_component_refinement/exp30_common.py'))
    path=ROOT/'30_component_refinement/02_shared'/species.replace(' ','_')/'nn'/f'inner{j}_offset{offset}'/(key+'.npz')
    if not path.exists():return None,None
    with np.load(path) as z:
        assert str(z['key'])==key and np.array_equal(z['selected'],selected)
        return z['neural'].copy(),'REUSE30:'+str(path.relative_to(ROOT))

def cached_fit(X,y,V,prep,readout,variant,j,offset,species):
    selected=np.arange(19) if variant=='No L1 selection' else prep['selected']
    key=identity_key(X,y,V,selected,readout,variant,j,offset,digest(HERE/'exp33_common.py'))
    path=HERE/'02_shared'/species.replace(' ','_')/f'inner{j}_offset{offset}'/(key+'.npz')
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['neural'].copy(),'REUSE_SHARED',0.
    pause_check();q,origin=old30_cache(species,j,offset,X,y,V,selected,readout,variant)
    if q is None:q,origin=previous.archived_fit(species,j,offset,X,y,V,selected,readout,variant)
    if q is None:q,losses,seconds,unused=previous.fit_predict(X,y,V,prep,readout,variant,142+j,offset);origin='NEW_FIT'
    else:losses=np.array([]);seconds=0.
    assert q.shape==(len(V),) and np.isfinite(q).all()
    old.save_npz(path,key=key,selected=selected,neural=q,origin=origin,seconds=seconds,losses=losses)
    return q,origin,seconds
