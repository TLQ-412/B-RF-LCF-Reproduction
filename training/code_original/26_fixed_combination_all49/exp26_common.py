from pathlib import Path
import os,sys,json,time,gc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'24_combination_screen'))
import exp24_common as core
import numpy as np,pandas as pd,torch
old=core.old;digest=core.digest;atomic_json=core.atomic_json
OFFSETS=[0,1000,2000];CONFIG=dict(id='H2_STD_SLOPES',heads=2,yeo=False,slopes=True)
MAIN='B-RF-LCF';ORIGINAL='Original R1 Raw';MAPPED_ORIGINAL='Original R1 PosteriorMap'
PRIMARY=list(old.METRICS);EXTRA=list(old.EXTRA_METRICS)
COMPARATORS=[m for m in old.COMPARISON_MODELS if m!=MAIN]
MODELS=list(old.COMPARISON_MODELS)+[ORIGINAL,MAPPED_ORIGINAL,'New Structure Raw','New Neural Raw']

def pause_check():
    if (HERE/'PAUSE.flag').exists():raise core.Paused('Completed individual fits retained; unfinished fit restarts')
core.pause_check=pause_check

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for name,h in p['code_sha256'].items():assert digest(HERE/name)==h,'Code changed: '+name
    for name,h in p['dependency_sha256'].items():assert digest(ROOT/name)==h,'Dependency changed: '+name
    assert digest(HERE/'00_inputs/case_manifest.csv')==p['case_manifest_sha256']
    return p

def complete(folder):return core.complete(folder)

def load_case(species,fold):
    read_protocol();manifest=pd.read_csv(HERE/'00_inputs/case_manifest.csv')
    row=manifest[manifest.Species.eq(species)&manifest.Fold.eq(fold)].iloc[0]
    for name,h in json.loads(row.Sources_JSON).items():assert digest(ROOT/name)==h,name
    safe=species.replace(' ','_');inputs=ROOT/'14_tuned_spatial_extension/00_inputs'
    data=pd.read_parquet(inputs/(safe+'.parquet'))
    with np.load(inputs/'splits/origin_0_0'/safe/f'fold{fold:02d}.npz') as z:splits={k:z[k].copy() for k in z.files}
    archive=ROOT/'17_R1_initialization_ablation/01_cases'/safe/f'fold{fold:02d}'
    op=pd.read_parquet(archive/'training_oof.parquet');tp=pd.read_parquet(archive/'predictions.parquet')
    trains={o:op[op.Init_Offset.eq(o)].set_index('Stable_Sample_ID').loc[data.iloc[splits['train']].Stable_Sample_ID].reset_index() for o in OFFSETS}
    tests={o:tp[tp.Init_Offset.eq(o)].set_index('Stable_Sample_ID').loc[data.iloc[splits['test']].Stable_Sample_ID].reset_index() for o in OFFSETS}
    for o in OFFSETS:
        assert np.array_equal(trains[o].Observed.to_numpy(),data.iloc[splits['train']].label.to_numpy())
        assert np.array_equal(tests[o].Observed.to_numpy(),data.iloc[splits['test']].label.to_numpy())
    return data,splits,trains,tests

def prep_features(X,y,seed,path):
    # Path always points to an existing, manifest-verified original17 preprocessor;
    # the original function validates its X/y/seed key before returning it.
    assert path.exists()
    return old.prepare_features(X,y,seed,path)

def archived_combo_path(species,fold,phase,offset):
    if fold!=0 or not phase.startswith('inner'):return None
    safe=species.replace(' ','_');name=f'{phase}_offset{offset}.npz'
    for root,stage in [('24_combination_screen','factorial'),('25_fixed_combination_replication','confirmation')]:
        path=ROOT/root/'03_cases'/stage/safe/'fit_checkpoints/H2_STD_SLOPES/Full'/name
        if path.exists():return path
    return None

def phase_prediction(path,X,y,valX,prep,seed,offset,species,fold,phase):
    training_hash=digest(ROOT/'24_combination_screen/exp24_common.py')
    key=old.fingerprint(X,y,valX,prep['selected'],metadata=dict(config=CONFIG,variant='Full',seed=seed,offset=offset,code=training_hash))
    if path.exists():
        with np.load(path) as z:
            assert str(z['key'])==key and np.array_equal(z['selected'],prep['selected'])
            return z['neural'].copy(),str(z['origin']),float(z['seconds'])
    pause_check();source=archived_combo_path(species,fold,phase,offset)
    if source is not None:
        with np.load(source) as z:
            assert str(z['key'])==key and np.array_equal(z['selected'],prep['selected'])
            q=z['neural'].copy()
        origin='REUSE:'+str(source.relative_to(ROOT));seconds=0.;losses=np.array([])
    else:
        q,losses,seconds=core.fit_predict(X,y,valX,prep,CONFIG,'Full',seed,offset);origin='NEW_FIT'
    assert q.shape==(len(valX),) and np.isfinite(q).all()
    old.save_npz(path,key=key,neural=q,selected=prep['selected'],origin=origin,seconds=seconds,losses=losses)
    return q,origin,seconds

def mapped(q,labels):return core.posterior(q,float((labels==0).mean()),2.)

def prediction_sets(rf,gam,q,mq,oldq,oldmq,oldfull,weights):
    result=old.model_probabilities(rf,mq,gam,weights)
    result[ORIGINAL]=oldfull
    result[MAPPED_ORIGINAL]=.5*rf+.5*oldmq
    result['New Structure Raw']=.5*rf+.5*q
    result['New Neural Raw']=q
    assert set(result)==set(MODELS)
    return result
