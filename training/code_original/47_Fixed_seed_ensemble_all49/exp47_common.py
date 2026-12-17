from pathlib import Path
import os,sys,json,time,gc
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'46_Fixed_seed_ensemble_followup'))
import exp46_common as parent
np=parent.np;pd=parent.pd;atomic_json=parent.atomic_json;digest=parent.digest;OFFSETS=parent.OFFSETS
old=parent.old
MAIN='B-R-LCF SeedMean W75';COMPARATORS=['RF','L-Conformer SeedMean','GAM','Equal3 SeedMean','Weighted3 SeedMean']
VARIANTS=['No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0']
OLD='Previous Single W50';CONTROL='SeedMean W50';MODELS=[MAIN]+COMPARATORS+VARIANTS+[OLD,CONTROL]
PRIMARY=list(old.METRICS);EXTRA=list(old.EXTRA_METRICS)
class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed species/fold outputs retained')
def complete(folder):return parent.complete(folder)
def protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,n
    assert digest(HERE/'00_inputs/case_manifest.csv')==p['case_manifest_sha256'];return p
def source_folder(species,fold,directory):return ROOT/directory/'01_cases'/species.replace(' ','_')/f'fold{fold:02d}'
def source_paths(species,fold):
    result=[]
    for directory in ['26_fixed_combination_all49','27_matched_combination_ablation']:
        folder=source_folder(species,fold,directory)
        for name in ['completion.json','training_oof.parquet','predictions.parquet','metrics.csv','fit_audit.csv','selection.json']:result.append(folder/name)
    return result
def verify_case(species,fold):
    m=pd.read_csv(HERE/'00_inputs/case_manifest.csv');r=m[m.Species.eq(species)&m.Fold.eq(fold)].iloc[0]
    for name,h in json.loads(r.Sources_JSON).items():assert digest(ROOT/name)==h,name
def probability(x):
    x=np.asarray(x,float);assert np.isfinite(x).all() and x.min()>=-1e-12 and x.max()<=1+1e-12
    return np.clip(x,0.,1.)
def read_sources(species,fold):
    folders=[source_folder(species,fold,d) for d in ['26_fixed_combination_all49','27_matched_combination_ablation']]
    raw=[];audit=[]
    for name in ['training_oof.parquet','predictions.parquet']:
        a=pd.read_parquet(folders[0]/name);b=pd.read_parquet(folders[1]/name)
        assert set(a.Init_Offset)==set(OFFSETS) and set(b.Init_Offset)==set(OFFSETS)
        assert not a.duplicated(['Stable_Sample_ID','Init_Offset']).any() and not b.duplicated(['Stable_Sample_ID','Init_Offset']).any()
        ids=a[a.Init_Offset.eq(0)].Stable_Sample_ID.to_numpy();parts=[]
        for offset in OFFSETS:
            aa=a[a.Init_Offset.eq(offset)].set_index('Stable_Sample_ID');bb=b[b.Init_Offset.eq(offset)].set_index('Stable_Sample_ID')
            assert set(aa.index)==set(ids)==set(bb.index);aa=aa.loc[ids];bb=bb.loc[ids]
            assert np.array_equal(aa.Observed,bb.Observed) and np.array_equal(aa['B-RF-LCF'],bb['B-RF-LCF'])
            if 'Inner_Fold' in aa:assert np.array_equal(aa.Inner_Fold,bb.Inner_Fold)
            rf=probability(aa.RF);nn=probability(aa['L-Conformer']);gam=probability(aa.GAM)
            assert np.allclose(.5*(rf+nn),aa['B-RF-LCF'],rtol=0,atol=1e-14)
            part=dict(RF=rf,NN=nn,GAM=gam)
            for variant in VARIANTS:
                recovered=2*bb[variant].to_numpy()-rf;part[variant]=probability(recovered)
                assert np.allclose(.5*(rf+part[variant]),bb[variant],rtol=0,atol=1e-14)
            parts.append(part)
        labels=a[a.Init_Offset.eq(0)].set_index('Stable_Sample_ID').loc[ids].Observed.to_numpy(int)
        for offset in OFFSETS:
            aa=a[a.Init_Offset.eq(offset)].set_index('Stable_Sample_ID').loc[ids];assert np.array_equal(aa.Observed,labels)
            if 'Inner_Fold' in aa:assert np.array_equal(aa.Inner_Fold,a[a.Init_Offset.eq(0)].set_index('Stable_Sample_ID').loc[ids].Inner_Fold)
        means={k:np.mean([part[k] for part in parts],axis=0) for k in parts[0]}
        meta=pd.DataFrame(dict(Stable_Sample_ID=ids,Observed=labels))
        if 'Inner_Fold' in a:meta['Inner_Fold']=a[a.Init_Offset.eq(0)].set_index('Stable_Sample_ID').loc[ids].Inner_Fold.to_numpy()
        raw.append((meta,means))
        audit.append(dict(Species=species,Fold=fold,Source=name,N_Samples=len(ids),Members=3,RF_Identical=all(np.array_equal(parts[0]['RF'],x['RF']) for x in parts[1:]),GAM_Identical=all(np.array_equal(parts[0]['GAM'],x['GAM']) for x in parts[1:]),Full_Source_Equality=True,Recovered_Mapped_NN=True))
    assert not set(raw[0][0].Stable_Sample_ID)&set(raw[1][0].Stable_Sample_ID)
    return raw[0],raw[1],audit
def build_probabilities(y_train,train,test):
    # No test labels enter weight selection or predictions.
    weights=old.select_three_model_weights(y_train,train['RF'],train['NN'],train['GAM'])
    def make(b):
        r,n,g=b['RF'],b['NN'],b['GAM'];out={MAIN:.25*r+.75*n,'RF':r,'L-Conformer SeedMean':n,'GAM':g,'Equal3 SeedMean':(r+n+g)/3,'Weighted3 SeedMean':weights['rf']*r+weights['lc']*n+weights['gam']*g,CONTROL:.5*(r+n)}
        for v in VARIANTS:out[v]=.25*r+.75*b[v]
        return {k:probability(v) for k,v in out.items()}
    return make(train),make(test),weights
