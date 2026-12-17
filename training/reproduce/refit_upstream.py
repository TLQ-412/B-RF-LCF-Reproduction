"""Refit L1 selection and RF guidance using frozen spatial index definitions."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier

ROOT=Path(__file__).resolve().parents[1]
def rf(X,y,V,seed):
    sc=StandardScaler().fit(X)
    model=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=seed)
    model.fit(sc.transform(X).astype(np.float32),y)
    return model.predict_proba(sc.transform(V).astype(np.float32))[:,1]
def selector(scaled,y,seed):
    minority=int(np.bincount(y,minlength=2).min())
    if minority<2:return np.arange(scaled.shape[1])
    fit=LogisticRegressionCV(Cs=10,cv=min(3,minority),penalty='l1',solver='liblinear',class_weight='balanced',scoring='average_precision',max_iter=3000,random_state=seed).fit(scaled,y)
    selected=np.flatnonzero(fit.coef_.ravel()!=0)
    return selected if len(selected)else np.arange(scaled.shape[1])
def refit(root,local,sp,fold,output):
    src=root/'reproduction_sources';safe=sp.replace(' ','_');d=pd.read_parquet(local/'species'/(safe+'.parquet'));X=d[[f'bio{i}.tif'for i in range(1,20)]].to_numpy(np.float32);y=d.label.to_numpy(int)
    with np.load(src/'14_tuned_spatial_extension/00_inputs/splits/origin_0_0'/safe/f'fold{fold:02d}.npz')as zz:z={k:zz[k].copy()for k in zz.files}
    out=output/safe/f'fold{fold:02d}';out.mkdir(parents=True,exist_ok=True);reports=[]
    fingerprint=hashlib.sha256(X.tobytes()+y.tobytes()+str(fold).encode()+Path(__file__).read_bytes())
    for name,value in sorted(z.items()):fingerprint.update(name.encode()+np.ascontiguousarray(value).tobytes())
    for p in sorted((src/'54_Revive_all49/00_inputs/rf_subsplits'/safe/f'fold{fold:02d}').glob('*.npz')):fingerprint.update(p.read_bytes())
    key=fingerprint.hexdigest();report_path=out/'UPSTREAM_REPORT.json'
    if report_path.exists():
        saved=json.loads(report_path.read_text())
        if saved.get('key')==key and saved.get('status')=='PASS':
            valid=all((out/name).exists() and hashlib.sha256((out/name).read_bytes()).hexdigest()==sha for name,sha in saved.get('files_sha256',{}).items())
            if valid and len(saved.get('files_sha256',{}))==3:
                print('REUSE verified upstream refits',sp,fold,flush=True);return saved
    for j,phase in enumerate(['inner0','inner1','final']):
        T=z['train'];A=T[z[f'inner{j}_fit']]if j<2 else T;seed=142+100*fold+j if j<2 else 142+fold
        sc=StandardScaler().fit(X[A]);mask=selector(sc.transform(X[A]).astype(np.float32),y[A],seed)
        with np.load(src/'17_R1_initialization_ablation/01_cases'/safe/f'fold{fold:02d}/preprocessing'/(phase+'.npz'))as old:assert np.array_equal(mask,old['selected'])
        if j<2:
            with np.load(src/'54_Revive_all49/00_inputs/rf_subsplits'/safe/f'fold{fold:02d}'/(phase+'.npz'))as zz:s={k:zz[k].copy()for k in zz.files}
            assert np.array_equal(s['a'],A);q=np.full(len(A),np.nan)
            for k in range(int(s['n_sub'])):
                fit=s[f'sub{k}_fit'];val=s[f'sub{k}_val'];q[val]=rf(X[A[fit]],y[A[fit]],X[A[val]],int(s['rf_seed0'])+k)
        else:
            q=np.full(len(T),np.nan)
            for k in [0,1]:
                fit=z[f'inner{k}_fit'];val=z[f'inner{k}_val'];q[val]=rf(X[T[fit]],y[T[fit]],X[T[val]],142+100*fold+k)
        with np.load(src/'54_Revive_all49/02_shared'/safe/f'fold{fold:02d}/rf_guidance'/(phase+'.npz'))as old:expected=old['probability']
        delta=float(np.abs(q-expected).max());report=dict(phase=phase,selected=mask.tolist(),rf_max_abs_difference=delta,rf_bitwise_equal=bool(np.array_equal(q,expected)),rf_float32_equal=bool(np.array_equal(q.astype(np.float32),expected.astype(np.float32))),selector_equal=True)
        reports.append(report);np.savez_compressed(out/(phase+'.npz'),selected=mask,probability=q,mean=sc.mean_,scale=sc.scale_,var=sc.var_)
        print(sp,fold,report,flush=True)
    report=dict(species=sp,fold=fold,key=key,status='PASS'if all(r['rf_max_abs_difference']<=1e-14 and r['rf_float32_equal']for r in reports)else 'DIFFERENT',files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in out.glob('*.npz')},rf_float64_tolerance=1e-14,reason='Parallel forest probability reductions may differ at floating-point roundoff; neural guidance is cast to float32 by the original trainer and must match exactly.',phases=reports)
    (out/'UPSTREAM_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf8');return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--local-inputs',type=Path,required=True);p.add_argument('--species',required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=refit(ROOT,a.local_inputs,a.species,a.fold,a.output)
    if r['status']!='PASS':raise SystemExit(2)
