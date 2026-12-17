"""Train and assess all five model configurations of one full spatial fold."""
from pathlib import Path
import argparse,json,subprocess,sys,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--species',required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--local-inputs',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    status=a.output/'STATUS.json'
    def state(stage,**kw):status.write_text(json.dumps(dict(stage=stage,species=a.species,fold=a.fold,**kw),indent=2),encoding='utf8')
    state('TRAINING',expected_fits=45,started=time.time())
    args=[sys.executable,str(ROOT/'reproduce/retrain_neural.py'),'--local-inputs',str(a.local_inputs),'--species',a.species,'--folds',str(a.fold),'--output',str(a.output/'fits'),'--refit-upstream']
    result=subprocess.run(args)
    if result.returncode:state('TRAINING_FAILED',returncode=result.returncode);raise SystemExit(result.returncode)
    sys.path.insert(0,str(ROOT/'code_original/74_QK_normalized_attention'));import exp74_common as c
    from refit_upstream import rf
    from verify_all import metrics,threshold
    source=ROOT/'reproduction_sources';safe=a.species.replace(' ','_');data=pd.read_parquet(a.local_inputs/'species'/(safe+'.parquet'));X=data[[f'bio{i}.tif'for i in range(1,20)]].to_numpy(np.float32);y=data.label.to_numpy(int)
    with np.load(source/'14_tuned_spatial_extension/00_inputs/splits/origin_0_0'/safe/f'fold{a.fold:02d}.npz')as zz:z={k:zz[k].copy()for k in zz.files}
    T=z['train'];V=z['test'];rf_test=rf(X[T],y[T],X[V],142+a.fold)
    with np.load(a.output/'fits/upstream'/safe/f'fold{a.fold:02d}/final.npz')as zz:rf_oof=zz['probability'].copy()
    expected_dir=source/'74_QK_normalized_attention/01_cases'/safe/f'fold{a.fold:02d}';te=pd.read_parquet(expected_dir/'predictions.parquet');tr=pd.read_parquet(expected_dir/'training_oof.parquet');saved=pd.read_csv(expected_dir/'metrics.csv',float_precision='round_trip').set_index('Model');rows=[]
    for variant in ['Full','NoL1','NoConv','NoTransformer','BCE']:
        oof=np.full((3,len(T)),np.nan);test=np.full((3,len(V)),np.nan)
        for phase in ['inner0','inner1','final']:
            k=int(phase[-1])if phase.startswith('inner')else 2;A=T[z[f'inner{k}_fit']]if k<2 else T
            for i,offset in enumerate([0,1000,2000]):
                with np.load(a.output/'fits'/safe/f'fold{a.fold:02d}'/variant/f'offset{offset}'/(phase+'.npz'))as zz:q=zz['q_ema'].copy()
                mapped=c.prior.mapped(q,y[A],variant)
                if k==2:test[i]=mapped
                else:oof[i,z[f'inner{k}_val']]=mapped
        train=.5*(rf_oof+oof.mean(axis=0));pred=.5*(rf_test+test.mean(axis=0));name='QKNorm74 | '+variant;t=threshold(y[T],train);m=metrics(y[V],pred,t)
        delta=float(np.abs(pred-te[name].to_numpy()).max());train_delta=float(np.abs(train-tr[name].to_numpy()).max());metric_delta=max(abs(m[k]-saved.loc[name,k])for k in m)
        rows.append(dict(Variant=variant,Prediction_MaxDiff=delta,TrainingOOF_MaxDiff=train_delta,Threshold_Diff=abs(t-saved.loc[name,'Threshold']),Metric_MaxDiff=metric_delta,**m))
    pd.DataFrame(rows).to_csv(a.output/'FIVE_VARIANT_RETRAIN_CHECK.csv',index=False)
    passed=all(r['Prediction_MaxDiff']<=1e-8 and r['TrainingOOF_MaxDiff']<=1e-8 and r['Metric_MaxDiff']<=1e-8 and r['Threshold_Diff']<=1e-8 for r in rows)
    state('PASS'if passed else 'DIFFERENT',completed_fits=45,configurations=5,checks=rows,tolerance=1e-8,scope='One species, one complete outer fold; freshly fitted L1 and RF guidance, all three stages and three initializations. Other49-species/folds and baseline training are separate qualifications.')
    if not passed:raise SystemExit(2)
if __name__=='__main__':main()
