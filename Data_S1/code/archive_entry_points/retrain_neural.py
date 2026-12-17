"""Resumeable retraining of the final model's neural fits from reconstructed inputs.

The frozen RF guidance and preprocessing records are explicit upstream artifacts.
Use this entry point to rerun actual optimization, rather than to replay scores.
"""
from pathlib import Path
import argparse,json,sys,time,hashlib,os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(name,'1')
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--local-inputs',type=Path,required=True);p.add_argument('--species',nargs='+');p.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,4]);p.add_argument('--variants',nargs='+',default=['Full','NoL1','NoConv','NoTransformer','BCE']);p.add_argument('--phases',nargs='+',default=['inner0','inner1','final']);p.add_argument('--offsets',type=int,nargs='+',default=[0,1000,2000]);p.add_argument('--output',type=Path,default=ROOT/'retraining_output');p.add_argument('--refit-upstream',action='store_true');a=p.parse_args()
    sys.path.insert(0,str(ROOT/'code_original/74_QK_normalized_attention'))
    import exp74_common as c
    # Historical wallclock deadlines and scheduler pause paths are not part of the
    # statistical recipe. The portable runner uses its own output PAUSE.flag.
    def check_pause():
        if (a.output/'PAUSE.flag').exists():raise RuntimeError('Pause requested; completed fit files retained')
    c.pause_check=check_pause
    source=ROOT/'reproduction_sources';roster=pd.read_csv(ROOT/'data/species_manifest.csv').species_name.tolist()
    species=a.species or roster
    if not set(species)<=set(roster):raise ValueError('Species outside the frozen roster')
    if not set(a.variants)<=set(c.VARIANTS):raise ValueError('Unknown ablation variant')
    for sp in species:
        safe=sp.replace(' ','_');data=pd.read_parquet(a.local_inputs/'species'/(safe+'.parquet'));X=data[[f'bio{i}.tif' for i in range(1,20)]].to_numpy(np.float32);y=data.label.to_numpy(int)
        for fold in a.folds:
            if a.refit_upstream:
                from refit_upstream import refit
                upstream=refit(ROOT,a.local_inputs,sp,fold,a.output/'upstream')
                if upstream['status']!='PASS':raise ValueError('Upstream refit differs from original records; inspect UPSTREAM_REPORT.json')
            with np.load(source/'14_tuned_spatial_extension/00_inputs/splits/origin_0_0'/safe/f'fold{fold:02d}.npz')as z:splits={k:z[k].copy()for k in z.files}
            for phase in a.phases:
                j=int(phase[-1])if phase.startswith('inner')else 2;train=splits['train']
                A=train[splits[f'inner{j}_fit']]if j<2 else train;V=train[splits[f'inner{j}_val']]if j<2 else splits['test'];seed=142+100*fold+j if j<2 else 142+fold
                with np.load(source/'17_R1_initialization_ablation/01_cases'/safe/f'fold{fold:02d}/preprocessing'/(phase+'.npz'))as z:pre_meta={k:z[k].copy()for k in z.files}
                scaler=StandardScaler().fit(X[A]);assert np.allclose(scaler.mean_,pre_meta['mean'],atol=1e-12,rtol=0);assert np.allclose(scaler.scale_,pre_meta['scale'],atol=1e-12,rtol=0)
                prep=dict(scaler=scaler,scaled=scaler.transform(X[A]).astype(np.float32),selected=pre_meta['selected'])
                knots=np.quantile(prep['scaled'],np.linspace(0,1,5),axis=0).T.astype(np.float32)
                with np.load(source/'54_Revive_all49/02_shared'/safe/f'fold{fold:02d}/rf_guidance'/(phase+'.npz'))as z:
                    guide=z['probability'].copy();assert np.array_equal(z['fit_pool'],A);assert np.array_equal(z['excluded_validation'],V)
                if a.refit_upstream:
                    with np.load(a.output/'upstream'/safe/f'fold{fold:02d}'/(phase+'.npz'))as fresh:
                        prep['selected']=fresh['selected'].copy();guide=fresh['probability'].copy()
                for variant in a.variants:
                    mask=np.arange(19)if variant=='NoL1'else prep['selected']
                    for offset in a.offsets:
                        check_pause();dst=a.output/safe/f'fold{fold:02d}'/variant/f'offset{offset}'/(phase+'.npz');dst.parent.mkdir(parents=True,exist_ok=True)
                        signature=hashlib.sha256()
                        for value in [X[A],y[A],X[V],mask,guide,knots]:
                            value=np.ascontiguousarray(value);signature.update(str(value.dtype).encode());signature.update(str(value.shape).encode());signature.update(value.tobytes())
                        signature.update(json.dumps(dict(seed=seed,offset=offset,variant=variant,epochs=60),sort_keys=True).encode())
                        for code in ['74_QK_normalized_attention/exp74_common.py','72_Nested_correlation_order/exp72_common.py','61_EMA_joint_ablation/exp61_common.py','56_Joint_complete_ablation/exp56_common.py','51_Ordered_optimization/exp51_common.py']:
                            signature.update((ROOT/'code_original'/code).read_bytes())
                        key=signature.hexdigest()
                        if dst.exists():
                            with np.load(dst)as saved:
                                if 'key'not in saved or str(saved['key'])!=key:raise ValueError('Checkpoint inputs/configuration differ; choose a fresh --output directory: '+str(dst))
                            print('REUSE',str(dst),flush=True);continue
                        qe,ql,losses,seconds,parameters,updates=c.fit_predict(X[A],y[A],X[V],prep,mask,variant,seed,offset,guide,knots)
                        tmp=dst.with_suffix('.tmp.npz');np.savez_compressed(tmp,key=key,q_ema=qe,q_endpoint=ql,losses=losses,selected=mask,seconds=seconds,parameters=parameters,ema_updates=updates);tmp.replace(dst)
                        print('TRAINED',sp,fold,phase,variant,offset,round(seconds,2),flush=True)
    print('REQUESTED NEURAL FITS COMPLETE',flush=True)
if __name__=='__main__':main()
