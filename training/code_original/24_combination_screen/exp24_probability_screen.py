from pathlib import Path
from datetime import datetime
import numpy as np,pandas as pd,json,hashlib
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss
ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent/'01_probability_screen';OUT.mkdir(exist_ok=True)
def posterior(q,alpha,gamma=2.):
    q=np.clip(np.asarray(q,dtype=np.float64),1e-7,1-1e-7)
    hp=(1-q)**gamma/q-gamma*(1-q)**(gamma-1)*np.log(q) if gamma else 1/q
    hn=q**gamma/(1-q)-gamma*q**(gamma-1)*np.log1p(-q) if gamma else 1/(1-q)
    return (1-alpha)*hn/(alpha*hp+(1-alpha)*hn)
def main():
    protocol19=json.loads((ROOT/'19_targeted_component_development/PROTOCOL.json').read_text(encoding='utf-8'));species=protocol19['development_species']
    names19=[c['id'] for c in protocol19['configurations']]
    names21=['FeatureSlopes','GroupedDecay','FeatureSlopes_GroupedDecay']
    plans=[('19_targeted_component_development',n,n) for n in names19]+[('21_literature_microtuning',n,n) for n in names21]+[('23_fusion_loss_YeoJohnson','Neural_YeoJohnson','Neural_YeoJohnson')]
    # Freeze exactly this cached exploratory screen before computing its labeled validation scores.
    frozen=dict(created=datetime.now().astimezone().isoformat(timespec='seconds'),species=species,candidates=plans,mapping='Weighted binary pure-Focal conditional-risk stationary posterior, alpha from current fit labels, gamma2; no learned parameters',outputs=['Raw','LossDerivedPosterior'],selection_scope='Only existing inner-validation predictions; no outer scores or p-values',notes='15 mappings are exploratory candidates, not independent confirmation. Excludes hybrid-fusion loss and residual models. PB label probability, not ecological occurrence probability.')
    (OUT/'SCREEN_PROTOCOL.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
    # Independent algebra checks: monotonicity, gamma0 inverse-class-weighting, and numerical minimizers.
    grid=np.linspace(1e-6,1-1e-6,10001)
    for alpha in [.2,.5,.9]:
        assert np.all(np.diff(posterior(grid,alpha))>0)
        inverse=(1-alpha)*grid/(alpha*(1-grid)+(1-alpha)*grid)
        assert np.allclose(posterior(grid,alpha,0),inverse,rtol=0,atol=1e-14)
        for eta in [.02,.1,.4,.8]:
            def risk(q):return -alpha*eta*(1-q)**2*np.log(q)-(1-alpha)*(1-eta)*q**2*np.log1p(-q)
            q=minimize_scalar(risk,bounds=(1e-6,1-1e-6),method='bounded',options={'xatol':1e-12}).x
            assert abs(float(posterior(q,alpha))-eta)<1e-6
    rows=[];source_manifest={}
    for sp in species:
        safe=sp.replace(' ','_');data=pd.read_parquet(ROOT/'14_tuned_spatial_extension/00_inputs'/(safe+'.parquet'))
        with np.load(ROOT/'14_tuned_spatial_extension/00_inputs/splits/origin_0_0'/safe/'fold00.npz') as z:
            train=data.iloc[z['train']].reset_index(drop=True)
            alphas={j:float((train.iloc[z[f'inner{j}_fit']].label==0).mean()) for j in range(2)}
        loaded={}
        for folder,name,label in plans:
            if folder not in loaded:
                path=ROOT/folder/'01_cases'/('stage1' if folder.startswith('21') else 'development' if folder.startswith('23') else '')/safe/('inner_validation_predictions.parquet' if folder.startswith('19') else 'inner_predictions.parquet')
                loaded[folder]=pd.read_parquet(path);source_manifest[str(path.relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(path.read_bytes()).hexdigest()
            d=loaded[folder];d=d[d.Configuration.eq(name)]
            if 'Variant' in d:d=d[d.Variant.eq('Full')]
            assert len(d)>0,(folder,name)
            for (j,offset),g in d.groupby(['Inner_Fold','Init_Offset']):
                q=g.Neural.to_numpy();rf=g.RF.to_numpy();y=g.Observed.to_numpy();new=posterior(q,alphas[j])
                for variant,nn in [('Raw',q),('LossDerivedPosterior',new)]:
                    p=.5*rf+.5*nn
                    rows.append(dict(Species=sp,Candidate=label,Variant=variant,Inner_Fold=int(j),Init_Offset=int(offset),Alpha=alphas[j],AP_Fused=float(average_precision_score(y,p)),ROC_Fused=float(roc_auc_score(y,p)),Brier_Fused=float(brier_score_loss(y,p)),Logloss_Fused=float(log_loss(y,np.clip(p,1e-7,1-1e-7))),AP_Neural=float(average_precision_score(y,nn)),Mean_Neural=float(nn.mean()),Clipped_Input_Rate=float(((q<1e-7)|(q>1-1e-7)).mean())))
    f=pd.DataFrame(rows);f.to_csv(OUT/'fold_metrics.csv',index=False)
    s=f.groupby(['Species','Candidate','Variant'],as_index=False)[['AP_Fused','ROC_Fused','Brier_Fused','Logloss_Fused','AP_Neural','Mean_Neural','Clipped_Input_Rate']].mean();s.to_csv(OUT/'species_metrics.csv',index=False)
    m=s.groupby(['Candidate','Variant']).mean(numeric_only=True);m.to_csv(OUT/'macro_metrics.csv')
    baseline=s[(s.Candidate=='Full_R1')&(s.Variant=='Raw')].set_index('Species');summary=[]
    for (candidate,variant),g in s.groupby(['Candidate','Variant']):
        g=g.set_index('Species');d=g.AP_Fused-baseline.AP_Fused
        summary.append(dict(Candidate=candidate,Variant=variant,AP=float(g.AP_Fused.mean()),AP_Delta=float(d.mean()),AP_Wins=int((d>0).sum()),ROC=float(g.ROC_Fused.mean()),Brier=float(g.Brier_Fused.mean()),Logloss=float(g.Logloss_Fused.mean())))
    summary=pd.DataFrame(summary).sort_values('AP',ascending=False);summary.to_csv(OUT/'screen_summary.csv',index=False)
    (OUT/'SOURCE_SHA256.json').write_text(json.dumps(source_manifest,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
if __name__=='__main__':main()
