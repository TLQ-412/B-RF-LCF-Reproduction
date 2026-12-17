"""Verify published numerical results from archived, per-observation predictions."""
from pathlib import Path
import argparse,hashlib,json,warnings
import numpy as np,pandas as pd
from scipy.stats import wilcoxon,friedmanchisquare
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,brier_score_loss,log_loss,confusion_matrix,roc_curve

M=['PR_AUC','ROC_AUC','TSS','F1','Brier_Score','Log_Loss']
CORE=['RF','L-Conformer','B-RF-LCF','GAM','Equal3','Weighted3']
VAR=['Full','NoL1','NoConv','NoTransformer','BCE']
MAP={'QKNorm74 | Full':'B-RF-LCF','L-Conformer SeedMean':'L-Conformer','Equal3 SeedMean':'Equal3','Weighted3 SeedMean':'Weighted3'}
def read(p):return pd.read_csv(p,float_precision='round_trip')
def threshold(y,p):
    fpr,tpr,t=roc_curve(y,p);ix=np.isfinite(t);return float(t[ix][np.argmax((tpr-fpr)[ix])])
def curve(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);rows=[];ece=0.
    for i,ix in enumerate(np.array_split(np.argsort(p,kind='mergesort'),min(10,len(p)))):
        a=float(p[ix].mean());b=float(y[ix].mean());gap=abs(a-b);ece+=len(ix)/len(p)*gap
        rows.append(dict(Bin=i+1,N=len(ix),Mean_Predicted=a,Observed_Rate=b,Absolute_Gap=gap))
    return ece,pd.DataFrame(rows)
def metrics(y,p,t=.5):
    y=np.asarray(y,int);p=np.asarray(p);both=len(np.unique(y))==2
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(PR_AUC=float(average_precision_score(y,p)) if both else np.nan,
        ROC_AUC=float(roc_auc_score(y,p)) if both else np.nan,
        TSS=float(tp/(tp+fn)+tn/(tn+fp)-1) if both else np.nan,
        F1=float(f1_score(y,p>=t)) if both else np.nan,
        Brier_Score=float(brier_score_loss(y,p)),
        Log_Loss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])))
def bootstrap(v):
    x=np.asarray(v,float);x=x[np.isfinite(x)]
    if not len(x):return dict(Mean=np.nan,CI95_Low=np.nan,CI95_High=np.nan,N=0)
    b=x[np.random.default_rng(142).integers(0,len(x),(5000,len(x)))].mean(axis=1)
    lo,hi=np.quantile(b,[.025,.975]);return dict(Mean=float(x.mean()),CI95_Low=float(lo),CI95_High=float(hi),N=len(x))
def pv(d):
    d=np.asarray(d,float);d=d[np.isfinite(d)]
    return float(wilcoxon(d,zero_method='pratt',alternative='two-sided').pvalue) if len(d)>=3 and np.any(d) else (1. if len(d)>=3 else np.nan)
def stats(f):
    s=f.groupby(['Species','Model'])[M].mean().reset_index();means=[];tests=[];fried=[]
    for model,g in s.groupby('Model'):
        for metric in M:means.append(dict(Model=model,Metric=metric,**bootstrap(g[metric])))
    for metric in M:
        w=s.pivot(index='Species',columns='Model',values=metric);v=w.dropna()
        if len(v)>=3 and len(v.columns)>=3:
            statistic,p=friedmanchisquare(*[v[x].to_numpy() for x in v]);fried.append(dict(Metric=metric,N=len(v),Statistic=statistic,P=p))
        for other in w.columns:
            if other=='B-RF-LCF':continue
            d=(w['B-RF-LCF']-w[other]).dropna().to_numpy();imp=d*(-1 if metric in M[-2:] else 1);b=bootstrap(d)
            tests.append(dict(Metric=metric,Comparator=other,N_Species=len(d),Mean_Difference=b['Mean'],CI95_Low=b['CI95_Low'],CI95_High=b['CI95_High'],Improvement_Mean=imp.mean(),Wins=int((imp>0).sum()),Ties=int((imp==0).sum()),Losses=int((imp<0).sum()),P=pv(d)))
    t=pd.DataFrame(tests);t['P_Holm']=np.nan
    for _,g in t.groupby('Metric'):t.loc[g.index,'P_Holm']=multipletests(g.P,method='holm')[1]
    t['P_Holm_All']=multipletests(t.P,method='holm')[1]
    return s,pd.DataFrame(means),t,pd.DataFrame(fried)

class Audit:
    def __init__(self,root,out):
        self.root=root;self.src=root/'reproduction_sources';self.out=out;out.mkdir(parents=True,exist_ok=True);self.items=[]
    def compare(self,name,computed,expected,keys,cols=None,tolerance=1e-8):
        a=computed.copy();b=expected.copy();cols=cols or [x for x in b if x not in keys]
        assert not a.duplicated(keys).any(),(name,'computed duplicate key');assert not b.duplicated(keys).any(),(name,'expected duplicate key')
        a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index();assert a.index.equals(b.index),(name,'different row identities',len(a),len(b))
        maximum=0.
        for c in cols:
            if pd.api.types.is_numeric_dtype(b[c]) and not pd.api.types.is_bool_dtype(b[c]):
                x=pd.to_numeric(a[c]).to_numpy(float);y=pd.to_numeric(b[c]).to_numpy(float)
                assert np.array_equal(np.isnan(x),np.isnan(y)),(name,c,'missingness')
                d=np.abs(x-y);delta=float(np.nanmax(d)) if np.isfinite(d).any() else 0.;maximum=max(maximum,delta)
                assert delta<=tolerance,(name,c,delta,tolerance)
            else:assert a[c].fillna('').astype(str).equals(b[c].fillna('').astype(str)),(name,c,'different categorical values')
        computed.to_csv(self.out/(name+'.csv'),index=False)
        self.items.append(dict(check=name,status='PASS',rows=len(b),columns=cols,max_abs_difference=maximum,tolerance=tolerance))
        print('PASS',name,len(b),'maxdiff',maximum,flush=True)
    def table(self,label):return read(next((self.root/'tables').glob(label+'_*')))
    def main(self):
        f=self.table('S5');p=read(self.root/'data/Main_outer_test_predictions.csv.gz');rows=[]
        for (sp,k),g in p.groupby(['Species','Fold']):
            for r in f[(f.Species==sp)&(f.Fold==k)].itertuples():rows.append(dict(Species=sp,Fold=k,Model=r.Model,**metrics(g.Observed,g[r.Model],r.Threshold)))
        self.compare('main_prediction_metrics',pd.DataFrame(rows),f,['Species','Fold','Model'],M)
        # Use archived full-precision fold records for the published statistical arithmetic;
        # prediction-to-metric differences are separately bounded above.
        s,m,t,fr=stats(f)
        for label,d,keys in [('S1',s,['Species','Model']),('S2',t,['Metric','Comparator']),('S4',m,['Model','Metric']),('S6',fr,['Metric'])]:self.compare(label,d,self.table(label),keys)
        reliability=[];bins=[]
        for (sp,k),g in p.groupby(['Species','Fold']):
            for model in CORE:
                ece,v=curve(g.Observed,g[model]);reliability.append(dict(Species=sp,Fold=k,Model=model,ECE=ece));v=v.assign(Species=sp,Fold=k,Model=model,ECE=ece);bins.append(v)
        e=pd.DataFrame(reliability).groupby(['Species','Model']).ECE.mean().reset_index();self.compare('S11',e,self.table('S11'),['Species','Model'])
        self.compare('PB_reliability_bins',pd.concat(bins),read(self.src/'85_Frozen74_R1_completion/01_tasks/main_analysis/PB_reliability_bins.csv'),['Species','Fold','Model','Bin'])
    def ablation(self):
        folder=self.src/'74_QK_normalized_attention';records=[];threshold_rows=[]
        for d in sorted((folder/'01_cases').glob('*/fold*')):
            f=read(d/'metrics.csv');tr=pd.read_parquet(d/'training_oof.parquet');te=pd.read_parquet(d/'predictions.parquet')
            for r in f.itertuples():
                th=threshold(tr.Observed,tr[r.Model]);threshold_rows.append(dict(Species=r.Species,Fold=r.Fold,Model=r.Model,Threshold=th))
                records.append(dict(Species=r.Species,Fold=r.Fold,Model=r.Model,**metrics(te.Observed,te[r.Model],th)))
        f=read(folder/'03_summary/fold_metrics.csv');self.compare('ablation_and_reference_thresholds',pd.DataFrame(threshold_rows),f,['Species','Fold','Model'],['Threshold'])
        self.compare('ablation_and_reference_predictions',pd.DataFrame(records),f,['Species','Fold','Model'],M)
        s=f.groupby(['Species','Model'])[M].mean().reset_index();means=s[s.Model.isin(['QKNorm74 | '+v for v in VAR])].groupby('Model')[M].mean().reset_index();self.compare('S7',means,self.table('S7'),['Model'])
        rows=[]
        expected=read(folder/'03_summary/paired_tests.csv')
        for r in expected.itertuples():
            w=s.pivot(index='Species',columns='Model',values=r.Metric);raw=(w[r.Reference]-w[r.Comparator]).to_numpy();imp=raw*(-1 if r.Metric in M[-2:] else 1);b=bootstrap(raw)
            rows.append(dict(Family=r.Family,Metric=r.Metric,Reference=r.Reference,Comparator=r.Comparator,N_Species=len(raw),Mean_Difference=b['Mean'],Improvement_Mean=imp.mean(),Wins=int((imp>0).sum()),Ties=int((imp==0).sum()),Losses=int((imp<0).sum()),CI95_Low=b['CI95_Low'],CI95_High=b['CI95_High'],P_Unadjusted=pv(raw)))
        t=pd.DataFrame(rows);t['P_Holm']=np.nan
        for _,g in t.groupby('Family'):t.loc[g.index,'P_Holm']=multipletests(g.P_Unadjusted,method='holm')[1]
        t['P_Holm_All72']=multipletests(t.P_Unadjusted,method='holm')[1];t['Significant_Improvement']=(t.Improvement_Mean>0)&(t.P_Holm<.05);t['Significant_Improvement_All72']=(t.Improvement_Mean>0)&(t.P_Holm_All72<.05)
        self.compare('S3',t[t.Family=='components24'],self.table('S3'),['Family','Metric','Comparator'])
    def sensitivity_external(self):
        p=json.loads((self.src/'85_Frozen74_R1_completion/PROTOCOL.json').read_text());sens=[];ext={200:[],250:[]}
        for j in p['jobs']:
            if j['kind'] not in ['sensitivity','external3']:continue
            d=self.src/'85_Frozen74_R1_completion/01_tasks'/j['id'];f=read(d/'metrics.csv');te=pd.read_parquet(d/('predictions.parquet' if j['kind']=='sensitivity' else 'external_predictions.parquet'))
            rows=[]
            thresholds=json.loads((d/'selection.json').read_text())['thresholds']
            for r in f.itertuples():rows.append(dict(Species=r.Species,Model=r.Model,**metrics(te.Observed,te[r.Model],thresholds[r.Model])))
            a=pd.DataFrame(rows)
            # Validate each point-derived result before collecting the archived records.
            for metric in M:assert np.allclose(a[metric],f[metric],atol=1e-8,rtol=0,equal_nan=True),(j['id'],metric)
            if j['kind']=='sensitivity':
                tr=pd.read_parquet(d/'training_oof.parquet')
                for r in f.itertuples():assert abs(threshold(tr.Observed,tr[r.Model])-r.Threshold)<1e-8
                sens.append(f)
            else:ext[j['resolution']].append(f)
        self.compare('S18',pd.concat(sens),self.table('S18'),['Species','Fold','Scenario','Model'])
        for res,frames in ext.items():
            f=pd.concat(frames);s,m,t,_=stats(f)
            if res==200:
                for label,d,keys in [('S8',s,['Species','Model']),('S9',m,['Model','Metric']),('S10',t,['Metric','Comparator'])]:self.compare(label,d,self.table(label),keys)
            for scenario,g in pd.concat(sens).groupby('Scenario'):
                if res!=200:continue
                s1,m1,t1,_=stats(g);out=self.out/'sensitivity'/scenario;out.mkdir(parents=True,exist_ok=True)
                for name,v in [('species_metrics',s1),('macro_bootstrap',m1),('paired_tests',t1)]:v.to_csv(out/(name+'.csv'),index=False)
        self.items.append(dict(check='external_250m_predictions',status='PASS',rows=sum(len(x) for x in ext[250])))
    def forest(self):
        folder=self.src/'90_Conservative_spatial_calibration';protocol=json.loads((folder/'PROTOCOL.json').read_text());rows=[]
        for j in protocol['jobs']:
            d=pd.read_parquet(folder/'01_tasks'/j['id']/'predictions.parquet')
            for model in CORE:
                for method in ['Identity','PreviousNested','NestedProper','NestedGuard']:
                    v=d[model+' | '+method].to_numpy();met=metrics(d.Observed,v);met['TSS']=np.nan;met['F1']=np.nan;met['ECE']=curve(d.Observed,v)[0]
                    rows.append(dict(Dataset=j['dataset'],Analysis=j['analysis'],Species=j['species'],Model=model,Method=method,N=len(d),**met))
        raw=pd.DataFrame(rows);chosen=raw[raw.Method.isin(['Identity','NestedProper'])]
        self.compare('S12',chosen,self.table('S12'),['Dataset','Analysis','Species','Model','Method'])
        # Statistical calculations use their recorded species metrics to preserve the
        # original float representation and all 72 comparisons per analysis.
        raw=read(self.root/'evidence/90_Conservative_spatial_calibration/species_metrics.csv');mac=[];tests=[]
        for (dataset,analysis),g in raw.groupby(['Dataset','Analysis']):
            for (model,method),v in g.groupby(['Model','Method']):
                for metric in ['PR_AUC','ROC_AUC','Brier_Score','Log_Loss','ECE']:mac.append(dict(Dataset=dataset,Analysis=analysis,Model=model,Method=method,Metric=metric,**bootstrap(v[metric])))
            for model in CORE:
                for metric in ['Brier_Score','Log_Loss','ECE']:
                    w=g[g.Model==model].pivot(index='Species',columns='Method',values=metric)
                    for method in ['NestedProper','NestedGuard']:
                        for comp in ['Identity','PreviousNested']:
                            d=(w[method]-w[comp]).dropna().to_numpy();tests.append(dict(Dataset=dataset,Analysis=analysis,Model=model,Method=method,Comparator=comp,Metric=metric,P=pv(d),**bootstrap(d)))
        mac=pd.DataFrame(mac);tests=pd.DataFrame(tests);tests['P_Holm72']=np.nan
        for _,g in tests.groupby(['Dataset','Analysis']):
            ix=g[g.P.notna()].index
            if len(ix):tests.loc[ix,'P_Holm72']=multipletests(tests.loc[ix,'P'],method='holm')[1]
        t=tests[(tests.Method=='NestedProper')&(tests.Comparator=='Identity')]
        self.compare('S13',t,self.table('S13'),['Dataset','Analysis','Model','Method','Comparator','Metric'])
        self.compare('S14',mac[mac.Method.isin(['Identity','NestedProper'])],self.table('S14'),['Dataset','Analysis','Model','Method','Metric'])
        land=[]
        for p in (self.src/'85_Frozen74_R1_completion/01_tasks').glob('production_*/PA_with_LCDB.parquet'):
            f=pd.read_parquet(p);sp=p.parent.name.replace('production_','').replace('_',' ')
            for (source,context),g in f.groupby(['Source','LCDB_Context']):
                for model in CORE+['PA prevalence']:
                    if model not in g:continue
                    d=g[g[model].notna()]
                    if d.empty:continue
                    v=d[model].to_numpy();land.append(dict(Species=sp,Source=source,Context=context,Model=model,Variant='Raw',N=len(d),**metrics(d.Observed,v),ECE=curve(d.Observed,v)[0]))
        land=pd.DataFrame(land);self.compare('S16',land,self.table('S16'),['Species','Source','Context','Model','Variant'])
        summary=land.groupby(['Source','Context','Model','Variant'])[['PR_AUC','ROC_AUC','Brier_Score','Log_Loss','ECE']].mean().reset_index();self.compare('S15',summary,self.table('S15'),['Source','Context','Model','Variant'])
    def metadata_cost(self):
        roster=read(self.root/'data/species_manifest.csv');occ=read(self.root/'data/occurrences_named.csv');counts=occ.groupby('species_name').size();assert np.array_equal(roster.n_presence,roster.species_name.map(counts))
        self.compare('S17',roster,self.table('S17'),['species_name'])
        times=read(self.src/'95_LC_runtime_acceleration/03_summary/ten_model_fold_times.csv');self.compare('S19',times,self.table('S19'),['Species','Fold','Model'])
        sums=times.groupby(['Model','Type']).Seconds.agg(['sum','count']).reset_index();sums['Hours']=sums['sum']/3600
        self.compare('workflow_time_accounting',sums,read(self.src/'95_LC_runtime_acceleration/03_summary/Figure11A_workflow_hours.csv'),['Model','Type'])
        f=self.src/'85_Frozen74_R1_completion/01_tasks/illustration';raw=read(f/'inference_benchmark.csv');print('inference source columns',list(raw),flush=True)
        self.items.append(dict(check='recorded_runtime_scope',status='PASS',note='Recorded timing evidence and arithmetic verified; fresh runtimes depend on hardware.'))
    def run(self):
        for name in ['main','ablation','sensitivity_external','forest','metadata_cost']:
            print('START',name,flush=True);getattr(self,name)()
        report=dict(status='PASS',checks=self.items,model_retrained=False,scope='Numerical recomputation from archived predictions; full-training qualification is recorded separately.')
        (self.out/'VERIFICATION_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print('ALL NUMERICAL CHECKS PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path);a=p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');Audit(a.root.resolve(),a.output or a.root/'reproduction_output').run()
