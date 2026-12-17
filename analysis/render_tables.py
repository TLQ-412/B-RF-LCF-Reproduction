from pathlib import Path
import os,sys,json,hashlib,textwrap
import pandas as pd,numpy as np
ROOT=Path(sys.argv[1]).resolve()
R=ROOT/'reproduction_sources'
OUT=Path(os.environ.get('BRFLCF_OUTPUT',str(ROOT/'reproduction_output')))
O=OUT;F=OUT/'figures';A=OUT;W=OUT/'render_metadata'
for p in [F,A/'tables',W]:p.mkdir(parents=True,exist_ok=True)
METRICS=['PR_AUC','ROC_AUC','TSS','F1','Brier_Score','Log_Loss']
HEADERS=['AP','ROC-AUC','TSS','F1','Brier','Log loss']
def read(rel):return pd.read_csv(R/rel)
main=read('85_Frozen74_R1_completion/01_tasks/main_analysis/ten_model_statistics/macro_bootstrap.csv')
def wide(d,idx='Model',metrics=METRICS):return d.pivot(index=idx,columns='Metric',values='Mean').reindex(columns=metrics).reset_index()
T={}
T['sampling']=pd.DataFrame([
['Source','Allan Herbarium CHR version 1.228'],['Plant species',49],['Retained presences',10084],['Presences per species','150 to 410'],['Background pool',10000],['Species modeling rows',110924],['Spatial thinning','1 km NZMG grid'],['Outer and inner design','5 outer 100 km folds and 2 spatial inner folds'],['Taxonomic decisions','43 GBIF accepted matches and 6 regional decisions']],columns=['Item','Value'])
biovar=['Annual mean temperature','Mean diurnal temperature range','Isothermality','Temperature seasonality','Maximum temperature warmest month','Minimum temperature coldest month','Temperature annual range','Mean temperature wettest quarter','Mean temperature driest quarter','Mean temperature warmest quarter','Mean temperature coldest quarter','Annual precipitation','Precipitation wettest month','Precipitation driest month','Precipitation seasonality','Precipitation wettest quarter','Precipitation driest quarter','Precipitation warmest quarter','Precipitation coldest quarter']
T['bio']=pd.DataFrame({'Code':[f'Bio{i}' for i in range(1,20)],'Predictor':biovar})
T['config']=pd.DataFrame([['RF','500 trees sqrt features balanced weights'],['Feature screening','L1 LogisticRegressionCV 10 Cs up to 3 internal folds AP'],['Token width and PLE','32 dimensions 4 intervals 5 training quantile knots'],['Convolution','Conv1d kernel 3 GELU residual LayerNorm'],['Transformer','1 layer 2 heads 16 dimensions per head'],['Attention','L2 QK normalization eps 1e-6 learned positive temperature init 4'],['Objective','Focal gamma 2 plus 0.1 fused Brier'],['Optimizer','AdamW lr 0.0005 wd 0.0001'],['Training','60 epochs batch 64 cosine 60 clip 1'],['EMA','decay 0.99 each step first-step copy'],['Initialization offsets','0 1000 2000'],['Inference','Map each member then mean 0.5 RF plus 0.5 neural']],columns=['Component','Fixed setting'])
T['config']['Fixed setting']=['500 trees; square-root feature sampling; balanced weights','L1 LogisticRegressionCV; 10 C values; up to 3 folds; AP scoring','32-dimensional tokens; 4 intervals; 5 training-quantile knots','Kernel size 3; GELU; residual connection; LayerNorm','1 layer; 2 heads; 16 dimensions per head','Q/K L2 normalization; epsilon 1e-6; initial temperature 4','Focal gamma 2; auxiliary fusion Brier coefficient 0.1','AdamW; learning rate 0.0005; weight decay 0.0001','60 epochs; batch size 64; cosine period 60; clipping norm 1','Decay 0.99 per step; initialization from the first update','0, 1000, 2000','Mapped member average; equal RF and neural weights']
T['models']=pd.DataFrame([['B-RF-LCF','Balanced RF and neural fusion'],['RF','500 trees; all 19 predictors'],['L-Conformer','Standalone convolutional Transformer'],['GAM','Five-knot cubic additive splines; L2 logistic regression'],['Lasso','L1-penalized logistic regression'],['MaxEnt','Maximum entropy classifier'],['XGBoost','Gradient-boosted trees'],['BRT','Boosted regression trees'],['Equal3','Equal-weighted RF, GAM, and L-Conformer'],['Weighted3','OOF-selected RF, GAM, and L-Conformer weights']],columns=['Model','Specification'])
order=['B-RF-LCF','RF','L-Conformer','GAM','Lasso','MaxEnt','XGBoost','BRT','Equal3','Weighted3']
T['main']=wide(main).set_index('Model').loc[order].reset_index();T['main'].columns=['Model']+HEADERS
paired=read('85_Frozen74_R1_completion/01_tasks/main_analysis/ten_model_statistics/paired_tests.csv')
T['paired']=paired[paired.Comparator.isin(['RF','Equal3','Weighted3'])][['Comparator','Metric','Mean_Difference','P_Holm','P_Holm_All']].copy();T['paired'].columns=['Comparator','Metric','Full minus other','Holm 9','Holm 54']
abl=read('74_QK_normalized_attention/03_summary/model_means.csv');abl=abl[abl.Model.str.startswith('QKNorm74 |')].copy();abl.Model=abl.Model.str.replace('QKNorm74 | ','',regex=False);T['ablation']=abl.set_index('Model').loc[['Full','NoL1','NoConv','NoTransformer','BCE']].reset_index();T['ablation'].columns=['Variant']+HEADERS
sens=[]
for scenario in ['block_50km','block_150km','background_ratio_5','background_ratio_20','seed_242','seed_342']:
 d=read('85_Frozen74_R1_completion/03_summary/'+scenario+'/species_metrics.csv');d=d.groupby('Model')[METRICS].mean();tests=read('85_Frozen74_R1_completion/03_summary/'+scenario+'/paired_tests.csv');z=tests[tests.Comparator=='RF'];n=49 if scenario not in ['block_150km','seed_242'] else 48
 sens.append([scenario,n,d.loc['B-RF-LCF','PR_AUC'],d.loc['RF','PR_AUC'],d.loc['B-RF-LCF','ROC_AUC'],int(((z.P_Holm<.05)&(z.Improvement_Mean>0)).sum())])
T['sensitivity']=pd.DataFrame(sens,columns=['Scenario','Species','Full AP','RF AP','Full ROC-AUC','Significant of 6'])
T['sensitivity']['Scenario']=T['sensitivity']['Scenario'].replace({'block_50km':'Spatial block: 50 km','block_150km':'Spatial block: 150 km','background_ratio_5':'Background ratio: 1:5','background_ratio_20':'Background ratio: 1:20','seed_242':'Partition seed: 242','seed_342':'Partition seed: 342'})
ext=read('85_Frozen74_R1_completion/03_summary/external3_200m/macro_bootstrap.csv');T['external']=wide(ext);T['external'].columns=['Model']+HEADERS
extp=read('85_Frozen74_R1_completion/03_summary/external3_200m/paired_tests.csv');T['external_paired']=extp[extp.Comparator=='RF'][['Metric','Mean_Difference','P_Holm','P_Holm_All']].copy();T['external_paired'].columns=['Metric','Full minus RF','Holm 5','Holm 30']
cal=read('90_Conservative_spatial_calibration/03_summary/macro_metrics.csv');cal=cal[(cal.Analysis=='buffer2km')&(cal.Model=='B-RF-LCF')&(cal.Method.isin(['Identity','NestedProper']))]
T['calibration']=cal.pivot(index=['Dataset','Method'],columns='Metric',values='Mean').reindex(columns=['PR_AUC','ROC_AUC','Brier_Score','Log_Loss','ECE']).reset_index();T['calibration'].Dataset=T['calibration'].Dataset.replace({'Root2016_primary':'Root 7 taxa','Bark2015_secondary_nonoverlap':'Bark 6 taxa'});T['calibration'].columns=['Survey','Method','AP','ROC AUC','Brier','Log loss','ECE']
for k,t in T.items():
 for col in t.select_dtypes(include='object').columns:t[col]=t[col].map(lambda x:x.replace('Equal3','EWE').replace('Weighted3','OWE') if isinstance(x,str) else x)
 t.to_csv(A/'tables'/('Manuscript_'+k+'.csv'),index=False)

print('All 11 main-manuscript table CSV files regenerated.')
