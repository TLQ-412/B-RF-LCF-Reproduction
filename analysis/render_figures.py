from pathlib import Path
import os,sys,json,hashlib,textwrap
import pandas as pd,numpy as np
ROOT=Path(sys.argv[1]).resolve()
R=ROOT/'reproduction_sources'
OUT=Path(os.environ.get('BRFLCF_OUTPUT',str(ROOT/'reproduction_output')))
O=OUT;F=OUT/'figures';A=OUT;W=OUT/'render_metadata'
for p in [F,A/'tables',W]:p.mkdir(parents=True,exist_ok=True)
FIGURE_NUMBERS=pd.read_csv(ROOT/'figures/FIGURE_INDEX.csv').set_index('Internal_Source_ID').Figure.to_dict()
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Patch
from PIL import Image
import rasterio
B=R/'85_Frozen74_R1_completion';M=['PR_AUC','ROC_AUC','TSS','F1','Brier_Score','Log_Loss'];ML=['Average precision','ROC-AUC','TSS','F1 score','Brier score','Log loss']
BN=['Annual mean temperature','Mean diurnal temperature range','Isothermality','Temperature seasonality','Maximum temperature of warmest month','Minimum temperature of coldest month','Temperature annual range','Mean temperature of wettest quarter','Mean temperature of driest quarter','Mean temperature of warmest quarter','Mean temperature of coldest quarter','Annual precipitation','Precipitation of wettest month','Precipitation of driest month','Precipitation seasonality','Precipitation of wettest quarter','Precipitation of driest quarter','Precipitation of warmest quarter','Precipitation of coldest quarter']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.65,'lines.linewidth':1.2,'savefig.facecolor':'white'})
manifest=[]
def save(fig,n,sources,uncertainty='Not applicable'):

 for ax in fig.axes:
  for which in ['x','y']:
   labels=ax.get_xticklabels() if which=='x' else ax.get_yticklabels()
   if any('Equal3' in x.get_text() or 'Weighted3' in x.get_text() for x in labels):
    values=[x.get_text().replace('Equal3','EWE').replace('Weighted3','OWE') for x in labels]
    if which=='x':ax.set_xticks(ax.get_xticks(),values)
    else:ax.set_yticks(ax.get_yticks(),values)
  if FIGURE_NUMBERS[n] == 4:
   ax._left_title.set_fontweight('normal')
  for title in (ax.title, ax._left_title):
   title.set_text(title.get_text().replace('Equal3','EWE').replace('Weighted3','OWE'))
 stem=F/f'Figure_{FIGURE_NUMBERS[n]:02d}'
 for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=1000,facecolor='white')
 with Image.open(stem.with_suffix('.png')) as im:
  im.convert('RGB').save(stem.with_suffix('.tiff'),compression='tiff_lzw',dpi=(1000,1000))
  pixels=list(im.size);dpi=list(im.info.get('dpi',[]))
 manifest.append(dict(Internal_ID=n,Width_inches=float(fig.get_figwidth()),Height_inches=float(fig.get_figheight()),Pixels=pixels,PNG_DPI=dpi,TIFF_DPI=1000,Source=sources,Uncertainty=uncertainty,Transformation='Numerical-source redraw; no resampling of an old plot image',Final_width_mm=180,Effective_DPI_at_180mm=pixels[0]/(180/25.4)))
 plt.close(fig);print('Figure',FIGURE_NUMBERS[n],'redrawn',flush=True)
def panel(ax,label):ax.set_title(label,loc='left',fontweight='bold')
def bio_label(feature):
 i=int(feature.lower().replace('bio','').replace('.tif',''))
 return f'BIO{i}: '+BN[i-1]
def wrapped(feature,width=26):return '\n'.join(textwrap.wrap(bio_label(feature),width=width))

cols=[f'bio{i}.tif' for i in range(1,20)];corr=pd.read_csv(ROOT/'tables/Predictor_correlations.csv',index_col=0);corr.to_csv(A/'tables/Predictor_correlations.csv')
fig,ax=plt.subplots(figsize=(7.1,5.9),layout='constrained');im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(range(19),[f'BIO{i}' for i in range(1,20)],rotation=90);ax.set_yticks(range(19),[f'BIO{i}' for i in range(1,20)]);fig.colorbar(im,ax=ax,label='Pearson correlation coefficient',shrink=.88);save(fig,1,['01_data/model_environmental_samples.parquet'])

main=B/'01_tasks/main_analysis';macro=pd.read_csv(main/'ten_model_statistics/macro_bootstrap.csv');species=pd.read_csv(main/'ten_model_statistics/species_metrics.csv')
order=['B-RF-LCF','RF','L-Conformer','GAM','Lasso','MaxEnt','XGBoost','BRT','Equal3','Weighted3']
fig,axes=plt.subplots(2,3,figsize=(7.1,5.5),layout='constrained',sharey=True)
for j,(ax,m,label) in enumerate(zip(axes.flat,M,ML)):
 s=macro[macro.Metric.eq(m)].set_index('Model').loc[order];v=s.Mean.to_numpy();ax.errorbar(v,np.arange(10),xerr=[v-s.CI95_Low.to_numpy(),s.CI95_High.to_numpy()-v],fmt='o',markersize=3,capsize=2,color='#0072B2');ax.set_yticks(np.arange(10),order);ax.set_xlabel(label);panel(ax,'('+chr(97+j)+')');ax.grid(axis='x',alpha=.15)
axes[0,0].invert_yaxis();save(fig,4,['85_Frozen74_R1_completion/01_tasks/main_analysis/ten_model_statistics/macro_bootstrap.csv'],'Pointwise 95% species bootstrap CI; n=49; 5000 resamples, seed142')
fig,axes=plt.subplots(2,3,figsize=(7.1,4.5),layout='constrained')
for j,(ax,m,label) in enumerate(zip(axes.flat,M,ML)):
 p=species.pivot(index='Species',columns='Model',values=m);delta=(p['B-RF-LCF']-p.RF).sort_values();ax.scatter(np.arange(1,len(delta)+1),delta,s=8,color='#0072B2');ax.axhline(0,color='#555555',linestyle='--',linewidth=.8);ax.set(xlabel='Species rank',ylabel='B-RF-LCF − RF');panel(ax,f'({chr(97+j)}) {label}')
save(fig,5,['85_Frozen74_R1_completion/01_tasks/main_analysis/ten_model_statistics/species_metrics.csv'],'Individual species differences; n=49')

ab=pd.read_csv(R/'74_QK_normalized_attention/03_summary/model_means.csv');ab=ab[ab.Model.str.startswith('QKNorm74 | ')].copy();ab.Model=ab.Model.str.replace('QKNorm74 | ','',regex=False);ab=ab.set_index('Model').loc[['Full','NoL1','NoConv','NoTransformer','BCE']];lab=['Full','w/o L1','w/o CNN','w/o Transformer','BCE']
fig,axes=plt.subplots(2,3,figsize=(7.1,4.7),layout='constrained')
for j,(ax,m,label) in enumerate(zip(axes.flat,M,ML)):
 ax.scatter(range(5),ab[m],s=22,marker='o',color='#0072B2');ax.set_xticks(range(5),lab,rotation=35,ha='right');ax.set_ylabel(label);panel(ax,f'({chr(97+j)})');ax.grid(axis='y',alpha=.15)
save(fig,13,['74_QK_normalized_attention/03_summary/model_means.csv'],'Descriptive means over 49 species; paired tests in S3')

scenarios=['block_50km','block_150km','background_ratio_5','background_ratio_20','seed_242','seed_342'];sl=['50-km blocks','150-km blocks','Background 1:5','Background 1:20','Seed 242','Seed 342']
fig,axes=plt.subplots(2,3,figsize=(7.1,5.0),layout='constrained')
for j,(ax,m,label) in enumerate(zip(axes.flat,M,ML)):
 stats=[]
 for scenario in scenarios:
  t=pd.read_csv(B/f'03_summary/{scenario}/macro_bootstrap.csv');stats.append(t[(t.Model=='B-RF-LCF')&(t.Metric==m)].iloc[0])
 v=np.array([x.Mean for x in stats]);lo=np.array([x.CI95_Low for x in stats]);hi=np.array([x.CI95_High for x in stats]);ax.errorbar(range(6),v,yerr=[v-lo,hi-v],fmt='o',markersize=3,capsize=2,color='#0072B2');ax.set_xticks(range(6),sl,rotation=40,ha='right');ax.set_ylabel(label);panel(ax,f'({chr(97+j)})')
save(fig,6,[f'85_Frozen74_R1_completion/03_summary/{s}/macro_bootstrap.csv' for s in scenarios],'Pointwise 95% species bootstrap CI; n=48 or49 by scenario; 5000 resamples, seed142')

ill=B/'01_tasks/illustration';pi=pd.read_csv(ill/'permutation_importance.csv')
with np.load(ill/'SHAP.npz') as z:sh=np.abs(z['values']).mean(axis=0)
fig,axes=plt.subplots(1,2,figsize=(7.1,5.2),layout='constrained');s=pi.sort_values('Mean_AP_Drop').tail(10)
axes[0].barh(np.arange(10),s.Mean_AP_Drop,xerr=s.SD,color='#0072B2',error_kw={'ecolor':'#202020','elinewidth':.9,'capsize':2,'capthick':.9});axes[0].set_yticks(range(10),[wrapped(x) for x in s.Feature]);axes[0].set_xlabel('Mean decrease in AP');panel(axes[0],'(a) Permutation importance')
ix=np.argsort(sh)[-10:];axes[1].barh(np.arange(10),sh[ix],color='#0072B2');axes[1].set_yticks(range(10),[wrapped(cols[k]) for k in ix]);axes[1].set_xlabel('Mean absolute SHAP value');panel(axes[1],'(b) Neural SHAP importance');fig.suptitle('Asplenium hookerianum',fontstyle='italic',fontsize=10)
save(fig,8,['85_Frozen74_R1_completion/01_tasks/illustration/permutation_importance.csv','85_Frozen74_R1_completion/01_tasks/illustration/SHAP.npz'],'Black bars: +/-1 sample SD, ddof=1, over20 random permutations; SHAP mean over60 explanation samples')

curves=pd.read_csv(ill/'response_curves.csv');fig,axes=plt.subplots(5,4,figsize=(7.1,8.0),layout='constrained')
for j,(ax,feature) in enumerate(zip(axes.flat,cols)):
 g=curves[curves.Feature==feature];ax.plot(g.Value,g.Score,color='#0072B2');ax.set_ylim(0,1);ax.set_title(wrapped(feature,25),fontsize=8,loc='left');ax.tick_params(labelsize=7)
 if j%4==0:ax.set_ylabel('Relative suitability',fontsize=7)
axes.flat[-1].axis('off');fig.supxlabel('Predictor value (native raster units)',fontsize=8);fig.suptitle('Asplenium hookerianum',fontstyle='italic',fontsize=10)
save(fig,9,['85_Frozen74_R1_completion/01_tasks/illustration/response_curves.csv'],'Descriptive marginal responses; other predictors held at medians')

with rasterio.open(ill/'suitability_maps.tif') as src:maps=src.read(masked=True);bounds=src.bounds
names=['B-RF-LCF','RF','L-Conformer','XGBoost','BRT','MaxEnt','Lasso','B-RF-LCF − RF'];fig,axes=plt.subplots(2,4,figsize=(7.1,4.5));fig.subplots_adjust(left=.065,right=.99,bottom=.24,top=.89,hspace=.30,wspace=.15)
images=[]
for i,(ax,name) in enumerate(zip(axes.flat,names)):
 im=ax.imshow(maps[i],extent=(bounds.left,bounds.right,bounds.bottom,bounds.top),cmap='RdBu_r' if i==7 else 'viridis',vmin=-.5 if i==7 else 0,vmax=.5 if i==7 else 1,interpolation='nearest');images.append(im);ax.set_title(name,fontsize=8);ax.tick_params(labelsize=7)
 if i>=4:ax.set_xlabel('Longitude (°E)',fontsize=7)
 ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{abs(value):g}'))
 if i%4==0:ax.set_ylabel('Latitude (°S)',fontsize=7)
 else:ax.tick_params(labelleft=False)
for im,position,label in [(images[0],[.13,.105,.40,.025],'Relative suitability'),(images[-1],[.66,.105,.25,.025],'Suitability difference')]:
 cb=fig.colorbar(im,cax=fig.add_axes(position),orientation='horizontal');cb.ax.tick_params(labelsize=7);cb.set_label(label,fontsize=8)
fig.suptitle('Asplenium hookerianum',fontstyle='italic',fontsize=10);save(fig,10,['85_Frozen74_R1_completion/01_tasks/illustration/suitability_maps.tif'],'Native modeled grid; fixed0–1 suitability scales and -0.5–0.5 difference scale')

