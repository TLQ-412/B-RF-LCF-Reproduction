from pathlib import Path
import os,sys,json,hashlib,textwrap
import pandas as pd,numpy as np
ROOT=Path(sys.argv[1]).resolve()
R=ROOT/'reproduction_sources'
OUT=Path(sys.argv[2]).resolve()
if OUT.is_relative_to(ROOT):raise ValueError('Choose an output outside the archive')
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
 if n!=2:plt.close(fig);return
 for ax in fig.axes:
  for which in ['x','y']:
   labels=ax.get_xticklabels() if which=='x' else ax.get_yticklabels()
   if any('Equal3' in x.get_text() or 'Weighted3' in x.get_text() for x in labels):
    values=[x.get_text().replace('Equal3','EWE').replace('Weighted3','OWE') for x in labels]
    if which=='x':ax.set_xticks(ax.get_xticks(),values)
    else:ax.set_yticks(ax.get_yticks(),values)
  ax.set_title(ax.get_title().replace('Equal3','EWE').replace('Weighted3','OWE'),loc='center')
  ax.set_title(ax.get_title(loc='left').replace('Equal3','EWE').replace('Weighted3','OWE'),loc='left')
 stem=F/f'Figure_{FIGURE_NUMBERS[n]:02d}'
 for ext in ['png','pdf','svg']:fig.savefig(stem.with_suffix('.'+ext),dpi=1000,facecolor='white')
 with Image.open(stem.with_suffix('.png')) as im:
  im.convert('RGB').save(stem.with_suffix('.tiff'),compression='tiff_lzw',dpi=(1000,1000))
  pixels=list(im.size);dpi=list(im.info.get('dpi',[]))
 manifest.append(dict(Internal_ID=n,Width_inches=float(fig.get_figwidth()),Height_inches=float(fig.get_figheight()),Pixels=pixels,PNG_DPI=dpi,TIFF_DPI=1000,Source=sources,Uncertainty=uncertainty,Transformation='Numerical-source redraw; no resampling of an old plot image',Final_width_mm=180,Effective_DPI_at_180mm=pixels[0]/(180/25.4)))
 plt.close(fig);print('Figure',n,'redrawn',flush=True)
def panel(ax,label):ax.set_title(label,loc='left',fontweight='bold')
def bio_label(feature):
 i=int(feature.lower().replace('bio','').replace('.tif',''))
 return f'BIO{i}: '+BN[i-1]
def wrapped(feature,width=26):return '\n'.join(textwrap.wrap(bio_label(feature),width=width))

d=pd.read_parquet(R/'14_tuned_spatial_extension/00_inputs/Asplenium_hookerianum.parquet');fold=np.full(len(d),-1)
for k in range(5):
 with np.load(R/'14_tuned_spatial_extension/00_inputs/splits/origin_0_0/Asplenium_hookerianum'/f'fold{k:02d}.npz') as z:fold[z['test']]=k
assert np.all(fold>=0)
fig,axes=plt.subplots(1,2,figsize=(7.1,4.7),layout='constrained',gridspec_kw={'width_ratios':[1.1,1]});colors=['#0072B2','#D55E00','#009E73','#CC79A7','#8C6D00'];markers=['o','s','^','D','v']
for k in range(5):
 ix=fold==k;axes[0].scatter(d.loc[ix,'x']/1e3,d.loc[ix,'y']/1e3,s=3,c=colors[k],marker=markers[k],label=f'Fold {k}',alpha=.75)
axes[0].set(xlabel='NZMG easting (km)',ylabel='NZMG northing (km)');axes[0].legend(fontsize=6.5,loc='upper right',frameon=False);panel(axes[0],'(a) Spatial partition')
axes[1].axis('off');axes[1].set_title('(b) Cross-validation workflow',loc='left',fontweight='bold')
lines=['Reserve one spatial fold for testing','Use the other four folds for training','Split the training blocks into two inner folds','Fit the scaler, feature mask and encoding knots\nusing each inner training set','Train the neural branch with grouped RF\npredictions from the training data','Select thresholds from out-of-fold scores.\nBranch weights are fixed at 0.5 each.','Refit on the four training folds and score\nthe reserved test fold']
for i,line in enumerate(lines):
 y=.94-i*.139
 axes[1].text(.05,y,str(i+1),ha='center',va='center',transform=axes[1].transAxes,color='white',weight='bold',fontsize=7.5,bbox=dict(boxstyle='circle,pad=.34',fc='#166961',ec='none'))
 axes[1].text(.116,y,line,transform=axes[1].transAxes,va='center',fontsize=7.25)
assert (fold==0).sum()==479
save(fig,2,['Spatial folds for Asplenium hookerianum'])
