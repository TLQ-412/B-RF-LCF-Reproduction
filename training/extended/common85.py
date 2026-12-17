"""Model fitting and training-side guidance for secondary analyses."""
from pathlib import Path
import os,sys,json,time,gc,copy,hashlib
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
TRAINING=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ['BR_RUN']).resolve()
HERE=ROOT/'study'
for module in ('74_QK_normalized_attention','03_code/model_snapshot'):
    sys.path.insert(0,str(TRAINING/'code_original'/module))
sys.path.insert(0,str(TRAINING))
import exp74_common as c
np,pd,torch=c.np,c.pd,c.torch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss,brier_score_loss
from scipy.stats import wilcoxon,friedmanchisquare
from statsmodels.stats.multitest import multipletests
import joblib
ex=c.old.ex;prior=c.prior;digest=c.digest;atomic=c.atomic_json
from brflcf.comparative_experiments import make_gam,predict_positive,select_three_model_weights,ensure_sample_identity
from brflcf.calibration_context import spatial_cross_fitted_calibration,spatial_cross_fitted_prevalence,equal_count_calibration_curve
MAIN='B-RF-LCF';CORE=['RF','L-Conformer',MAIN,'GAM','Equal3','Weighted3']
CLASSIC={'LASSO':'Lasso','MAXENT':'MaxEnt','XGB':'XGBoost','BRT':'BRT'}
METRICS=['PR_AUC','ROC_AUC','TSS','F1','Brier_Score','Log_Loss'];ERRORS=METRICS[-2:]
SCENARIOS={k:dict(block=b,ratio=r,seed=s) for k,b,r,s in [
 ('block_50km',50,10,142),('block_150km',150,10,142),('background_ratio_5',100,5,142),
 ('background_ratio_20',100,20,142),('seed_242',100,10,242),('seed_342',100,10,342)]}
FULL_CACHE_SIGNATURE='3f8901793e64995ab88047f201afd1778781fb132dd058bc7d1b91353aa48f7f'
class Paused(Exception):pass
def check_pause():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed individual fits and tiles preserved; incomplete fit restarts')
def folder(job):return HERE/'01_tasks'/job['id']
def complete(path):
    f=path/'completion.json'
    if not f.exists():return False
    z=json.loads(f.read_text(encoding='utf-8'));assert z['status']=='COMPLETE'
    for n,h in z['files_sha256'].items():assert digest(path/n)==h,n
    return True
def commit(path,files,**extra):
    atomic(dict(status='COMPLETE',at=time.time(),files_sha256={str(Path(n)):digest(path/n) for n in files},**extra),path/'completion.json')
def sources(paths):return {str(p.relative_to(ROOT)):digest(p) for p in map(Path,paths)}
def save_npz(path,**items):c.old.save_npz(path,**items)
def save_joblib(obj,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    joblib.dump(obj,tmp,compress=3);os.replace(tmp,path)
def save_state(state,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    torch.save({n:v.detach().cpu() for n,v in state.items()},tmp);os.replace(tmp,path)
def prep(X,y,seed):
    sc=StandardScaler().fit(X);scaled=sc.transform(X).astype(np.float32)
    selected=ex.select_features(scaled,y,seed)
    return dict(scaler=sc,scaled=scaled,selected=selected)
def knotted(pre):return np.quantile(pre['scaled'],np.linspace(0,1,5),axis=0).T.astype(np.float32)

class VariablePLE(c.core.embeddings.FeatureSlopeConformer):
    """Mechanism-preserving p-variable port for the separately labelled3-predictor benchmark."""
    def __init__(self,mask,p,knots):
        super().__init__(selected_features=mask,embed_dim=32,nhead=2,num_layers=1,dropout=.3,
            total_features=p,use_conv=True,use_transformer=True,feature_slopes=True,mean_readout=False)
        self.feature_delta=torch.nn.Parameter(torch.zeros(p,32))
        self.register_buffer('ple_lo',torch.as_tensor(knots[:,:-1].copy()))
        self.register_buffer('ple_width',torch.as_tensor(np.maximum(np.diff(knots,axis=1),1e-5)))
        self.ple_delta=torch.nn.Parameter(torch.zeros(p,4,32))
        self.encoder=c.QKEncoder(self.encoder.layers[0])
    def forward(self,x):
        v=x.index_select(1,self.selected_features);t=self.value_projection(v.unsqueeze(-1))
        t=t+self.feature_embedding(self.selected_features).unsqueeze(0)
        t=t+v.unsqueeze(-1)*self.feature_delta[self.selected_features].unsqueeze(0)
        basis=((v.unsqueeze(-1)-self.ple_lo[self.selected_features])/self.ple_width[self.selected_features]).clamp(0,1)
        t=t+torch.einsum('ntk,tkd->ntd',basis,self.ple_delta[self.selected_features])
        t=self.local_norm(t+self.local_conv(t.transpose(1,2)).transpose(1,2))
        z=self.encoder(torch.cat([self.cls_token.expand(len(x),-1,-1),t],dim=1))
        return self.classifier(z[:,0]).squeeze(-1)

def build(mask,seed,offset,knots,kind='Full'):
    p=len(knots)
    if kind=='LC':
        params=dict(embed_dim=32,nhead=4,num_layers=1,dropout=.3)
        def make():return c.base.old.AlignedConformer(selected_features=mask,total_features=p,**params).to(c.core.DEVICE)
    elif p==19:return c.build_model(mask,'Full',seed,offset,knots)
    else:
        def make():return VariablePLE(mask,p,knots).to(c.core.DEVICE)
    ex.seed_everything(seed);reference=make()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if c.core.DEVICE.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+offset)
        if devices:torch.cuda.manual_seed_all(seed+offset)
        model=make()
    del reference;return model

def train(X,y,V,pre,seed,offset,guide,kind='Full',epochs=60):
    """Same74 optimizer/loss/EMA trajectory; additionally export final inference weights."""
    check_pause();torch.set_num_threads(1);started=time.perf_counter();knots=knotted(pre)
    with torch.jit.optimized_execution(False):
        model=build(pre['selected'],seed,offset,knots,kind);shadow=prior.ParameterEMA(model)
        runner=torch.jit.script(model) if kind=='Full' else model
        alpha=float((y==0).mean());params=tuple(model.parameters())
        opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=60)
        loader,_=prior.prepared(pre,y,guide,seed,60,alpha,True);values=[];sizes_all=[]
        for epoch in range(epochs):
            check_pause();model.train();runner.train();sizes=[]
            for bx,by,half_rf,weights,positive in loader.batches(epoch):
                opt.zero_grad();logit=runner(bx);bce=torch.nn.functional.binary_cross_entropy_with_logits(logit,by,reduction='none')
                q=torch.sigmoid(logit);pt=torch.where(positive,q,1-q);loss=(weights*(1-pt).pow(2.)*bce).mean()
                if kind=='Full':
                    loss=loss+.1*((half_rf.detach()+.5*prior.prev.prev.training.torch_link(torch.sigmoid(logit),alpha,2.)-by)**2).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();shadow.update();values.append(loss.detach());sizes.append(len(by))
            sizes_all.append(sizes);sch.step()
        model.eval();shadow.model.eval();shadow.check_buffers(model)
        fitted=shadow.model if kind=='Full' else model;chunks=[]
        with torch.no_grad():
            for start in range(0,len(V),2048):
                xx=torch.from_numpy(pre['scaler'].transform(V[start:start+2048]).astype(np.float32)).to(c.core.DEVICE)
                chunks.append(torch.sigmoid(fitted(xx)).cpu().numpy())
        q=np.concatenate(chunks);flat=torch.stack(values).cpu().tolist();losses=[];pos=0
        for sizes in sizes_all:
            part=flat[pos:pos+len(sizes)];pos+=len(sizes);losses.append(sum(a*b for a,b in zip(part,sizes))/sum(sizes))
        assert np.isfinite(q).all() and np.isfinite(losses).all()
        state={n:v.detach().cpu().clone() for n,v in fitted.state_dict().items()}
        return q,np.array(losses),state,time.perf_counter()-started,shadow.updates

def neural(path,X,y,V,pre,seed,guide,kind='Full',save_weights=False):
    predictions=[];knots=knotted(pre)
    for offset in [0,1000,2000]:
        check_pause();out=path/kind/f'offset{offset}';out.mkdir(parents=True,exist_ok=True)
        key=c.old.fingerprint(X,y,V,guide,pre['selected'],knots,metadata=dict(seed=seed,offset=offset,kind=kind,code=FULL_CACHE_SIGNATURE if kind=='Full' else digest(__file__)))
        if complete(out):
            meta=json.loads((out/'meta.json').read_text(encoding='utf-8'));assert meta['key']==key
            with np.load(out/'prediction.npz') as z:q=z['q'].copy()
        else:
            q,losses,state,seconds,updates=train(X,y,V,pre,seed,offset,guide,kind)
            save_npz(out/'prediction.npz',q=q,losses=losses);files=['prediction.npz','meta.json']
            if save_weights:save_state(state,out/'weights.pt');files.append('weights.pt')
            atomic(dict(key=key,seconds=seconds,seed=seed,offset=offset,kind=kind,n_fit=len(y),alpha=float((y==0).mean()),parameters=sum(v.numel() for v in state.values()),updates=updates),out/'meta.json')
            commit(out,files);print('NN85',str(path),kind,offset,round(seconds,2),flush=True)
        predictions.append(prior.mapped(q,y,'Full') if kind=='Full' else q)
    return np.mean(predictions,axis=0)

def rf_guidance(path,X,y,groups,seed):
    """SpatialOOF within actualA; no external/test labels or random-CV fallback."""
    key=c.old.fingerprint(X,y,groups,metadata=dict(seed=seed,code=digest(__file__)))
    if path.exists():
        with np.load(path) as z:assert str(z['key'])==key;return z['p'].copy()
    result=np.full(len(y),np.nan);splits=ex.valid_inner_splits(X,y,groups,2,seed,False)
    for j,(A,V) in enumerate(splits):
        check_pause();assert not set(groups[A])&set(groups[V])
        sc=StandardScaler().fit(X[A]);model=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=seed+50000+j)
        model.fit(sc.transform(X[A]).astype(np.float32),y[A]);result[V]=model.predict_proba(sc.transform(X[V]).astype(np.float32))[:,1]
    assert np.isfinite(result).all();save_npz(path,key=key,p=result);return result

def metrics(y,p,t=None):
    y=np.asarray(y,int);p=np.asarray(p)
    if len(np.unique(y))<2:
        return dict(PR_AUC=np.nan,ROC_AUC=np.nan,TSS=np.nan,F1=np.nan,
            Brier_Score=float(brier_score_loss(y,p)),Log_Loss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])))
    if t is None:t=.5
    return c.old.metrics(y,p,t)

def data_for(species):
    source=ROOT/'WorldClim_model_rows.csv'
    df=pd.read_csv(source,float_precision='round_trip',usecols=['Species','Input_row','Stable_Sample_ID','Observed']+ex.BIO_COLS)
    return df[df.Species.eq(species)].sort_values('Input_row').reset_index(drop=True).rename(columns={'Observed':'label'})

def main_oof(sp):
    """Rebuild five RF guides. Fixed training-side scores determine cutoffs and weights."""
    data=data_for(sp)
    old=pd.read_parquet(ROOT/'weights'/(sp.replace(' ','_')+'.parquet'))
    X=data[ex.BIO_COLS].to_numpy(np.float32)
    y=data.label.to_numpy(int)
    g=np.full(len(y),np.nan)
    for fold in range(5):
        with np.load(TRAINING/'folds'/sp.replace(' ','_')/f'fold{fold:02d}.npz') as idx:
            fit,val=idx['train'],idx['test']
            assert not set(idx['groups'][fit])&set(idx['groups'][val])
            assert np.isnan(g[val]).all()
            scale=StandardScaler().fit(X[fit])
            rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=142+fold)
            rf.fit(scale.transform(X[fit]).astype(np.float32),y[fit])
            g[val]=rf.predict_proba(scale.transform(X[val]).astype(np.float32))[:,1]
    assert np.isfinite(g).all()
    vals=pd.Series(g,index=data.Stable_Sample_ID).loc[old.Stable_Sample_ID].to_numpy()
    assert np.max(np.abs(vals-old.RF))<1e-12
    old['RF']=vals
    return old
def six_predictions(rf,lc,gam,full,weights):
    return {'RF':rf,'L-Conformer':lc,MAIN:full,'GAM':gam,'Equal3':(rf+lc+gam)/3,
        'Weighted3':weights['rf']*rf+weights['lc']*lc+weights['gam']*gam}
