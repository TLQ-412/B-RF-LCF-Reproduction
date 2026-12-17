from pathlib import Path
import os,sys,json,time,hashlib,gc,importlib.util
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,f1_score,brier_score_loss,log_loss
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;INPUTS=ROOT/'14_tuned_spatial_extension/00_inputs'
sys.path.insert(0,str(ROOT/'09_full_suite'))
from suite_common import atomic_json,digest,core_fold_paths,SPECIES
from aligned_ablation import AlignedConformer
from brflcf import experiment as ex
from brflcf.residual_experiment import fixed_l_conformer_params
from brflcf.comparative_experiments import model_probabilities,select_three_model_weights,COMPARISON_MODELS
sys.path.insert(0,str(ROOT/'14_tuned_spatial_extension'))
from resident_loader import ResidentLoader
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VARIANTS=['Full','No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0']
METRICS=['PR_AUC','ROC_AUC','TSS','F1'];EXTRA_METRICS=['Brier_Score','Log_Loss']
OFFSETS=[0,1000,2000]

class Paused(Exception):pass
def pause_check():
    if (HERE/'PAUSE.flag').exists():raise Paused('Completed neural fits retained; current unsaved fit restarts')

def save_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)

def fingerprint(*arrays,metadata=None):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(json.dumps(metadata,sort_keys=True).encode());return h.hexdigest()

def prepare_features(X,y,base_seed,path=None):
    key=fingerprint(X,y,metadata=dict(seed=base_seed,source=digest(ROOT/'03_code/model_snapshot/brflcf/experiment.py')))
    if path is not None and path.exists():
        with np.load(path) as c:
            assert str(c['key'])==key
            scaler=StandardScaler();scaler.mean_=c['mean'];scaler.scale_=c['scale'];scaler.var_=c['var'];scaler.n_features_in_=X.shape[1];scaler.n_samples_seen_=len(X)
            selected=c['selected'].copy()
    else:
        ex.seed_everything(base_seed);scaler=StandardScaler().fit(X);selected=ex.select_features(scaler.transform(X).astype(np.float32),y,base_seed)
        if path is not None:save_npz(path,key=key,mean=scaler.mean_,scale=scaler.scale_,var=scaler.var_,selected=selected)
    return dict(scaler=scaler,scaled=scaler.transform(X).astype(np.float32),selected=selected)

def build_model(selected,variant,base_seed,offset,params):
    def construct():
        return AlignedConformer(selected_features=selected,embed_dim=params['embed_dim'],nhead=params['nhead'],num_layers=params['num_layers'],dropout=params['dropout'],total_features=19,use_conv=variant!='No local convolution',use_transformer=variant!='No Transformer').to(DEVICE)
    # Reference constructor consumes exactly the original initialization RNG draws.
    ex.seed_everything(base_seed);reference=construct()
    if offset==0:return reference
    devices=list(range(torch.cuda.device_count())) if DEVICE.type=='cuda' else []
    # fork_rng restores the ORIGINAL post-initialization RNG states. Thus dropout
    # draws and the fixed base-seed minibatch order do not vary with offset.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(base_seed+offset)
        if DEVICE.type=='cuda':torch.cuda.manual_seed_all(base_seed+offset)
        model=construct()
    del reference;return model

def fit_neural(X,y,prep,variant,base_seed,offset,epochs=60):
    pause_check();params=fixed_l_conformer_params(epochs);selected=np.arange(X.shape[1]) if variant=='No L1 selection' else prep['selected']
    model=build_model(selected,variant,base_seed,offset,params)
    criterion=ex.BinaryFocalLoss(float(np.mean(y==0)),0. if variant=='Weighted BCE gamma0' else params['gamma'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=params['lr'],weight_decay=params['weight_decay']);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(prep['scaled']),torch.from_numpy(y.astype(np.float32)))
    loader=ResidentLoader(ds,batch_size=params['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(base_seed),device=DEVICE)
    model.train()
    for epoch in range(epochs):
        pause_check()
        for bx,by in loader:
            optimizer.zero_grad();loss=criterion(model(bx),by);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        schedule.step()
    return dict(model=model,scaler=prep['scaler'],selected=selected)

def predict(fitted,X):
    fitted['model'].eval();scaled=fitted['scaler'].transform(X).astype(np.float32)
    # Match the original full-validation-batch inference, rather than changing
    # matrix multiplication shapes by chunking, for seed0 equivalence checks.
    with torch.no_grad():p=torch.sigmoid(fitted['model'](torch.from_numpy(scaled).to(DEVICE))).cpu().numpy()
    return p

def ablation_paths(species,fold,variant):
    index=VARIANTS.index(variant)-1;part=1 if SPECIES.index(species)<25 else 2
    base=ROOT/f'09_full_suite/02_ablation/ablation_{index}_part{part}'
    stem=f'{species}_r00_f{fold:02d}.parquet'
    return base/'checkpoints/training_oof'/stem,base/'checkpoints/predictions'/stem

def read_protocol():
    p=json.loads((HERE/'PROTOCOL.json').read_text(encoding='utf-8'))
    for n,h in p['code_sha256'].items():assert digest(HERE/n)==h,'Code changed: '+n
    for n,h in p['dependency_sha256'].items():assert digest(ROOT/n)==h,'Dependency changed: '+n
    assert digest(HERE/'00_inputs/case_manifest.csv')==p['case_manifest_sha256']
    return p

def complete(folder):
    if not (folder/'completion.json').exists():return False
    d=json.loads((folder/'completion.json').read_text(encoding='utf-8'));assert d['status']=='COMPLETE'
    for n,h in d['files_sha256'].items():assert digest(folder/n)==h
    return True

def metrics(y,p,threshold):
    tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return dict(PR_AUC=float(average_precision_score(y,p)),ROC_AUC=float(roc_auc_score(y,p)),TSS=float(tp/(tp+fn)+tn/(tn+fp)-1),F1=float(f1_score(y,p>=threshold,zero_division=0)),Brier_Score=float(brier_score_loss(y,p)),Log_Loss=float(log_loss(y,np.clip(p,1e-7,1-1e-7))))
