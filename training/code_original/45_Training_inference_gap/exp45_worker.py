from exp45_common import *

def score_predictions(qs,rfs,alpha,gamma,mode,weight,link):
    neural=np.stack([core.posterior(q,alpha,gamma) for q in qs]) if link=='PosteriorMap' else np.stack(qs)
    rf=np.stack(rfs)
    if mode=='SeedMean':neural=neural.mean(axis=0,keepdims=True);rf=rf.mean(axis=0,keepdims=True)
    return neural,rf,(1-weight)*rf+weight*neural

def run(species,stage,selected=None):
    torch.set_num_threads(1);protocol();verify_sources(species);folder=HERE/'01_cases'/stage/species.replace(' ','_');folder.mkdir(parents=True,exist_ok=True)
    if complete(folder):return
    train,X,y,splits,preps,archive=core.previous.load_species(species);rows=[];predictions=[];choices=[];diagnostics=[];started=time.perf_counter()
    plans=[(s,'Full') for s in SPECS] if stage=='development' else [(BASE_SPEC,'Full'),(selected,'Full')]+([(selected,v) for v in VARIANTS] if stage=='matched' else [])
    plans=list({(s['model_id'],v):(s,v) for s,v in plans}.values())
    for j,(A,V) in enumerate(splits):
        prep=preps[j];alpha=float((y[A]==0).mean());ids=train.iloc[V].Stable_Sample_ID.to_numpy();local={}
        for spec,variant in plans:
            sig=recipe(spec,variant);mask=np.arange(19) if variant=='NoL1' else prep['selected'];identity=json.dumps(dict(signature=sig,mask=mask.tolist()),sort_keys=True)
            if identity not in local:
                qs=[];rfs=[];origins=[];seconds=[]
                for offset in OFFSETS:
                    q,origin,sec=cached_nn(species,j,offset,X[A],y[A],X[V],prep,mask,spec,variant);qs.append(q);rfs.append(archive[offset].RF.to_numpy()[V]);origins.append(origin);seconds.append(sec)
                    print('FIT_COMPLETE',stage,species,spec['id'],variant,j,offset,origin,round(sec,2),flush=True)
                local[identity]=(qs,rfs,origins,seconds)
                mapped=np.stack([core.posterior(q,alpha,sig['gamma']) for q in qs]);rfarr=np.stack(rfs)
                diagnostics.append(dict(Species=species,J=j,Training=spec['id'],Variant=variant,Mean_SD_Seed_NN=float(mapped.std(axis=0).mean()),Mean_SD_Seed_RF=float(rfarr.std(axis=0).mean()),Mean_RF_NN_Abs_Difference=float(np.abs(mapped-rfarr).mean()),Members=3))
            qs,rfs,origins,seconds=local[identity]
            choices.append(dict(Species=species,J=j,Arm=spec['model_id'],Variant=variant,N_Selected=len(mask),Selected=json.dumps(mask.tolist()),Gamma=sig['gamma'],LR=sig['lr'],Epochs=sig['epochs']))
            for link in ['PosteriorMap','Raw']:
                nns,rfs_eval,fusions=score_predictions(qs,rfs,alpha,sig['gamma'],spec['mode'],spec['weight'],link)
                for k,(nn,rf,fused) in enumerate(zip(nns,rfs_eval,fusions)):
                    offset=OFFSETS[k] if spec['mode']=='Single' else -1
                    row=dict(Species=species,Stage=stage,Arm=spec['model_id'],Training=spec['id'],Variant=variant,Link=link,Mode=spec['mode'],Weight=spec['weight'],Gamma=sig['gamma'],LR=sig['lr'],Epochs=sig['epochs'],Members=1 if spec['mode']=='Single' else 3,Inner_Fold=j,Init_Offset=offset,N_Selected=len(mask),Outer_Test_Evaluated=False)
                    for branch,p in [('Fused',fused),('Neural',nn),('RF',rf)]:
                        for metric,value in metric_scores(y[V],p).items():row[metric+'_'+branch]=value
                    rows.append(row);part=pd.DataFrame(dict(Stable_Sample_ID=ids,Observed=y[V],Neural=nn,RF=rf,Fused=fused))
                    for name,value in dict(Arm=spec['model_id'],Variant=variant,Link=link,Mode=spec['mode'],Weight=spec['weight'],J=j,Init_Offset=offset,Members=row['Members']).items():part[name]=value
                    predictions.append(part)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);pd.concat(predictions,ignore_index=True).to_parquet(folder/'predictions.parquet',index=False);pd.DataFrame(choices).to_csv(folder/'selectors.csv',index=False);pd.DataFrame(diagnostics).to_csv(folder/'seed_diagnostics.csv',index=False)
    atomic_json(dict(seconds=time.perf_counter()-started,stage=stage,offsets=OFFSETS,selected=selected,outer_test_evaluated=False),folder/'execution.json')
    files=['metrics.csv','predictions.parquet','selectors.csv','seed_diagnostics.csv','execution.json'];atomic_json(dict(status='COMPLETE',species=species,stage=stage,files_sha256={n:digest(folder/n) for n in files}),folder/'completion.json')
