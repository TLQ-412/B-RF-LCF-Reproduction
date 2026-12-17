from common85 import *
from scipy.special import expit

def align(frame,reference):
    assert not frame.Stable_Sample_ID.duplicated().any()
    out=frame.set_index('Stable_Sample_ID').loc[reference.Stable_Sample_ID].reset_index()
    assert len(out)==len(reference) and np.array_equal(out.Observed,reference.Observed)
    return out

def sensitivity(job):
    out=folder(job);out.mkdir(parents=True,exist_ok=True);setting=SCENARIOS[job['scenario']];species=job['species'];fold=job['fold']
    data=pd.read_parquet(ROOT/'sensitivity'/job['scenario']/(species.replace(' ','_')+'.parquet'))
    with np.load(ROOT/'sensitivity'/job['scenario']/species.replace(' ','_')/f'fold{fold:02d}.npz') as z:splits={k:z[k].copy() for k in z.files}
    X=data[ex.BIO_COLS].to_numpy(np.float32);y=data.label.to_numpy(int);T=splits['train'];V=splits['test'];groups=splits['groups']
    assert not set(groups[T])&set(groups[V]);oof=np.full(len(T),np.nan);rf_oof=np.full(len(T),np.nan)
    for j in [0,1]:
        check_pause();aa=splits[f'inner{j}_fit'];vv=splits[f'inner{j}_val'];A=T[aa];B=T[vv];seed=setting['seed']+100*fold+j
        pre=prep(X[A],y[A],seed);guide=rf_guidance(out/f'guide_inner{j}.npz',X[A],y[A],groups[A],seed)
        nn=neural(out/f'inner{j}',X[A],y[A],X[B],pre,seed,guide)
        rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=seed)
        rf.fit(pre['scaled'],y[A]);q=rf.predict_proba(pre['scaler'].transform(X[B]).astype(np.float32))[:,1]
        rf_oof[vv]=q;oof[vv]=.5*(q+nn)
    assert np.isfinite(oof).all() and np.isfinite(rf_oof).all()
    seed=setting['seed']+fold;pre=prep(X[T],y[T],seed)
    nn=neural(out/'final',X[T],y[T],X[V],pre,seed,rf_oof)
    rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=seed).fit(pre['scaled'],y[T])
    q=rf.predict_proba(pre['scaler'].transform(X[V]).astype(np.float32))[:,1];full=.5*(q+nn)
    tr=data.iloc[T][['Stable_Sample_ID']].copy();tr['Observed']=y[T];tr[MAIN]=oof;tr['RF']=rf_oof
    te=data.iloc[V][['Stable_Sample_ID']].copy();te['Observed']=y[V];te[MAIN]=full;te['RF']=q;rows=[]
    thresholds={m:ex.select_threshold(y[T],tr[m].to_numpy()) for m in [MAIN,'RF']}
    atomic(dict(only_trainingOOF=True,thresholds=thresholds,no_model_HPO=True),out/'selection.json')
    for m in [MAIN,'RF']:rows.append(dict(Species=species,Fold=fold,Scenario=job['scenario'],Model=m,Threshold=thresholds[m],**metrics(y[V],te[m],thresholds[m])))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);tr.to_parquet(out/'training_oof.parquet',index=False);te.to_parquet(out/'predictions.parquet',index=False)
    commit(out,['metrics.csv','training_oof.parquet','predictions.parquet','selection.json'],logical_NNfits=9)
    prior.clear_cache()

def load_bundle(path):
    meta=json.loads((path/'bundle.json').read_text(encoding='utf-8'));pre=joblib.load(path/'preprocessor.joblib');models={}
    for kind in ['Full','LC']:
        models[kind]=[]
        for offset in [0,1000,2000]:
            model=build(pre['selected'],142,offset,knotted(pre),kind)
            model.load_state_dict(torch.load(path/'neural'/kind/f'offset{offset}'/'weights.pt',map_location=c.core.DEVICE,weights_only=True));model.eval();models[kind].append(model)
    return dict(pre=pre,models=models,rf=joblib.load(path/'RF.joblib'),gam=joblib.load(path/'GAM.joblib'),meta=meta)
def raw_neural(bundle,X,kind='Full'):
    result=[]
    with torch.no_grad(),torch.jit.optimized_execution(False):
        for start in range(0,len(X),2048):
            check_pause();xx=torch.from_numpy(bundle['pre']['scaler'].transform(X[start:start+2048]).astype(np.float32)).to(c.core.DEVICE)
            probs=[torch.sigmoid(model(xx)).cpu().numpy() for model in bundle['models'][kind]]
            if kind=='Full':probs=[prior.prev.prev.base.core.posterior(q,bundle['meta']['alpha'],2.) for q in probs]
            result.append(np.mean(probs,axis=0))
    return np.concatenate(result)
def predict(bundle,X):
    nn=raw_neural(bundle,X);lc=raw_neural(bundle,X,'LC')
    rf=bundle['rf'].predict_proba(bundle['pre']['scaler'].transform(X).astype(np.float32))[:,1]
    gam=predict_positive(bundle['gam'],X)
    return six_predictions(rf,lc,gam,.5*(rf+nn),bundle['meta']['weights'])

def probability_errors(y,p):
    ece,_=equal_count_calibration_curve(np.asarray(y,int),np.asarray(p),10)
    return dict(**metrics(y,p),ECE=float(ece))

def pa_analysis(bundle,species,out):
    rawrows=[];calrows=[];feasibility=[];all_predictions=[]
    for source in ['02_named_PA','03_named_PA_forest']:
        frame=pd.read_parquet(ROOT/'external'/source/'external_PA.parquet')
        frame=frame[frame.Species.eq(species)].reset_index(drop=True)
        if frame.empty:continue
        q=predict(bundle,frame[ex.BIO_COLS].to_numpy(np.float32));y=frame.Observed.to_numpy(int)
        for model,values in q.items():
            frame[model]=values
            met=probability_errors(y,values);threshold_metrics=metrics(y,values,bundle['meta']['thresholds'][model])
            met.update({k:threshold_metrics[k] for k in ['TSS','F1']})
            rawrows.append(dict(Scope=source,Species=species,Model=model,N=len(y),Minority=int(min(y.sum(),len(y)-y.sum())),**met))
        path=out/source;path.mkdir(exist_ok=True);frame.to_parquet(path/'raw_predictions.parquet',index=False)
        groups=pd.factorize(frame.Group100,sort=True)[0]
        if min(y.sum(),len(y)-y.sum())<10:
            feasibility.append(dict(Scope=source,Species=species,Status='INSUFFICIENT_MINORITY10'));all_predictions.append(frame);continue
        try:
            ref,folds,refpars=spatial_cross_fitted_prevalence(y,groups,5,142)
        except ValueError as error:
            feasibility.append(dict(Scope=source,Species=species,Status='SPATIAL_FOLDS_INFEASIBLE',Reason=str(error)));all_predictions.append(frame);continue
        frame['Calibration_Fold']=folds;frame['PA prevalence']=ref
        assert pd.DataFrame(dict(g=groups,f=folds)).groupby('g').f.nunique().eq(1).all()
        refpars.to_csv(path/'prevalence_parameters.csv',index=False)
        calrows.append(dict(Scope=source,Species=species,Model='PA prevalence',Variant='Reference',**probability_errors(y,ref)))
        for model in CORE:
            cal,ids,pars,mapping=spatial_cross_fitted_calibration(y,q[model],groups,5,142,1.)
            assert np.array_equal(ids,folds)
            for fold in np.unique(folds):
                assert not set(groups[folds==fold])&set(groups[folds!=fold])
            frame[model+' Recalibrated']=cal;pars.to_csv(path/(model+'_parameters.csv'),index=False)
            atomic(mapping,path/(model+'_mapping_ONLY_NOT_EVALUATED.json'))
            for variant,values in [('Raw',q[model]),('Recalibrated',cal)]:
                calrows.append(dict(Scope=source,Species=species,Model=model,Variant=variant,**probability_errors(y,values)))
        frame.to_parquet(path/'crossfitted_predictions.parquet',index=False)
        feasibility.append(dict(Scope=source,Species=species,Status='COMPLETE',Folds=int(folds.max()+1)))
        all_predictions.append(frame)
    pd.DataFrame(rawrows).to_csv(out/'PA_raw_metrics.csv',index=False);pd.DataFrame(calrows).to_csv(out/'PA_calibration_metrics.csv',index=False);atomic(feasibility,out/'PA_feasibility.json')
    if all_predictions:
        frame=pd.concat(all_predictions,ignore_index=True);frame.to_parquet(out/'PA_predictions.parquet',index=False)
        labels=pd.read_parquet(ROOT/'external/04_PA_landcover/labels.parquet')
        keys=['Source','Plot_ID','Species'];labels=labels[keys+['LCDB_Context']].drop_duplicates(keys)
        joined=frame.merge(labels,on=keys,how='left',validate='one_to_one')
        assert joined.LCDB_Context.notna().all();joined.to_parquet(out/'PA_with_LCDB.parquet',index=False)
        rows=[]
        for (source,context),g in joined.groupby(['Source','LCDB_Context']):
            for model in CORE+['PA prevalence']:
                for variant,col in [('Raw',model),('Recalibrated',model+' Recalibrated')]:
                    if col not in g:continue
                    valid=g[col].notna();s=g[valid]
                    if s.empty:continue
                    rows.append(dict(Species=species,Source=source,Context=context,Model=model,Variant=variant,N=len(s),**probability_errors(s.Observed,s[col])))
        pd.DataFrame(rows).to_csv(out/'LCDB_error_metrics.csv',index=False)

def production(job):
    out=folder(job);out.mkdir(parents=True,exist_ok=True);species=job['species'];data=data_for(species)
    X=data[ex.BIO_COLS].to_numpy(np.float32);y=data.label.to_numpy(int);oof=main_oof(species)
    oof=align(oof,data[['Stable_Sample_ID','label']].rename(columns={'label':'Observed'}))
    guide=oof.RF.to_numpy();pre=prep(X,y,142)
    neural(out/'neural',X,y,X[:2],pre,142,guide,save_weights=True)
    neural(out/'neural',X,y,X[:2],pre,142,guide,kind='LC',save_weights=True)
    if not (out/'bundle.json').exists():
        check_pause();started=time.perf_counter()
        rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=142).fit(pre['scaled'],y)
        gam=make_gam(142,1.,5).fit(X,y)
        weights=select_three_model_weights(y,guide,oof['L-Conformer SeedMean'].to_numpy(),oof.GAM.to_numpy())
        cols={'RF':'RF','L-Conformer':'L-Conformer SeedMean',MAIN:c.MAIN,'GAM':'GAM','Equal3':'Equal3 SeedMean','Weighted3':'Weighted3 SeedMean'}
        thresholds={m:ex.select_threshold(y,oof[col].to_numpy()) for m,col in cols.items()}
        # Weighted production uses its own weights chosen on main5foldOOF; threshold recomputed accordingly.
        weighted=weights['rf']*guide+weights['lc']*oof['L-Conformer SeedMean'].to_numpy()+weights['gam']*oof.GAM.to_numpy()
        thresholds['Weighted3']=ex.select_threshold(y,weighted)
        save_joblib(pre,out/'preprocessor.joblib');save_joblib(rf,out/'RF.joblib');save_joblib(gam,out/'GAM.joblib')
        atomic(dict(species=species,alpha=float((y==0).mean()),weights=weights,thresholds=thresholds,model='Frozen74',n=len(y),p=19,RF_GAM_seconds=time.perf_counter()-started,
            fullfit_scope='Descriptive and external projection; no primary CV replacement',oof_source='Five RF folds refitted, fixed non-RF training scores for weights and thresholds'),out/'bundle.json')
    bundle=load_bundle(out);pa_analysis(bundle,species,out)
    files=[str(f.relative_to(out)) for f in out.rglob('*') if f.is_file() and f.name not in ['completion.json','active_worker.json','run.log'] and '.tmp' not in f.name]
    commit(out,files,species=species,main74_unchanged=True)
    prior.clear_cache()

def external3(job):
    """Named independent3-predictor substitute, never labelled literal Elith13 reproduction."""
    out=folder(job);out.mkdir(parents=True,exist_ok=True);root=ROOT/'external/05_NZEnvDS3_benchmark'
    species=job['species'];res=job['resolution'];features=['precip_driestQtr','solRad_winter','temp_minColdMonth']
    master=ensure_sample_identity(pd.read_parquet(root/f'CHR_background_{res}m.parquet'));data=ex.prepare_species_dataset(master,species,10,1000,142)
    X=data[features].to_numpy(np.float32);y=data.label.to_numpy(int);groups=ex.make_spatial_groups(data,100000)
    old=root/f'{res}m'/species.replace(' ','_');tr=pd.read_parquet(old/'training_spatial_oof.parquet');te=pd.read_parquet(old/'external_PA_predictions.parquet')
    aligned=tr.set_index('Stable_Sample_ID').loc[data.Stable_Sample_ID]
    assert np.array_equal(aligned.label,y)
    folds=ex.valid_inner_splits(X,y,groups,2,142,False);nn_oof=np.full(len(y),np.nan)
    for j,(A,V) in enumerate(folds):
        pre=prep(X[A],y[A],142+j);guide=rf_guidance(out/f'guide_inner{j}.npz',X[A],y[A],groups[A],142+j)
        nn_oof[V]=neural(out/f'inner{j}',X[A],y[A],X[V],pre,142+j,guide)
    assert np.isfinite(nn_oof).all()
    guide=aligned.RF.to_numpy();pre=prep(X,y,142)
    nn=neural(out/'final',X,y,te[features].to_numpy(np.float32),pre,142,guide)
    op={MAIN:.5*(guide+nn_oof)};tp={MAIN:.5*(te.RF.to_numpy()+nn)}
    mapping={'RF':'RF','L-Conformer':'L-Conformer','GAM':'GAM','Equal3':'RF-GAM-LC Equal Ensemble','Weighted3':'RF-GAM-LC OOF-Weighted Ensemble'}
    for display,col in mapping.items():op[display]=aligned[col].to_numpy();tp[display]=te[col].to_numpy()
    thresholds={m:ex.select_threshold(y,q) for m,q in op.items()}
    atomic(dict(thresholds=thresholds,training_only=True,predictors=features,method='Frozen74 mechanism ported to p3; different feature basis, not frozenBio19 transfer; fixed recipe no HPO'),out/'selection.json')
    yy=te.Observed.to_numpy(int);pred=te[['obs_id','Observed']+features].copy();rows=[];calrows=[]
    for m in CORE:
        pred[m]=tp[m];rows.append(dict(Species=species,Resolution=res,Model=m,**metrics(yy,tp[m],thresholds[m])))
    env=pd.read_csv(root/'PA_environmental_groups.csv').set_index('PA_site_ID').loc[pred.obs_id].Environmental_Group.to_numpy()
    try:
        ref,ids,pars=spatial_cross_fitted_prevalence(yy,env,5,142);pred['Environment_Fold']=ids;pred['PA prevalence']=ref
        calrows.append(dict(Scope=f'External3_{res}m_environment_groups',Species=species,Model='PA prevalence',Variant='Reference',**probability_errors(yy,ref)))
        for m in CORE:
            cal,folds,params,mapping=spatial_cross_fitted_calibration(yy,tp[m],env,5,142,1.);assert np.array_equal(folds,ids)
            pred[m+' Recalibrated']=cal;params.to_csv(out/(m+'_calibration.csv'),index=False)
            for variant,q in [('Raw',tp[m]),('Recalibrated',cal)]:
                calrows.append(dict(Scope=f'External3_{res}m_environment_groups',Species=species,Model=m,Variant=variant,**probability_errors(yy,q)))
    except ValueError as exc:atomic(dict(status='ENVIRONMENT_CROSSFIT_INFEASIBLE',reason=str(exc)),out/'calibration_gap.json')
    pred.to_parquet(out/'external_predictions.parquet',index=False);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.DataFrame(calrows).to_csv(out/'calibration_metrics.csv',index=False)
    commit(out,[str(f.relative_to(out)) for f in out.glob('*') if f.is_file() and f.name not in ['completion.json','active_worker.json','run.log']],no_PA_coordinates=True,not_spatial_calibration=True)
    prior.clear_cache()
