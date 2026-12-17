from common89 import *
import joblib
def model_path(species):return HERE/'02_models'/species.replace(' ','_')
def get_model(species):return model_path(species)
def fit_model(job):
    s=job['species'];out=model_path(s);out.mkdir(parents=True,exist_ok=True)
    if complete(out):return
    data=base.data_for(s);X=data[ex.BIO_COLS].to_numpy(np.float32);y=data.label.to_numpy(int)
    oof=oldjobs.align(base.main_oof(s),data[['Stable_Sample_ID','label']].rename(columns={'label':'Observed'}))
    pre=base.prep(X,y,142);guide=oof.RF.to_numpy()
    for kind in ['Full','LC']:base.neural(out/'neural',X,y,X[:2],pre,142,guide,kind=kind,save_weights=True)
    factory=base.RandomForestClassifier
    rf=factory(n_estimators=500,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=142).fit(pre['scaled'],y)
    gam=base.make_gam(142,1.,5).fit(X,y)
    weights=base.select_three_model_weights(y,guide,oof['L-Conformer SeedMean'].to_numpy(),oof.GAM.to_numpy())
    cols={'RF':'RF','L-Conformer':'L-Conformer SeedMean',MAIN:base.c.MAIN,'GAM':'GAM','Equal3':'Equal3 SeedMean','Weighted3':'Weighted3 SeedMean'}
    thresholds={m:ex.select_threshold(y,oof[col].to_numpy()) for m,col in cols.items()}
    w=weights['rf']*guide+weights['lc']*oof['L-Conformer SeedMean'].to_numpy()+weights['gam']*oof.GAM.to_numpy()
    thresholds['Weighted3']=ex.select_threshold(y,w)
    for obj,name in [(pre,'preprocessor.joblib'),(rf,'RF.joblib'),(gam,'GAM.joblib')]:base.save_joblib(obj,out/name)
    atomic(dict(species=s,alpha=float((y==0).mean()),weights=weights,thresholds=thresholds,n=len(y),p=19,
        model='Frozen74',field_labels_never_used_for_base_training=True,guide='Refitted fivefold RF guidance'),out/'bundle.json')
    files=[str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and p.name!='completion.json' and '.tmp' not in p.name]
    commit(out,files)
def prediction(job):
    s=job['species'];out=folder(job);out.mkdir(parents=True,exist_ok=True)
    path=get_model(s);assert complete(path)
    bundle=oldjobs.load_bundle(path)
    data=pd.read_parquet(HERE/'01_data/external_PA_audited.parquet');data=data[data.Species.eq(s)]
    climate=pd.read_parquet(HERE/'01_data/coordinate_profile_features.parquet');climate=climate[climate.Plot_ID.isin(data.Plot_ID)&climate.Climate_Valid].copy()
    result=[]
    for profile,g in climate.groupby('Profile',sort=False):
        check_pause();q=oldjobs.predict(bundle,g[ex.BIO_COLS].to_numpy(np.float32))
        frame=g[['Plot_ID','Profile','dx','dy']].copy()
        for m,p in q.items():frame[m]=p
        result.append(frame)
    scores=pd.concat(result,ignore_index=True);scores.to_parquet(out/'profile_predictions.parquet',index=False)
    check=data.merge(scores[scores.Profile.eq('center')].drop(columns=['Profile','dx','dy']),on='Plot_ID',how='left',validate='many_to_one')
    check.to_parquet(out/'PA_center_predictions.parquet',index=False)
    atomic(dict(model_folder=str(path),model_bundle_sha256=digest(path/'bundle.json'),no_PA_outcome_model_selection=True,location_accuracy_unknown=True),out/'audit.json')
    commit(out,['profile_predictions.parquet','PA_center_predictions.parquet','audit.json'])
def calibrate(job):
    out=folder(job);out.mkdir(parents=True,exist_ok=True)
    pred=folder(dict(id=job['prediction_job']));assert complete(pred)
    f=pd.read_parquet(pred/'PA_center_predictions.parquet');f=f[f.Dataset.eq(job['dataset'])&f[job['eligibility_column']]].reset_index(drop=True)
    rows=[];rawrows=[]
    for model in CORE:
        if len(f):
            values=base.metrics(f.Observed.to_numpy(int),f[model].to_numpy(),job['thresholds'][model])
            rawrows.append(dict(Dataset=job['dataset'],Analysis=job['analysis'],Species=job['species'],Model=model,N=len(f),Presences=int(f.Observed.sum()),**values))
    pd.DataFrame(rawrows).to_csv(out/'raw_metrics.csv',index=False)
    if job['calibration_status']!='ELIGIBLE':
        atomic(dict(status=job['calibration_status'],reason=job.get('reason'),N=len(f),raw_metrics_only=True),out/'feasibility.json')
        commit(out,['raw_metrics.csv','feasibility.json']);return
    with np.load(HERE/job['split_path']) as z:folds=z['folds'].copy();groups=z['groups'].copy();ids=z['Plot_ID'].astype(str)
    assert np.array_equal(f.Plot_ID.astype(str),ids)
    y=f.Observed.to_numpy(int);methods=['Identity','InterceptOnly','MonoLogit','NestedSelect'];predictions=f[['Dataset','Plot_ID','Species','Observed']].copy();predictions['Calibration_Fold']=folds
    selected=[];parameters=[];blockrows=[];curves=[]
    for model in CORE:
        p=f[model].to_numpy();q={m:np.full(len(f),np.nan) for m in methods};ref=np.full(len(f),np.nan)
        for fold in np.unique(folds):
            check_pause();A=folds!=fold;V=~A
            assert not set(groups[A])&set(groups[V])
            choice,detail=choose_nested(p[A],y[A],groups[A])
            selected.append(dict(Model=model,Fold=int(fold),Choice=choice,Training_N=int(A.sum()),**detail))
            for method in methods:
                used=choice if method=='NestedSelect' else method
                pars=fit_calibration(p[A],y[A],used)
                q[method][V]=apply_calibration(p[V],pars)
                parameters.append(dict(Model=model,Method=method,Fold=int(fold),Intercept=pars[0],Slope=pars[1],Selected=used,N_Fit=int(A.sum()),N_Test=int(V.sum())))
            ref[V]=(y[A].sum()+.5)/(A.sum()+1.)
        for method in methods:
            assert np.isfinite(q[method]).all()
            predictions[model+' | '+method]=q[method]
            rows.append(dict(Dataset=job['dataset'],Analysis=job['analysis'],Species=job['species'],Model=model,Method=method,N=len(f),**probability_metrics(y,q[method])))
            _,curve=base.equal_count_calibration_curve(y,q[method],10)
            for record in curve.to_dict('records'):curves.append(dict(Model=model,Method=method,**record))
        for record in block_difference(y,q['NestedSelect'],q['Identity'],groups):
            blockrows.append(dict(Dataset=job['dataset'],Analysis=job['analysis'],Species=job['species'],Model=model,**record))
    rows.append(dict(Dataset=job['dataset'],Analysis=job['analysis'],Species=job['species'],Model='PA prevalence',Method='Reference',N=len(f),**probability_metrics(y,ref)))
    predictions['PA prevalence']=ref
    pd.DataFrame(rows).to_csv(out/'calibration_metrics.csv',index=False);pd.DataFrame(parameters).to_csv(out/'parameters.csv',index=False)
    pd.DataFrame(blockrows).to_csv(out/'spatial_block_difference_CI.csv',index=False);pd.DataFrame(curves).to_csv(out/'reliability_bins.csv',index=False)
    predictions.to_parquet(out/'crossfitted_predictions.parquet',index=False)
    atomic(selected,out/'inner_choices.json');atomic(dict(status='COMPLETE',N=len(f),folds=int(folds.max()+1),outer_groups_disjoint=True,selection_inner_spatial_only=True),out/'feasibility.json')
    commit(out,['raw_metrics.csv','calibration_metrics.csv','parameters.csv','spatial_block_difference_CI.csv','reliability_bins.csv','crossfitted_predictions.parquet','inner_choices.json','feasibility.json'])
def run(job):
    check_pause();out=folder(job);out.mkdir(parents=True,exist_ok=True)
    if complete(out):return
    if job['kind']=='model':
        fit_model(job)
        atomic(dict(model_folder=str(model_path(job['species'])),model_completion_sha256=digest(model_path(job['species'])/'completion.json')),out/'model_pointer.json')
        commit(out,['model_pointer.json'])
    elif job['kind']=='prediction':prediction(job)
    elif job['kind']=='calibration':calibrate(job)
    base.prior.clear_cache()
