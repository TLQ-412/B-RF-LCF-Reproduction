"""Interpretation and full-sample projections at the published grid cells."""
from common85 import *
from threadpoolctl import threadpool_limits
def illustration(job):
    from jobs85 import load_bundle,predict,raw_neural
    import rasterio
    from rasterio.windows import from_bounds,Window
    from rasterio.enums import Resampling
    from contextlib import ExitStack
    species=job['species'];out=folder(job);out.mkdir(parents=True,exist_ok=True)
    parent=folder(dict(id=job['depends_on']));assert complete(parent)
    bundle=load_bundle(parent);data=data_for(species);X=data[ex.BIO_COLS].to_numpy(np.float32);y=data.label.to_numpy(int);rng=np.random.default_rng(142)
    if not (out/'permutation_importance.csv').exists():
        baseline=average_precision_score(y,predict(bundle,X)[MAIN]);rows=[]
        for j,feature in enumerate(ex.BIO_COLS):
            drops=[]
            for repeat in range(20):
                check_pause();xp=X.copy();xp[:,j]=rng.permutation(xp[:,j]);drops.append(baseline-average_precision_score(y,predict(bundle,xp)[MAIN]))
            rows.append(dict(Feature=feature,Mean_AP_Drop=np.mean(drops),SD=np.std(drops,ddof=1)))
        pd.DataFrame(rows).to_csv(out/'permutation_importance.csv',index=False)
    if not (out/'response_curves.csv').exists():
        rows=[]
        for j,feature in enumerate(ex.BIO_COLS):
            check_pause();v=np.linspace(X[:,j].min(),X[:,j].max(),50);xx=np.tile(np.median(X,axis=0),(50,1));xx[:,j]=v;q=predict(bundle,xx)[MAIN]
            rows.extend(dict(Feature=feature,Value=a,Score=b) for a,b in zip(v,q))
        pd.DataFrame(rows).to_csv(out/'response_curves.csv',index=False)
    if not (out/'SHAP.npz').exists():
        import shap
        rng=np.random.default_rng(142);bgids=rng.choice(len(X),min(40,len(X)),replace=False);ids=rng.choice(len(X),min(60,len(X)),replace=False);bg=X[bgids];xx=X[ids]
        def nn(a):return raw_neural(bundle,np.asarray(a,np.float32))
        def rf(a):return bundle['rf'].predict_proba(bundle['pre']['scaler'].transform(np.asarray(a,np.float32)).astype(np.float32))[:,1]
        ex.seed_everything(142);kernel=shap.KernelExplainer(nn,bg)
        sv=np.asarray(kernel.shap_values(xx,nsamples=256,silent=True));base=float(np.asarray(kernel.expected_value).squeeze());error=float(np.max(np.abs(base+sv.sum(axis=1)-nn(xx))))
        assert error<.001,error
        save_npz(out/'SHAP.npz',values=sv,base=base,explained=xx,background=bg,explained_ID=data.iloc[ids].Stable_Sample_ID.to_numpy(str),background_ID=data.iloc[bgids].Stable_Sample_ID.to_numpy(str))
        atomic(dict(status='PASS',additivity_max_error=error,method='KernelSHAP on mappedEMAmean3 neural branch; 40background/60samples/256coalitions; descriptive'),out/'SHAP_audit.json')
    from maxent_compatibility import install_maxent_compatibility
    install_maxent_compatibility(ex)
    pars=json.loads((ROOT/'map_parameters.json').read_text())
    classical={}
    for code,name in [('XGB','XGBoost'),('BRT','BRT'),('MAXENT','MaxEnt'),('LASSO','Lasso')]:
        with threadpool_limits(limits=4):
            classical[name]=ex.fit_baseline(code,X,y,142,pars[name])
    names=[MAIN,'RF','L-Conformer','XGBoost','BRT','MaxEnt','Lasso','Full minus RF']
    if not (out/'suitability_maps.tif').exists():
        with ExitStack() as stack:
            points=pd.read_parquet(ROOT/'projection.parquet')
            ref=stack.enter_context(rasterio.open(TRAINING.parent/'Data_S1/maps/paired_suitability_WGS84.tif'))
            # The main map uses rounded offsets and lengths, unlike the wider S1 footprint.
            transform=rasterio.Affine(0.00833333333333333,0.,-178.83333333333334,0.,-0.00833333333333333,-29.225)
            win=from_bounds(166,-47.5,179,-34,transform).round_offsets().round_lengths()
            transform=rasterio.windows.transform(win,transform)
            width,height=int(win.width),int(win.height)
            profile=dict(driver='GTiff',crs='EPSG:4326',width=width,height=height,transform=transform,count=8,dtype='float32',nodata=np.nan,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
            rr,cc=map(np.asarray,rasterio.transform.rowcol(transform,points.Longitude,points.Latitude))
            assert len(rr)==416993 and rr.min()>=0 and rr.max()<height and cc.min()>=0 and cc.max()<width
            mask=np.zeros((height,width),bool)
            mask[rr,cc]=True
            assert np.array_equal(np.nonzero(mask),np.asarray([rr,cc]))
            predictors=points[ex.BIO_COLS].to_numpy('float32')
            tiles=out/'tiles';tiles.mkdir(exist_ok=True)
            for row in range(0,height,128):
                check_pause();path=tiles/f'{row:04d}.npz'
                if path.exists():continue
                n=min(128,height-row)
                valid=mask[row:row+n]
                v=predictors[(rr>=row)&(rr<row+n)]
                result=np.full((8,n,width),np.nan,np.float32);outputs={m:[] for m in names}
                for start in range(0,len(v),8192):
                    check_pause();xx=v[start:start+8192];q=predict(bundle,xx)
                    for m in ['XGBoost','BRT','MaxEnt','Lasso']:q[m]=ex.predict_baseline(classical[m],xx)
                    q['Full minus RF']=q[MAIN]-q['RF']
                    for m in names:outputs[m].append(q[m])
                if len(v):
                    for i,m in enumerate(names):result[i][valid]=np.concatenate(outputs[m])
                save_npz(path,values=result)
            temporary=out/'suitability_maps.tif.tmp'
            with rasterio.open(temporary,'w',**profile) as dst:
                for i,name in enumerate(names,1):dst.set_band_description(i,name)
                dst.update_tags(Species=species,Scope='Relative suitability descriptive fullfit; not occurrence probability')
                for row in range(0,height,128):
                    with np.load(tiles/f'{row:04d}.npz') as z:dst.write(z['values'],window=Window(0,row,width,z['values'].shape[1]))
            os.replace(temporary,out/'suitability_maps.tif')
    commit(out,['permutation_importance.csv','response_curves.csv','SHAP.npz','SHAP_audit.json','suitability_maps.tif'])
