"""Train six comparable methods on CHR/BG; evaluate named published forest PA."""
from pathlib import Path
import sys,json,time
from dataclasses import asdict
import numpy as np
import pandas as pd
import torch,joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common85 import ROOT, atomic as atomic_json, digest
from brflcf.calibration_context import equal_count_calibration_curve
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss
from brflcf import experiment as ex
from brflcf.residual_experiment import fixed_l_conformer_params
from brflcf.comparative_experiments import oof_components,select_three_model_weights,make_gam,predict_positive,model_probabilities
from brflcf.calibration_context import spatial_cross_fitted_calibration,spatial_cross_fitted_prevalence
OUT=ROOT/'external/05_NZEnvDS3_benchmark'
FEATURES=['precip_driestQtr','solRad_winter','temp_minColdMonth']

def probability_metrics(y,p):
    ece,curve=equal_count_calibration_curve(y,p,10)
    return {'PR_AUC':float(average_precision_score(y,p)),'ROC_AUC':float(roc_auc_score(y,p)),'Brier_Score':float(brier_score_loss(y,p)),'Log_Loss':float(log_loss(y,np.clip(p,1e-7,1-1e-7))),'ECE':float(ece)}

def main(species_filter=None):
    torch.set_num_threads(4)
    mapping=pd.read_csv(OUT/'nine_named_species_crosswalk.csv')
    if species_filter is not None:mapping=mapping[mapping.PreferredName.eq(species_filter)]
    pa=pd.read_parquet(OUT/'published_PA_3predictors.parquet')
    env_groups=KMeans(n_clusters=20,n_init=20,random_state=142).fit_predict(StandardScaler().fit_transform(pa[FEATURES]))
    pd.DataFrame({'PA_site_ID':pa.obs_id,'Environmental_Group':env_groups}).to_csv(OUT/'PA_environmental_groups.csv',index=False)
    all_metrics=[];all_cal=[];cal_status=[];done=0
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for resolution in [200,250]:
        master=pd.read_parquet(OUT/f'CHR_background_{resolution}m.parquet')
        for taxon in mapping.itertuples(index=False):
            species=taxon.PreferredName;folder=OUT/f'{resolution}m'/species.replace(' ','_');folder.mkdir(exist_ok=True,parents=True)
            checkpoint=folder/'completion.json'
            source_hashes={'train':digest(OUT/f'CHR_background_{resolution}m.parquet'),'PA':digest(OUT/'published_PA_3predictors.parquet')}
            if checkpoint.exists():
                assert json.loads(checkpoint.read_text(encoding='utf-8'))['source_hashes']==source_hashes
            else:
                started=time.monotonic();data=ex.prepare_species_dataset(master,species,10,1000,142)
                X=data[FEATURES].to_numpy(dtype=np.float32);y=data.label.to_numpy(dtype=int)
                groups=ex.make_spatial_groups(data,100000);params=fixed_l_conformer_params(60)
                observed,rf,lc,gam,inner,positions,runtime=oof_components(X,y,groups,2,params,device,142,False,1.,5)
                weights=select_three_model_weights(observed,rf,lc,gam)
                train_predictions=model_probabilities(rf,lc,gam,weights)
                oof=data.iloc[positions][['Stable_Sample_ID','x','y','label']].reset_index(drop=True)
                oof['Inner_Fold']=inner
                for model,p in train_predictions.items():oof[model]=p
                oof.to_parquet(folder/'training_spatial_oof.parquet',index=False)
                fitted=ex.fit_tl(X,y,params,device,142);gam_model=make_gam(142,1.,5).fit(X,y)
                paX=pa[FEATURES].to_numpy(dtype=np.float32);pa_y=pa[taxon.dataset_code].to_numpy(dtype=int)
                pa_lc,pa_rf=ex.predict_tl_components(fitted,paX);pa_gam=predict_positive(gam_model,paX)
                probs=model_probabilities(pa_rf,pa_lc,pa_gam,weights)
                pred=pa[['obs_id',*FEATURES]].copy();pred['Species']=species;pred['Observed']=pa_y
                records=[];cal_records=[];state=[]
                # Predictor extrapolation is observable even though PA coordinates are withheld.
                pred['Predictor_Outside_Training_Range']=((paX<X.min(axis=0))|(paX>X.max(axis=0))).any(axis=1)
                try:
                    reference,fold_ids,ref_parameters=spatial_cross_fitted_prevalence(pa_y,env_groups,5,142)
                    ref_parameters.to_csv(folder/'environment_group_prevalence_parameters.csv',index=False)
                    pred['Environment_Calibration_Fold']=fold_ids;pred['Environment_Crossfit_PA_Prevalence']=reference
                    record=probability_metrics(pa_y,reference);record.update(Species=species,Resolution_m=resolution,Model='PA prevalence reference',Variant='Reference',Folds=int(fold_ids.max()+1));cal_records.append(record)
                    can_calibrate=True
                except ValueError as error:
                    state.append({'Species':species,'Resolution_m':resolution,'Status':'ENVIRONMENT_GROUP_FOLDS_INFEASIBLE','Reason':str(error)});can_calibrate=False
                for model,p in probs.items():
                    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
                    pred[model]=p;threshold=ex.select_threshold(observed,train_predictions[model])
                    record=asdict(ex.evaluate_test_fold(species,0,0,model,y,pa_y,p,threshold,0,{'predictors':FEATURES,'weights':weights,'threshold':'training100kmOOF only'}))
                    record.update(Resolution_m=resolution,N_Training_Spatial_Groups=len(np.unique(groups)),N_Training_Inner_Folds=int(inner.max()+1),PA_Predictor_Extrapolation_Fraction=float(pred.Predictor_Outside_Training_Range.mean()))
                    records.append(record)
                    if can_calibrate:
                        calibrated,cf,coef,final=spatial_cross_fitted_calibration(pa_y,p,env_groups,5,142,1.)
                        assert np.array_equal(cf,fold_ids)
                        pred[model+' Environment_Recalibrated']=calibrated
                        coef.to_csv(folder/f'{model}_environment_group_calibration_parameters.csv',index=False)
                        atomic_json(final,folder/f'{model}_mapping_only_calibrator.json')
                        for variant,score in [('Raw',p),('Environment-group Recalibrated',calibrated)]:
                            record=probability_metrics(pa_y,score);record.update(Species=species,Resolution_m=resolution,Model=model,Variant=variant,Folds=int(cf.max()+1));cal_records.append(record)
                pred.to_parquet(folder/'external_PA_predictions.parquet',index=False)
                pd.DataFrame(records).to_csv(folder/'external_PA_metrics.csv',index=False)
                pd.DataFrame(cal_records).to_csv(folder/'environment_group_calibration_metrics.csv',index=False)
                if can_calibrate:state.append({'Species':species,'Resolution_m':resolution,'Status':'COMPLETE_ENVIRONMENT_GROUP_CROSSFIT','Folds':int(fold_ids.max()+1)})
                atomic_json(state,folder/'calibration_status.json')
                atomic_json({'status':'COMPLETE','species':species,'resolution_m':resolution,'source_hashes':source_hashes,'N_Train':len(data),'N_Train_Presence':int(y.sum()),'N_PA':len(pa),'N_PA_Presence':int(pa_y.sum()),'training_only_weights':weights,'runtime_seconds':time.monotonic()-started,'scope':'New3predictor named forest-survey benchmark; not frozenBio19 validation or Elith13 reproduction'},checkpoint)
                del fitted
                if torch.cuda.is_available():torch.cuda.empty_cache()
            all_metrics.append(pd.read_csv(folder/'external_PA_metrics.csv'));all_cal.append(pd.read_csv(folder/'environment_group_calibration_metrics.csv'))
            cal_status+=json.loads((folder/'calibration_status.json').read_text(encoding='utf-8'))
            done+=1
            print('NZENVDS3_COMPLETE',resolution,species,done,2*len(mapping),flush=True)
