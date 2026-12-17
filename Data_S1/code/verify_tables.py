"""Calculate S21-S23 from the paired scores. No training, network or GPU required."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

D = Path(__file__).resolve().parents[1]
M = ("B-RF-LCF", "RF")
P = ("WorldClim", "CHELSA")
K = ["Species", "Outer_Fold", "Stable_Sample_ID"]
def load(name):
    return pd.read_csv(D/name, float_precision="round_trip", encoding="utf-8-sig")
def check(test, message):
    if not test:
        raise ValueError(message)

def run(out=None, predictions=None):
    x = load("model_samples.csv")
    y = load("paired_outer_predictions.csv") if predictions is None else predictions.copy()
    values = load("CHELSA_predictors_at_points.csv")
    occ = load("occurrences_named.csv").assign(label=1)
    bg = load("background_points.csv")
    points = pd.concat([occ, bg], ignore_index=True).set_index("occurrenceID", verify_integrity=True)
    check(len(occ)==10084 and len(bg)==10000 and len(values)==20084, "Location counts")
    check(len(x)==len(y)==110924 and x.Species.nunique()==49, "Sample counts")
    for t in (x,y):
        check(not t.duplicated(["Species","Stable_Sample_ID"]).any(), "Sample uniqueness")
    a=x.merge(y,on=K,validate="1:1",suffixes=("","_score"))
    check(len(a)==len(x) and np.array_equal(a.Observed,a.Observed_score) and a.Observed.sum()==10084, "Key or label mismatch")
    check(np.array_equal(points.loc[a.occurrenceID,"label"], a.Observed), "Source labels")
    xy=["Longitude","Latitude"]
    np.testing.assert_allclose(points.loc[a.occurrenceID,xy],a[xy],atol=1e-11,rtol=0)
    check(values.occurrenceID.is_unique and set(values.occurrenceID)==set(points.index), "CHELSA identifiers")
    np.testing.assert_allclose(points.loc[values.occurrenceID,xy],values[xy],atol=1e-11,rtol=0)
    check(a.groupby(["Species","block_x","block_y"]).Outer_Fold.nunique().max()==1,"Spatial overlap")
    c=values.set_index("occurrenceID")[[f"bio{i}.tif" for i in range(1,20)]]
    hashes=load("sources/CHELSA_INPUT_HASHES.csv").set_index("Species")
    for sp, group in x.groupby("Species"):
        g=group.sort_values("Input_row")
        check(np.array_equal(g.Input_row,np.arange(len(g))),sp+" row order")
        matrix=c.loc[g.occurrenceID].to_numpy("<f4")
        check(hashlib.sha256(matrix.tobytes()).hexdigest()==hashes.at[sp,"PredictorSHA256"],sp+" matrix")
        for f in range(5):
            inner=g["Inner_val_outer_"+str(f)]
            check(np.array_equal(inner.eq(-1),g.Outer_Fold.eq(f)) and set(inner)=={-1,0,1},sp+" folds")
    lines=[]
    for (sp,f),g in a.groupby(K[:2],sort=True):
        for p in P:
            for m in M:
                v=g[p+"_"+m]
                check(v.between(0,1).all(),"Invalid score")
                lines.append(dict(Species=sp,Fold=f,Product=p,Model=m,Test_Rows=len(g),
                    Test_Presences=int(g.Observed.sum()),AP=average_precision_score(g.Observed,v),
                    ROC_AUC=roc_auc_score(g.Observed,v)))
    folds=pd.DataFrame(lines)
    check(len(folds)==980,"Fold coverage")
    v=folds.groupby(["Species","Product","Model"])[["AP","ROC_AUC"]].mean().unstack(["Product","Model"])
    v.columns=["_".join(key) for key in v.columns]
    species=v.reset_index()
    draws=np.random.default_rng(142).integers(0,49,(5000,49))
    effects=[]
    for metric in ("AP","ROC_AUC"):
        def stats(col,label,**kw):
            z=species[col].to_numpy()
            lo,hi=np.quantile(z[draws].mean(axis=1),[.025,.975])
            effects.append(dict(Metric=metric,Effect=label,**kw,mean=z.mean(),ci95_low=lo,ci95_high=hi,
                n_species=len(z),n_positive=int((z>0).sum()),n_negative=int((z<0).sum()),n_zero=int((z==0).sum())))
        key=metric+"_gain_"
        for p in P:
            b,r=[species[metric+"_"+p+"_"+m] for m in M]
            species[key+p]=b-r
            stats(key+p,p+": Full – RF",Full_macro_mean=b.mean(),RF_macro_mean=r.mean())
        species[key+"change"]=species[key+"CHELSA"]-species[key+"WorldClim"]
        stats(key+"change","Change in gain: CHELSA – WorldClim")
    effects=pd.DataFrame(effects)
    if out:
        if out.resolve().is_relative_to(D):
            raise ValueError("Use an output folder outside the supplement.")
        out.mkdir(parents=True,exist_ok=True)
    for df,filename,key in [(folds,"fold_metrics",["Species","Fold","Product","Model"]),
                            (species,"species_paired_results",["Species"]),(effects,"paired_effects",["Metric","Effect"])]:
        known=load("paired_results/"+filename+".csv")
        if filename=="fold_metrics":
            df["Prediction_Origin"]=df.Product.map({"CHELSA":"fresh_refit","WorldClim":"archived_reference_verified"})
        df=df[known.columns]
        pd.testing.assert_frame_equal(df.set_index(key).sort_index(),known.set_index(key).sort_index(),
            check_exact=False,rtol=0,atol=1e-12)
        if predictions is not None and filename=="fold_metrics":
            df["Prediction_Origin"] = "fresh_refit"
        if out: df.to_csv(out/(filename+".csv"),index=False)
    print("PASS 110924 rows, 49 CHELSA input matrices, 245 spatial folds, 980 model-product-fold rows, S21-S23")
    print(effects[["Metric","Effect","mean","ci95_low","ci95_high"]].to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    run(p.parse_args().output)
