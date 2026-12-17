"""Create a readable table of model inputs, folds and held-out scores in original row order."""
import sys
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parents[1]
def load(path):
    return pd.read_csv(path,low_memory=False,float_precision="round_trip",encoding="utf-8-sig")
def model_rows(rows, scores, points, product):
    import numpy as np
    key=["Species","Stable_Sample_ID","Outer_Fold","Observed"]
    bio=[f"bio{i}.tif" for i in range(1,20)]
    if not points.index.is_unique:
        raise ValueError("Duplicate occurrenceID")
    frame=rows.sort_values(["Species","Input_row"]).copy()
    matched=points.loc[frame.occurrenceID]
    for col in ["Longitude","Latitude"]:
        if col in matched and not np.allclose(frame[col],matched[col],rtol=0,atol=1e-11):
            raise ValueError("Coordinates differ for "+col)
    values=matched[bio].to_numpy("<f4")
    if not np.isfinite(values).all():
        raise ValueError("Incomplete climate inputs")
    cols=bio if product=="WorldClim" else ["CHELSA_Bio"+str(i) for i in range(1,20)]
    frame[cols]=values
    joined=frame.merge(scores,on=key,how="left",validate="1:1")
    if len(joined)!=110924 or len(scores)!=len(joined) or joined[scores.columns].isna().any().any():
        raise ValueError("Missing or mismatched sample rows")
    return joined

def build(target,worldclim=None):
    if target.resolve().is_relative_to(D):
        raise ValueError("Write reconstructed tables outside the supplement")
    rows=load(D/"model_samples.csv")
    scores=load(D/"paired_outer_predictions.csv")
    wx=load(worldclim or D/"CHELSA_predictors_at_points.csv").set_index("occurrenceID")
    product="WorldClim" if worldclim else "CHELSA"
    joined=model_rows(rows,scores,wx,product)
    target.parent.mkdir(exist_ok=True,parents=True)
    joined.to_csv(target,index=False,float_format="%.17g")
    print(product,len(joined),"model rows written to",target)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--worldclim",type=Path,help="Local WorldClim_at_points.csv produced by the inputs stage")
    args=p.parse_args()
    build(args.output,args.worldclim)
