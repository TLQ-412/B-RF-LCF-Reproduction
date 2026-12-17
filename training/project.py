"""Project fitted example models on the published Figure S1 footprint."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Data_S1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bio-dir",type=Path,required=True)
    p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    os.environ.update(SDM_RELEASE=str(HERE), SDM_BIO=str(a.bio_dir.resolve()), SDM_RUN=str(a.fits.resolve()))
    sys.path.insert(0,str(DATA/"code"))
    sys.path.insert(0,str(DATA/"code/archive_entry_points"))
    import run_sensitivity as m
    import render_sensitivity_maps as maps
    from reconstruct_climate import extract
    m.FOLDS = HERE / "folds"
    maps.OUT = a.out
    a.out.mkdir(parents=True,exist_ok=True)
    maps.CHELSA_RASTERS = DATA / "CHELSA_NZ_rasters"
    name = "paired_suitability_WGS84.tif"
    with rasterio.open(DATA/"maps"/name) as ref:
        # Only the WGS84 grid and its published validity mask define the projection domain.
        rows, cols = np.nonzero(ref.read_masks(1))
        shape, transform = ref.shape, ref.transform
        x, y = rasterio.transform.xy(transform,rows,cols)
    m.require(len(rows)==416993, "Unexpected Figure S1 footprint")
    def domain():
        return shape, transform, rows, cols, np.asarray(x), np.asarray(y)
    def read(file):
        return pd.read_csv(DATA/file,float_precision="round_trip")
    df = read("model_samples.csv")
    df = df[df.Species==m.MAP_SPECIES].sort_values("Input_row").reset_index(drop=True).rename(columns={"Observed":"label"})
    ch = read("CHELSA_predictors_at_points.csv").set_index("occurrenceID").loc[df.occurrenceID]
    wc = extract(df,a.bio_dir)
    features = {k:v[m.BIO].to_numpy(np.float32) for k,v in (("WorldClim",wc),("CHELSA",ch))}
    def prepared(species):
        m.require(species==m.MAP_SPECIES and all(np.isfinite(v).all() for v in features.values()),"Map training inputs")
        return df, features, np.ones(len(df),dtype=bool)
    def reference(species,fold,frame,test,filename):
        scores = read("paired_outer_predictions.csv")
        scores = scores[(scores.Species==species)&(scores.Outer_Fold==fold)].set_index("Stable_Sample_ID")
        scores = scores.loc[frame.iloc[test].Stable_Sample_ID]
        m.require(np.array_equal(scores.Observed, frame.iloc[test].label), "Map test membership")
        return scores.rename(columns={"WorldClim_B-RF-LCF":"B-RF-LCF"})
    maps.first_grid = domain
    maps.aligned_species = prepared
    maps.frozen_predictions = reference
    maps.main()
    with rasterio.open(DATA/"maps"/name) as ref, rasterio.open(a.out/name) as result:
        m.require(ref.transform==result.transform and ref.crs==result.crs and
                  np.array_equal(ref.read_masks(),result.read_masks()),"Projection footprint changed")
        errors = [float(np.max(np.abs(ref.read(i)[rows,cols]-result.read(i)[rows,cols]))) for i in (1,2,3)]
    report = json.loads((a.out/"MAP_REPORT.json").read_text(encoding="utf8"))
    report.pop("worldclim_bio1_natural_mask_cells",None)
    report.update(domain="Published Figure S1 grid and valid-cell mask",max_abs_band_errors=errors)
    report["status"]="PASS" if max(errors)<=1e-7 else "FAILED"
    m.write_json(a.out/"MAP_REPORT.json",report)
    m.require(report["status"]=="PASS",f"Map score differences {errors}")
    print("PASS Figure S1, all three bands", errors)


if __name__=="__main__":
    main()
