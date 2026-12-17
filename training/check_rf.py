"""One independent CPU fit from coordinates, labels and the fixed training split."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Data_S1"
sys.path.insert(0, str(HERE / "reproduce"))
from refit_upstream import rf


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(out, bio_dir=None):
    species = "Asplenium hookerianum"
    safe = species.replace(" ", "_")
    product = "WorldClim" if bio_dir else "CHELSA"
    def read(file):
        return pd.read_csv(DATA/file, float_precision="round_trip")
    samples = read("model_samples.csv")
    frame = samples[samples.Species == species].sort_values("Input_row").reset_index(drop=True)
    if bio_dir:
        sys.path.insert(0, str(DATA / "code/archive_entry_points"))
        from reconstruct_climate import extract
        points = extract(frame, bio_dir)
        expected = read("example_fold/worldclim_input_matches.csv").set_index("file").at[
            safe+".parquet", "predictor_sha256"]
    else:
        points = read("CHELSA_predictors_at_points.csv").set_index("occurrenceID").loc[frame.occurrenceID]
        expected = read("sources/CHELSA_INPUT_HASHES.csv").set_index("Species").at[species, "PredictorSHA256"]
    matrix = points[[f"bio{i}.tif" for i in range(1,20)]].to_numpy("<f4")
    check(hashlib.sha256(matrix.tobytes()).hexdigest() == expected, "Predictor matrix differs")
    with np.load(HERE / "folds" / safe / "fold00.npz") as f:
        train, test, groups = f["train"], f["test"], f["groups"]
    check(len(train)==1556 and len(test)==479 and len(np.union1d(train,test))==2035, "Split sizes")
    check(not set(groups[train]) & set(groups[test]), "Spatial overlap")
    check(set(np.flatnonzero(frame.Outer_Fold == 0)) == set(test), "Test membership")
    y = frame.Observed.to_numpy(int)
    predicted = rf(matrix[train], y[train], matrix[test], 142)
    obs = frame.iloc[test][["Stable_Sample_ID","Observed","Longitude","Latitude"]].copy()
    obs["RF_refit"] = predicted
    known = read("paired_outer_predictions.csv")
    reference = known[(known.Species==species) & (known.Outer_Fold==0)]
    obs = obs.merge(reference[["Stable_Sample_ID","Observed",product+"_RF"]],
                    on=["Stable_Sample_ID","Observed"], validate="1:1")
    check(len(obs) == len(test), "Test identifiers or labels changed")
    obs["absolute_error"] = abs(obs.RF_refit-obs[product+"_RF"])
    error = float(obs.absolute_error.max())
    out.mkdir(parents=True, exist_ok=True)
    obs.to_csv(out/f"{product}_RF.csv", index=False)
    record = dict(species=species, product=product, outer_fold=0, train=len(train), test=len(test),
                  max_error=error, average_precision=float(average_precision_score(y[test], predicted)),
                  roc_auc=float(roc_auc_score(y[test], predicted)), tolerance=1e-7)
    check(np.isfinite(predicted).all() and error <= 1e-7, f"RF predictions differ: {error}")
    (out/f"{product}_RF.json").write_text(json.dumps(record, indent=2),encoding="utf8")
    print("PASS",record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bio-dir",type=Path)
    args=p.parse_args()
    run(args.out,args.bio_dir)
