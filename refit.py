"""Fit the two paired models on one or more frozen spatial folds."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data_S1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", default="Asplenium hookerianum")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--all", action="store_true", help="All 245 folds for the selected product")
    parser.add_argument("--out", type=Path, default=Path("refits"))
    parser.add_argument("--bio-dir", type=Path, help="Fit WorldClim instead of CHELSA using 19 local grids")
    parser.add_argument("--inputs-only", action="store_true", help="Check predictor matrices without fitting")
    a = parser.parse_args()
    os.environ["SDM_RELEASE"] = str(ROOT / "training")
    os.environ["SDM_RUN"] = str(a.out.resolve())
    sys.path.insert(0, str(DATA / "code"))
    import run_sensitivity as m
    m.FOLDS = ROOT / "training/folds"
    samples = pd.read_csv(DATA / "model_samples.csv", float_precision="round_trip")
    scores = pd.read_csv(DATA / "paired_outer_predictions.csv", float_precision="round_trip")
    hashes = pd.read_csv(DATA / "sources/CHELSA_INPUT_HASHES.csv").set_index("Species")
    product = "WorldClim" if a.bio_dir else "CHELSA"
    if a.bio_dir:
        sys.path.insert(0, str(DATA / "code/archive_entry_points"))
        from reconstruct_climate import extract
        wc_hashes = pd.read_csv(DATA / "example_fold/worldclim_input_matches.csv").set_index("file")
        wc = extract(samples.drop_duplicates("occurrenceID"), a.bio_dir).set_index("occurrenceID")
    else:
        wc = pd.read_csv(DATA / "CHELSA_predictors_at_points.csv", float_precision="round_trip").set_index("occurrenceID")
    if a.inputs_only and a.bio_dir and a.all:
        m.RUN.mkdir(exist_ok=True, parents=True)
        from join_inputs import model_rows
        matrix = model_rows(samples, scores, wc, "WorldClim")
    results = []
    for species in (sorted(samples.Species.unique()) if a.all else [a.species]):
        m.require(species in hashes.index, "Check spelling against model_samples.csv")
        frame = samples[samples.Species == species].sort_values("Input_row").reset_index(drop=True).rename(columns={"Observed": "label"})
        X = wc.loc[frame.occurrenceID, m.BIO].to_numpy(np.float32)
        m.require(np.isfinite(X).all(), species + " missing predictor")
        expected = wc_hashes.at[m.safe_name(species) + ".parquet", "predictor_sha256"] if a.bio_dir else hashes.at[species, "PredictorSHA256"]
        checksum = hashlib.sha256(X.tobytes()).hexdigest()
        m.require(checksum == expected, species + " predictors differ")
        if a.inputs_only:
            results.append(dict(species=species, rows=len(frame), sha256=checksum))
            continue
        for fold in (range(5) if a.all else [a.fold]):
            case = (product, species, fold)
            m.fit_one(case, prepared=(frame, {product: X}, np.isfinite(X).all(1)))
            folder = m.RUN / "cases" / product / m.safe_name(species) / f"fold{fold:02d}"
            pred = pd.read_parquet(folder / "predictions.parquet").set_index("Stable_Sample_ID").sort_index()
            obs = scores[(scores.Species == species) & (scores.Outer_Fold == fold)].set_index("Stable_Sample_ID").sort_index()
            m.require(pred.index.is_unique and pred.index.equals(obs.index) and np.array_equal(pred.Observed, obs.Observed), "Sample or label mismatch")
            delta = {model: float(np.max(np.abs(pred[model].to_numpy() - obs[product+"_"+model].to_numpy()))) for model in ("RF", "B-RF-LCF")}
            report = dict(product=product, species=species, fold=fold, rows=len(pred), max_absolute_error=delta,
                          within_tolerance=delta["RF"] <= 1e-7 and delta["B-RF-LCF"] <= 1e-8)
            print(report, flush=True)
            m.write_json(folder / "comparison.json", report)
            results.append(report)
    if a.inputs_only:
        if a.bio_dir and a.all:
            matrix.to_csv(m.RUN/"WorldClim_model_rows.csv",index=False)
        m.write_json(m.RUN / (product + "_input_check.json"), results)
        print("Verified", len(results), product, "input matrices.")
        return
    m.write_json(m.RUN / (product + "_comparison.json"), results)
    m.require(all(r["within_tolerance"] for r in results), "Differences exceed tolerance. See comparison.json.")


if __name__ == "__main__":
    main()
