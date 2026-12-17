"""Verify one freshly refitted WorldClim fold and export the input-to-prediction trace."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from run_sensitivity import (
    ARCHIVE_CASES, BIO, INPUTS, MAP_FOLD, MAP_SPECIES, OFFSETS, RELEASE, RUN,
    digest, frozen_predictions, model_modules, read_splits, require, safe_name, write_json,
)

DATA = Path(__file__).resolve().parents[1]
OUT = RUN / "worldclim_replay"


def verify_inputs():
    new = RUN / "worldclim_local_inputs"
    report = json.loads((new / "CLIMATE_RECONSTRUCTION_REPORT.json").read_text(encoding="utf-8"))
    require(report["status"] == "PASS" and len(report["species_files"]) == 49,
            "WorldClim input reconstruction is incomplete")
    species_checks = []
    import hashlib
    expected = pd.read_csv(DATA / "example_fold/worldclim_input_matches.csv").set_index("file")
    all_rows = pd.read_csv(DATA / "model_samples.csv",usecols=["Species","Input_row","Stable_Sample_ID","occurrenceID","Observed"])
    for item in report["species_files"]:
        name = item["species_file"]
        fields = ["Stable_Sample_ID", "occurrenceID", "label"] + BIO
        fresh = pd.read_parquet(new / "species" / name, columns=fields)
        order = all_rows
        order = order.loc[order.Species.eq(Path(name).stem.replace("_"," "))].sort_values("Input_row")
        for f,g in zip(fields[:3],["Stable_Sample_ID","occurrenceID","Observed"]):
            require(np.array_equal(fresh[f],order[g]), f"Sample or label differs: {name} {f}")
        actual = hashlib.sha256(fresh[BIO].to_numpy("<f4").tobytes()).hexdigest()
        require(actual == item["predictor_float32_sha256"] == expected.at[name,"predictor_sha256"], f"Input mismatch: {name}")
        species_checks.append({"file": name, "rows": len(fresh), "n_predictors": 19, "exact_match": True,
                               "predictor_sha256": item["predictor_float32_sha256"]})
    return species_checks


def main():
    inputs = verify_inputs()
    species, fold = MAP_SPECIES, MAP_FOLD
    data = pd.read_parquet(INPUTS["WorldClim"] / (safe_name(species) + ".parquet"))
    X, y = data[BIO].to_numpy(np.float32), data.label.to_numpy(int)
    z = read_splits(species, fold)
    train, test = z["train"], z["test"]
    engine, upstream = model_modules()
    from verify_all import metrics, threshold

    rerun = OUT / "fits"
    upstream_folder = rerun / "upstream" / safe_name(species) / f"fold{fold:02d}"
    refit_report = json.loads((upstream_folder / "UPSTREAM_REPORT.json").read_text(encoding="utf-8"))
    require(refit_report["status"] == "PASS", "The fresh RF guidance and L1 refit did not match")
    with np.load(upstream_folder / "final.npz") as saved:
        rf_oof = saved["probability"].copy()
    rf_test = upstream.rf(X[train], y[train], X[test], 142 + fold)
    neural_oof = np.full((len(OFFSETS), len(train)), np.nan)
    neural_test = np.full((len(OFFSETS), len(test)), np.nan)
    times = []
    for j, phase in enumerate(["inner0", "inner1", "final"]):
        fit = train[z[f"inner{j}_fit"]] if j < 2 else train
        for i, offset in enumerate(OFFSETS):
            p = rerun / safe_name(species) / f"fold{fold:02d}" / "Full" / f"offset{offset}" / (phase + ".npz")
            with np.load(p) as fit_cache:
                require(len(fit_cache["losses"]) == 60 and np.isfinite(fit_cache["losses"]).all(),
                        f"Expected 60 finite training losses: {phase} {offset}")
                prediction = engine.prior.mapped(fit_cache["q_ema"], y[fit], "Full")
                times.append({"phase": phase, "offset": offset, "seconds": float(fit_cache["seconds"]),
                              "ema_updates": int(fit_cache["ema_updates"]), "sha256": digest(p)})
            if j < 2:
                neural_oof[i, z[f"inner{j}_val"]] = prediction
            else:
                neural_test[i] = prediction
    require(np.isfinite(neural_oof).all() and np.isfinite(neural_test).all(),
            "Neural prediction coverage is incomplete")
    neural_train_mean = neural_oof.mean(axis=0)
    test_scores = {"B-RF-LCF": .5 * (rf_test + neural_test.mean(axis=0)), "RF": rf_test}
    train_scores = {"B-RF-LCF": .5 * (rf_oof + neural_train_mean), "RF": rf_oof}
    archived_test = frozen_predictions(species, fold, data, test, "predictions.parquet")
    archived_oof = frozen_predictions(species, fold, data, train, "training_oof.parquet")
    expected = pd.read_csv(ARCHIVE_CASES / safe_name(species) / f"fold{fold:02d}" / "metrics.csv",
                           float_precision="round_trip").set_index("Model")
    checks = {}
    for name, baseline in [("B-RF-LCF", "QKNorm74 | Full"), ("RF", "RF")]:
        t = threshold(y[train], train_scores[name])
        metric = metrics(y[test], test_scores[name], t)
        abs_diffs = {
            "outer_prediction": float(np.max(np.abs(test_scores[name] - archived_test[name]))),
            "training_oof_prediction": float(np.max(np.abs(train_scores[name] - archived_oof[name]))),
            "training_threshold": abs(t - float(expected.loc[baseline, "Threshold"])),
            "metrics": max(abs(value - float(expected.loc[baseline, m])) for m, value in metric.items()),
        }
        tolerance = 1e-8 if name == "B-RF-LCF" else 1e-7
        checks[name] = {"abs_differences": abs_diffs, "tolerance": tolerance,
                        "threshold": t, "metrics": metric, "passed": max(abs_diffs.values()) <= tolerance}
    passed = all(check["passed"] for check in checks.values())

    trace = data.iloc[test][["occurrenceID", "Stable_Sample_ID", "Longitude", "Latitude",
                             "record_origin", "coordinateUncertaintyInMeters", "label"]].copy()
    trace.insert(0, "Species", species)
    trace.insert(1, "Outer_Fold", fold)
    trace["Archived_B-RF-LCF"] = archived_test["B-RF-LCF"].to_numpy()
    trace["Replayed_B-RF-LCF"] = test_scores["B-RF-LCF"]
    trace["Archived_RF"] = archived_test["RF"].to_numpy()
    trace["Replayed_RF"] = test_scores["RF"]
    trace.to_csv(OUT / "coordinates_to_heldout_predictions.csv", index=False)
    pd.DataFrame(inputs).to_csv(OUT / "worldclim_input_matches.csv", index=False)
    with (OUT / "replay_fold_metrics.csv").open("w", encoding="utf-8", newline="") as result:
        pd.DataFrame([{"Model": name, "Threshold": check["threshold"], **check["metrics"]}
                      for name, check in checks.items()]).to_csv(result, index=False)
    report = {
        "status": "PASS" if passed else "DIFFERENT",
        "species": species, "fold": fold, "predictor_arrays_exact_match": len(inputs),
        "coordinate_rows": 20084, "fit_rows": len(train), "fit_presence": int(y[train].sum()),
        "test_rows": len(test), "test_presence": int(y[test].sum()),
        "neural_fits": len(times), "epochs_per_fit": 60,
        "training_seconds_sum": sum(row["seconds"] for row in times), "checks": checks,
        "fits": times, "original_input_check": "19 float32 predictors, occurrence IDs, label, and sample order",
        "scope": "Full and RF for a single spatial fold; input reconstruction checked across all 49 species",
        "runtime": {"cuda": engine.torch.version.cuda, "torch": engine.torch.__version__,
                    "device": engine.torch.cuda.get_device_name(0)},
    }
    write_json(OUT / "REPLAY_REPORT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "fits"}, ensure_ascii=False, indent=2))
    require(passed, "The fresh predictions or metrics exceeded the archived tolerances")


if __name__ == "__main__":
    main()
