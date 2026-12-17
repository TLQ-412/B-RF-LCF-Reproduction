"""Summarize observed CHELSA and WorldClim contrasts by species after all folds pass."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_sensitivity import (
    RUN, aligned_species, digest, frozen_predictions, matched_partitions, read_splits,
    require, safe_name, write_json,
)

RESULTS = RUN / "results"
MODELS = ["B-RF-LCF", "RF"]
PRODUCTS = ["WorldClim", "CHELSA"]


def verified_case(product, species, fold):
    path = RUN / "cases" / product / safe_name(species) / f"fold{fold:02d}"
    case = json.loads((path / "COMPLETE.json").read_text(encoding="utf-8"))
    require(case["status"] == "PASS" and len(case["members"]) == 3, f"Incomplete case: {path}")
    require(all(digest(path / name) == checksum for name, checksum in case["files"].items()),
            f"Case checksum mismatch: {path}")
    return pd.read_parquet(path / "predictions.parquet"), case


def bootstrap_stats(values, draws):
    resampled = values[draws].mean(axis=1)
    low, high = np.quantile(resampled, [.025, .975])
    return {
        "mean": float(values.mean()), "ci95_low": float(low), "ci95_high": float(high),
        "n_species": len(values), "n_positive": int((values > 0).sum()),
        "n_negative": int((values < 0).sum()), "n_zero": int((values == 0).sum()),
    }


def main():
    full_status = json.loads((RUN / "FULL_STATUS.json").read_text(encoding="utf-8"))
    require(full_status["status"] == "COMPLETE" and
            full_status["completed_cases"] == full_status["expected_cases"],
            "Complete the paired sensitivity before reporting cohort results")
    coverage = pd.read_csv(RUN / "MATCHED_FOLD_COVERAGE.csv")
    counts = json.loads((RUN / "MATCHED_PREFLIGHT.json").read_text(encoding="utf-8"))
    require(len(coverage) == 245 and not coverage.duplicated(["Species", "Fold"]).any(),
            "Expected one row per species and fold")
    rows, predictions = [], []
    total_seconds = 0.
    trained = dict.fromkeys(PRODUCTS, 0)
    for species, group in coverage.groupby("Species", sort=True):
        frame, _, valid = aligned_species(species)
        y = frame.label.to_numpy(int)
        for info in group.itertuples(index=False):
            fold = int(info.Fold)
            src = read_splits(species, fold)
            _, test, _ = matched_partitions(src, valid, y, (species, fold))
            case_ids = frame.iloc[test].Stable_Sample_ID.to_numpy()
            joined = pd.DataFrame({
                "Species": species, "Outer_Fold": fold, "Stable_Sample_ID": case_ids,
                "Observed": y[test],
            })
            for product in PRODUCTS:
                if product == "WorldClim" and info.Archived_WorldClim_Reusable:
                    pred = frozen_predictions(species, fold, frame, test, "predictions.parquet")
                    origin = "archived_reference_verified"
                else:
                    pred, case = verified_case(product, species, fold)
                    total_seconds += sum(member["seconds"] for member in case["members"])
                    trained[product] += 1
                    origin = "fresh_refit"
                require(np.array_equal(pred.Stable_Sample_ID, case_ids)
                        and np.array_equal(pred.Observed, y[test]),
                        f"Product prediction alignment changed: {species} {fold} {product}")
                for model in MODELS:
                    score = pred[model].to_numpy()
                    require(np.isfinite(score).all() and (score >= 0).all() and (score <= 1).all(),
                            f"Invalid model scores: {species} {fold} {product} {model}")
                    joined[f"{product}_{model}"] = score
                    rows.append({
                        "Species": species, "Fold": fold, "Product": product, "Model": model,
                        "Prediction_Origin": origin, "Test_Rows": len(y[test]),
                        "Test_Presences": int(y[test].sum()),
                        "AP": average_precision_score(y[test], score),
                        "ROC_AUC": roc_auc_score(y[test], score),
                    })
            predictions.append(joined)

    raw = pd.concat(predictions, ignore_index=True)
    require(len(raw) == counts["matched_evaluation_rows"] and
            not raw.duplicated(["Species", "Stable_Sample_ID"]).any(),
            "Outer predictions do not cover the matched study roster exactly")
    scores = pd.DataFrame(rows)
    require(len(scores) == 980, "Expected 245 folds × two products × two models")
    base = scores.groupby(["Species", "Product", "Model"])[["AP", "ROC_AUC"]].mean()
    wide = base.unstack(["Product", "Model"])
    wide.columns = ["_".join(parts) for parts in wide.columns]
    species = wide.reset_index()
    for metric in ["AP", "ROC_AUC"]:
        for product in PRODUCTS:
            species[f"{metric}_gain_{product}"] = (
                species[f"{metric}_{product}_B-RF-LCF"] - species[f"{metric}_{product}_RF"]
            )
        species[f"{metric}_gain_change"] = species[f"{metric}_gain_CHELSA"] - species[f"{metric}_gain_WorldClim"]

    require(len(species) == 49 and species.select_dtypes("number").notna().all().all(),
            "Species-level summaries incomplete")
    draws = np.random.default_rng(142).integers(0, len(species), (5000, len(species)))
    effects = {}
    tables = []
    for metric in ["AP", "ROC_AUC"]:
        effects[metric] = {}
        for product in PRODUCTS:
            effect = bootstrap_stats(species[f"{metric}_gain_{product}"].to_numpy(), draws)
            effects[metric][product] = dict(
                Full_macro_mean=float(species[f"{metric}_{product}_B-RF-LCF"].mean()),
                RF_macro_mean=float(species[f"{metric}_{product}_RF"].mean()), **effect)
            tables.append({"Metric": metric, "Effect": f"{product}: Full – RF", **effects[metric][product]})
        change = bootstrap_stats(species[f"{metric}_gain_change"].to_numpy(), draws)
        effects[metric]["CHELSA_minus_WorldClim_gain"] = change
        tables.append({"Metric": metric, "Effect": "Change in gain: CHELSA – WorldClim", **change})

    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "fold_metrics.csv", index=False)
    species.to_csv(RESULTS / "species_paired_results.csv", index=False)
    pd.DataFrame(tables).to_csv(RESULTS / "paired_effects.csv", index=False)
    raw.to_csv(RESULTS / "paired_outer_predictions.csv.gz", index=False,
               compression={"method": "gzip", "mtime": 0})
    write_json(RESULTS / "CHELSA_SENSITIVITY.json", {
        "status": "COMPLETE", "matched_presences": int(raw.Observed.sum()),
        "matched_background_rows": len(raw) - int(raw.Observed.sum()), "matched_rows": len(raw),
        "species": len(species), "outer_folds_per_species": 5, "model_product_fold_metrics": len(scores),
        "analysis_unit": "Species; equal weight across the 5 folds within each species",
        "resampling": {"method": "paired percentile bootstrap over species", "n_draws": 5000, "seed": 142},
        "main_quantity": "CHELSA Full minus RF AP gain less WorldClim Full minus RF AP gain",
        "rank_metrics_only": True,
        "periods": {"WorldClim": "1970–2000", "CHELSA": "1981–2010"},
        "effects": effects, "new_cases_used_in_comparison": trained,
        "neural_fit_accounted_seconds": total_seconds, "full_queue": full_status,
    })
    print(json.dumps(effects, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
