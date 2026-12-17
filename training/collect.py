"""Summarise newly refitted predictions separately from the archived result reproduction."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "Data_S1/code"))
from verify_all import stats, M, VAR, metrics, read
from verify_tables import K, run as paired_stats

MODELS = ["RF", "L-Conformer", "GAM", "Equal3", "Weighted3", "B-RF-LCF", "Lasso", "MaxEnt", "XGBoost", "BRT"]
VARIANT = dict(zip(["B-RF-LCF", *VAR[1:]], ["QKNorm74 | " + v for v in VAR]))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aggregate(comparison, predictions, folder):
    folder.mkdir(parents=True,exist_ok=True)
    main = comparison[comparison.Model.isin(MODELS)][["Species","Fold","Model","Threshold",*M]]
    require(len(main)==2450 and main.groupby(["Species","Model"]).size().eq(5).all(),"Main fit coverage")
    main.to_csv(folder/"S5.csv",index=False)
    for n, table in zip((1,4,2,6), stats(main)):
        table.to_csv(folder/f"S{n}.csv", index=False)
    ablation = comparison.loc[comparison.Model.isin(VARIANT), ["Species","Fold","Model",*M]].copy()
    require(len(ablation)==1225, "Ablation fit coverage")
    ablation["Model"] = ablation.Model.map(VARIANT)
    ablation.groupby(["Species","Model"])[M].mean().groupby(level="Model").mean().to_csv(folder/"S7.csv")
    for n, keys in ((1,["Species","Model"]),(2,["Metric","Comparator"]),(4,["Model","Metric"]),
                    (5,["Species","Fold","Model"]),(6,["Metric"]),(7,["Model"])):
        actual = pd.read_csv(folder/f"S{n}.csv",float_precision="round_trip")
        reference = pd.read_csv(next((ROOT/"tables").glob(f"S{n}_*.csv")),float_precision="round_trip")
        tolerance = 1e-7 if n in (1,4,5,7) else 1e-12
        pd.testing.assert_frame_equal(actual.set_index(keys).sort_index().sort_index(axis=1),
            reference.set_index(keys).sort_index().sort_index(axis=1),check_dtype=False,
            check_exact=False,atol=tolerance,rtol=0)
    paired_stats(folder, predictions=predictions)


def collect(source, out, all_cases):
    out.mkdir(exist_ok=True,parents=True)
    (out/"world").mkdir(exist_ok=True)
    records = pd.read_csv(source/"world/comparison.csv",float_precision="round_trip")
    expected = pd.read_csv(ROOT/"Data_S1/paired_outer_predictions.csv",float_precision="round_trip")
    if not all_cases:
        expected = expected[(expected.Species=="Asplenium hookerianum") & (expected.Outer_Fold==0)]
    groups = expected.groupby(["Species","Outer_Fold"])
    require(len(groups)==(245 if all_cases else 1), "Missing spatial partitions")
    require(not records.duplicated(["Species","Fold","Model"]).any(), "Duplicate comparisons")
    require(len(records)==14*len(groups) and records.passed.eq(True).all(), "Incomplete comparison")
    require(set(records.Model)==set(MODELS+VAR[1:]), "Model coverage")
    reconstructed = []
    for (sp, fold), known in groups:
        suffix = Path(sp.replace(" ","_")) / f"fold{fold:02d}"
        wa = pd.read_parquet(source/"world"/suffix/"test.parquet")
        ch = pd.read_parquet(source/"paired/cases/CHELSA"/suffix/"predictions.parquet")
        frames = []
        for product, data in [("WorldClim",wa),("CHELSA",ch)]:
            part = data.set_index(["Stable_Sample_ID","Observed"],verify_integrity=True)[["B-RF-LCF","RF"]]
            frames.append(part.add_prefix(product+"_"))
        joined = pd.concat(frames,axis=1).reset_index()
        require(len(joined)==len(known) and not joined.isna().any().any(), "Pairing error")
        joined["Species"], joined["Outer_Fold"] = sp, fold
        reconstructed.append(joined)
    fresh = pd.concat(reconstructed, ignore_index=True)[expected.columns]
    cols = K+["Observed"]
    b = expected.set_index(cols).sort_index()
    a = fresh.set_index(cols).sort_index()
    require(a.index.is_unique and a.index.equals(b.index), "Sample alignment")
    diffs = (a-b).abs().max().to_dict()
    require(all(v <= (1e-7 if k.endswith("_RF") else 1e-8) for k,v in diffs.items()), "Score mismatch")
    records.to_csv(out/"world/comparison.csv",index=False)
    fresh.to_csv(out/"paired_refits.csv",index=False)
    if all_cases:
        aggregate(records, fresh, out/"rebuilt")
    report = dict(worldclim_model_folds=len(records), chelsa_model_folds=2*len(groups),
                  paired_rows=len(fresh), score_errors=diffs, all_species=all_cases)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("PASS",report)


def preflight():
    """Replay the full aggregation on archived scores without generating fit records."""
    import hashlib
    import io
    import tempfile
    import zipfile

    inputs = ROOT / "inputs"
    scores = read(inputs / "Main_outer_test_predictions.csv.gz")
    index = read(inputs / "index.csv").set_index("path", verify_integrity=True)
    baseline = read(next((ROOT/"tables").glob("S5_*.csv"))).set_index(
        ["Species","Fold","Model"], verify_integrity=True)
    records = []
    require(len(scores) == 110924, "Wrong number of prediction rows")
    require(not scores.duplicated(["Species", "Stable_Sample_ID"]).any(), "Duplicate test ID")
    for (sp, k), g in scores.groupby(["Species","Fold"]):
        rel = ("reproduction_sources/74_QK_normalized_attention/01_cases/"
               + sp.replace(" ", "_") + f"/fold{k:02d}/metrics.csv")
        item = index.loc[rel]
        with zipfile.ZipFile(inputs / item["part"]) as z:
            raw = z.read(rel)
        require(hashlib.sha256(raw).hexdigest() == item.sha256, rel)
        extra = read(io.BytesIO(raw)).set_index("Model", verify_integrity=True)
        for name in MODELS + VAR[1:]:
            ref = baseline.loc[(sp,k,name)] if name in MODELS else extra.loc[VARIANT[name]]
            values = metrics(g.Observed, g[name], ref.Threshold, model=name)
            np.testing.assert_allclose([values[m] for m in M], [float(ref[m]) for m in M],
                                       atol=1e-8, rtol=0, equal_nan=False, err_msg=f"{sp} {k} {name}")
            records.append(dict(Species=sp, Fold=k, Model=name, Threshold=ref.Threshold, **values))
    require(len(records) == 3430, "Incomplete score coverage")
    with tempfile.TemporaryDirectory() as tmp:
        aggregate(pd.DataFrame(records), None, Path(tmp))
    print("PASS: archived scores, 245 folds, 3430 model-fold checks and full summary arithmetic. No model fitted.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true", help="Check aggregation using archived predictions on CPU")
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--all", action="store_true")
    a=p.parse_args()
    if a.preflight:
        if a.source or a.out or a.all:
            p.error("Use --preflight alone")
        preflight()
    elif a.source and a.out:
        collect(a.source,a.out,a.all)
    else:
        p.error("Supply --source and --out for fitted results, or use --preflight")
