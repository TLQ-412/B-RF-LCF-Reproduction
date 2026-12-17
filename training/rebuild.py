"""Refit the WorldClim comparison using the study's spatial partitions and fixed settings."""
import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "Data_S1"
SOURCE = HERE / "code_original"
for path in (HERE / "reproduce", DATA / "code/archive_entry_points", ROOT / "analysis",
             SOURCE / "03_code/model_snapshot", SOURCE / "74_QK_normalized_attention"):
    sys.path.insert(0, str(path))
# The local implementation takes priority over the historical archive entry points.
sys.path.insert(0, str(HERE / "reproduce"))
from reconstruct_climate import extract
from refit_upstream import rf, selector
from verify_all import metrics, threshold

BIO = [f"bio{i}.tif" for i in range(1, 20)]
CLASSICAL = {"RF": "RF", "GAM": "GAM", "Lasso": "LASSO", "MaxEnt": "MAXENT", "XGBoost": "XGB", "BRT": "BRT"}
VARIANTS = {"B-RF-LCF": "Full", "NoL1": "NoL1", "NoConv": "NoConv", "NoTransformer": "NoTransformer", "BCE": "BCE"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def classical(name, x, y, test, seed, params):
    from brflcf import experiment as ex
    from brflcf.comparative_experiments import make_gam, predict_positive
    if name == "RF":
        return rf(x, y, test, seed)
    with threadpool_limits(limits=4):
        if name == "GAM":
            return predict_positive(make_gam(seed, 1., 5).fit(x, y), test)
        model = ex.fit_baseline(CLASSICAL[name], x, y, seed, params)
        return ex.predict_baseline(model, test)


def guide_for_inner(safe, fold, phase, indices, X, y):
    with zipfile.ZipFile(HERE / "rf_subsplits.zip") as z:
        raw = z.read(f"{safe}/fold{fold:02d}/inner{phase}.npz")
    with np.load(io.BytesIO(raw)) as s:
        check(np.array_equal(indices, s["a"]), "Guidance index mismatch")
        guide = np.full(len(indices), np.nan)
        for j in range(int(s["n_sub"])):
            train, val = s[f"sub{j}_fit"], s[f"sub{j}_val"]
            check(not np.intersect1d(train, val).size, "Guidance overlap")
            check(np.isnan(guide[val]).all(), "Duplicate guidance")
            a, b = indices[train], indices[val]
            guide[val] = rf(X[a], y[a], X[b], int(s["rf_seed0"]) + j)
        check(np.isfinite(guide).all(), "Incomplete guidance")
        return guide


def neural(name, x, y, test, prep, seed, offset, guide, knots):
    import exp74_common as engine
    if name == "L-Conformer":
        import exp26_common as standalone
        q, losses, _ = standalone.core.fit_predict(x, y, test, prep, standalone.CONFIG, "Full", seed, offset)
        values = standalone.mapped(q, y)
    else:
        variant = VARIANTS[name]
        mask = np.arange(19) if name == "NoL1" else prep["selected"]
        q, _, losses, _, _, _ = engine.fit_predict(x, y, test, prep, mask, variant, seed, offset, guide, knots)
        check(len(losses) == 60, "Incomplete neural fit")
        values = engine.prior.mapped(q, y, variant)
    check(np.isfinite(losses).all() and np.isfinite(values).all(), "Non-finite fit")
    return values


def cached(folder, label, size, fit):
    f = folder / (label + ".npz")
    if f.exists():
        with np.load(f) as z:
            values = z["prediction"]
    else:
        values = np.asarray(fit(), dtype=float)
        check(values.shape == (size,) and np.isfinite(values).all(), label)
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, prediction=values)
        tmp.replace(f)
        print("Fitted", label, flush=True)
    check(values.shape == (size,) and np.isfinite(values).all(), label)
    return values


def run_case(a, frame, X, sp, fold, params, target, scores, index):
    import torch
    safe = sp.replace(" ", "_")
    y = frame.Observed.to_numpy(int)
    with np.load(HERE / "folds" / safe / f"fold{fold:02d}.npz") as z:
        split = {k: z[k] for k in z.files}
    train, test = split["train"], split["test"]
    check(set(np.flatnonzero(frame.Outer_Fold.to_numpy() == fold)) == set(test), "Outer test membership")
    check(not np.intersect1d(split["groups"][train], split["groups"][test]).size, "Outer overlap")
    check(len(np.union1d(train, test)) == len(frame), "Incomplete partition")
    case = a.out / safe / f"fold{fold:02d}"
    case.mkdir(exist_ok=True, parents=True)
    key = hashlib.sha256((ROOT / "checksums.csv").read_bytes() + X.tobytes() + y.tobytes() +
                         str((sp, fold, torch.__version__)).encode()).hexdigest()
    store = case / key[:20]
    store.mkdir(exist_ok=True)
    settings = params[(params.Species == sp) & (params.Outer_Fold == fold)].set_index("Model")
    check(len(settings) == 4 and settings.index.is_unique, "Baseline hyperparameters")
    originals = target[(target.Species == sp) & (target.Fold == fold)].set_index("Model")
    baseline = scores[(scores.Species == sp) & (scores.Fold == fold)].set_index("Stable_Sample_ID")
    ids = frame.Stable_Sample_ID.to_numpy()
    baseline = baseline.loc[ids[test]]
    check(np.array_equal(y[test], baseline.Observed), "Reference labels")
    archive_path = f"reproduction_sources/74_QK_normalized_attention/01_cases/{safe}/fold{fold:02d}"
    def reference(filename):
        rel = archive_path + "/" + filename
        item = index[rel]
        with zipfile.ZipFile(ROOT / "inputs" / item["part"]) as z:
            raw = z.read(rel)
        check(hashlib.sha256(raw).hexdigest() == item["sha256"], rel)
        return io.BytesIO(raw)
    ablation = read(reference("metrics.csv")).set_index("Model")
    ref_oof = pd.read_parquet(reference("training_oof.parquet")).set_index("Stable_Sample_ID").loc[ids[train]]
    check(np.array_equal(ref_oof.Observed, y[train]), "Training labels")
    fresh, valid = {}, {}
    report = []
    def evaluate(name, oof, prediction):
        check(np.isfinite(oof).all() and np.isfinite(prediction).all(), name)
        fresh[name], valid[name] = oof, prediction
        cut = threshold(y[train], oof)
        met = metrics(y[test], prediction, cut, model=name)
        col = "QKNorm74 | " + VARIANTS[name] if name in VARIANTS else name
        expected = originals.loc[name] if name in originals.index else ablation.loc[col]
        errors = dict(test_error=float(np.max(np.abs(prediction - baseline[name].to_numpy()))),
                      threshold_error=abs(float(cut - expected.Threshold)),
                      metric_error=max(abs(float(v - expected[k])) for k, v in met.items()))
        if name in ("L-Conformer", "Equal3", "Weighted3"):
            col += " SeedMean"
        if col in ref_oof.columns:
            errors["training_error"] = float(np.max(np.abs(oof - ref_oof[col].to_numpy())))
        tol = 1e-7 if name in CLASSICAL else 1e-8
        passed = all(e <= tol for e in errors.values())
        report.append(dict(Species=sp, Fold=fold, Model=name, Threshold=cut, **met, **errors,
                           tolerance=tol, passed=passed))
        print(sp, fold, name, "PASS" if passed else "DIFFERENT", errors, flush=True)
        pd.DataFrame(report).to_csv(case / "comparison.csv", index=False)
    phases = []
    for j in range(2):
        fit, val = split[f"inner{j}_fit"], split[f"inner{j}_val"]
        check(not np.intersect1d(split["groups"][train[fit]], split["groups"][train[val]]).size, "Inner overlap")
        phases.append((train[fit], train[val], val, 142 + 100 * fold + j))
    phases.append((train, test, None, 142 + fold))
    for name in CLASSICAL:
        par = json.loads(settings.loc[name, "Parameters_JSON"]) if name in settings.index else {}
        oof = np.full(len(train), np.nan)
        for j, (A, B, loc, seed) in enumerate(phases):
            p = cached(store, f"{name}_{j}", len(B), lambda: classical(name, X[A], y[A], X[B], seed, par))
            if loc is not None:
                oof[loc] = p
        evaluate(name, oof, p)
    if a.suite != "classical":
        import exp74_common as engine
        import exp48_common as ensemble
        def pause():
            if (a.out / "PAUSE.flag").exists():
                raise RuntimeError("Paused. Remove PAUSE.flag and rerun to resume.")
        engine.pause_check = pause
        check(engine.torch.cuda.is_available(), "A CUDA GPU is required")
        prepared = []
        for j, (A, B, loc, seed) in enumerate(phases):
            scaler = StandardScaler().fit(X[A])
            xx = scaler.transform(X[A]).astype(np.float32)
            prep = dict(scaler=scaler, scaled=xx, selected=selector(xx, y[A], seed))
            knots = np.quantile(xx, np.linspace(0, 1, 5), axis=0).T.astype(np.float32)
            guide = fresh["RF"] if j == 2 else cached(store, f"guide_{j}", len(A),
                         lambda: guide_for_inner(safe, fold, j, A, X, y))
            prepared.append((prep, knots, guide))
        names = ["L-Conformer", "B-RF-LCF"]
        if a.suite == "all":
            names.extend(list(VARIANTS)[1:])
        for name in names:
            oof = np.full(len(train), np.nan)
            for j, (A, B, loc, seed) in enumerate(phases):
                prep, knots, guide = prepared[j]
                members = []
                for offset in (0, 1000, 2000):
                    q = cached(store, f"{name}_{j}_{offset}", len(B),
                               lambda: neural(name, X[A], y[A], X[B], prep, seed, offset, guide, knots))
                    members.append(q)
                p = np.mean(members, axis=0)
                if loc is not None:
                    oof[loc] = p
            if name != "L-Conformer":
                oof = .5 * (fresh["RF"] + oof)
                p = .5 * (valid["RF"] + p)
            evaluate(name, oof, p)
            if name == "L-Conformer":
                weights = ensemble.old.select_three_model_weights(y[train], fresh["RF"], oof, fresh["GAM"])
                def pool(v, weighted):
                    r, l, g = v["RF"], v["L-Conformer"], v["GAM"]
                    return (weights["rf"]*r + weights["lc"]*l + weights["gam"]*g
                            if weighted else (r+l+g)/3)
                for method in ("Equal3", "Weighted3"):
                    evaluate(method, pool(fresh, method == "Weighted3"), pool(valid, method == "Weighted3"))
    for label, idx, preds in [("test", test, valid), ("oof", train, fresh)]:
        pd.DataFrame(dict(Stable_Sample_ID=ids[idx], Observed=y[idx], **preds)).to_parquet(
            case / (label + ".parquet"), index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bio-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=["classical","main","all"], default="all")
    parser.add_argument("--species", default="Asplenium hookerianum")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--all", action="store_true")
    a = parser.parse_args()
    from brflcf import experiment as ex
    from maxent_compatibility import install_maxent_compatibility
    install_maxent_compatibility(ex)
    samples = read(DATA / "model_samples.csv")
    points = extract(samples.drop_duplicates("occurrenceID"), a.bio_dir).set_index("occurrenceID")
    hashes = read(DATA / "example_fold/worldclim_input_matches.csv").set_index("file")
    params = read(HERE / "parameters.csv")
    targets = read(next((ROOT / "tables").glob("S5_*.csv")))
    scores = read(ROOT / "inputs/Main_outer_test_predictions.csv.gz")
    index = {i["path"]: i for i in read(ROOT / "inputs/index.csv").to_dict("records")}
    check(a.species in set(samples.Species), "Unknown species")
    results = []
    for sp in (sorted(samples.Species.unique()) if a.all else [a.species]):
        df = samples[samples.Species == sp].sort_values("Input_row").reset_index(drop=True)
        X = points.loc[df.occurrenceID, BIO].to_numpy(np.float32)
        expected = hashes.at[sp.replace(" ", "_") + ".parquet", "predictor_sha256"]
        check(hashlib.sha256(X.tobytes()).hexdigest() == expected, sp + " predictor matrix mismatch")
        for fold in (range(5) if a.all else [a.fold]):
            results.extend(run_case(a, df, X, sp, fold, params, targets, scores, index))
            pd.DataFrame(results).to_csv(a.out / "comparison.csv", index=False)
    check(all(i["passed"] for i in results), "See comparison.csv for numerical discrepancies")
    print("PASS", len(results), "WorldClim model-fold comparisons")


if __name__ == "__main__":
    main()
