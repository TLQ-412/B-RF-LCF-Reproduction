"""Matched WorldClim–CHELSA spatial rank sensitivity using the original Full engine."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import os
DATA = Path(__file__).resolve().parents[1]
RUN = Path(os.environ["SDM_RUN"])
RELEASE = Path(os.environ["SDM_RELEASE"])
SOURCES = RELEASE / "reproduction_sources"
FOLDS = SOURCES / "14_tuned_spatial_extension/00_inputs/splits/origin_0_0"
ARCHIVE_CASES = SOURCES / "74_QK_normalized_attention/01_cases"
ENGINE = RELEASE / "code_original"
BIO = [f"bio{i}.tif" for i in range(1, 20)]
INPUTS = {
    "WorldClim": RUN / "worldclim_local_inputs/species",
    "CHELSA": RUN / "chelsa_local_inputs/species",
}
COLS = ["Stable_Sample_ID", "occurrenceID", "label"]
OFFSETS = [0, 1000, 2000]
MAP_SPECIES = "Asplenium hookerianum"
MAP_FOLD = 0
POLICY = DATA / "paired_results/EXPERIMENT_PROTOCOL.md"
RF_RESULTS = RELEASE / "reproduce"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def safe_name(species):
    return species.replace(" ", "_")


def roster():
    data = pd.read_csv(RELEASE / "data/species_manifest.csv")
    require(len(data) == 49 and data.species_name.is_unique, "Species roster mismatch")
    return data


def aligned_species(species):
    filename = safe_name(species) + ".parquet"
    frames = {product: pd.read_parquet(folder / filename, columns=COLS + BIO)
              for product, folder in INPUTS.items()}
    wc, chelsa = frames["WorldClim"], frames["CHELSA"]
    require(wc[COLS].equals(chelsa[COLS]), f"Sample rows or labels changed: {species}")
    require(wc.Stable_Sample_ID.is_unique, f"Duplicate sample ID: {species}")
    values = {product: frame[BIO].to_numpy(np.float32) for product, frame in frames.items()}
    valid = np.isfinite(values["WorldClim"]).all(axis=1) & np.isfinite(values["CHELSA"]).all(axis=1)
    return wc, values, valid


def read_splits(species, fold):
    path = FOLDS / safe_name(species) / f"fold{fold:02d}.npz"
    with np.load(path) as saved:
        return {key: saved[key].copy() for key in saved.files}


def matched_partitions(source, valid, y, case):
    train = source["train"]
    outer = source["test"]
    fit, test = train[valid[train]], outer[valid[outer]]
    groups = source["groups"]
    require(not set(groups[fit]) & set(groups[test]), f"Outer group overlap: {case}")
    require(np.unique(y[fit]).size == 2 and np.unique(y[test]).size == 2,
            f"Missing class in an outer partition: {case}")
    require(len(np.union1d(train, outer)) == len(y), f"Outer partition loses original rows: {case}")

    retained_slots = np.full(len(train), -1, dtype=np.int64)
    retained_slots[valid[train]] = np.arange(len(fit))
    inner = []
    for j in (0, 1):
        a, b = source[f"inner{j}_fit"], source[f"inner{j}_val"]
        a, b = a[valid[train[a]]], b[valid[train[b]]]
        require(len(a) and len(b) and np.unique(y[train[a]]).size == 2,
                f"Inner RF training partition lacks sample support: {case}, {j}")
        require(not set(groups[train[a]]) & set(groups[train[b]]),
                f"Inner group overlap: {case}, {j}")
        inner.append((train[a], train[b], retained_slots[b]))
    slots = np.concatenate([part[2] for part in inner])
    require(np.array_equal(np.sort(slots), np.arange(len(fit))),
            f"Inner validation does not partition outer training rows: {case}")
    return fit, test, inner


def frozen_predictions(species, fold, frame, indices, filename):
    path = ARCHIVE_CASES / safe_name(species) / f"fold{fold:02d}" / filename
    frozen = pd.read_parquet(path, columns=["Stable_Sample_ID", "Observed", "QKNorm74 | Full", "RF"])
    samples = frame.iloc[indices]
    require(np.array_equal(frozen.Stable_Sample_ID, samples.Stable_Sample_ID) and
            np.array_equal(frozen.Observed, samples.label),
            f"Frozen predictions do not identify the same held-out samples: {species} {fold}")
    return frozen.rename(columns={"QKNorm74 | Full": "B-RF-LCF"})


def preflight():
    ready = RUN / "chelsa_local_inputs/SOURCES_AND_COVERAGE.json"
    require(ready.is_file(), "CHELSA extraction has not completed")
    records = []
    manifest = roster().sort_values(["n_presence", "species_name"])
    pilot_taxa = manifest.iloc[[0, len(manifest) // 2, -1]].species_name.to_list()
    for species in manifest.species_name:
        sample, _, valid = aligned_species(species)
        labels = sample.label.to_numpy(int)
        assignments = []
        for fold in range(5):
            splits = read_splits(species, fold)
            fit, test, inner = matched_partitions(splits, valid, labels, (species, fold))
            frozen_predictions(species, fold, sample, splits["test"], "predictions.parquet")
            assignments.extend(test.tolist())
            records.append({
                "Species": species, "Fold": fold, "Original_Train": len(splits["train"]),
                "Original_Test": len(splits["test"]), "Matched_Train": len(fit), "Matched_Test": len(test),
                "Matched_Train_Presence": int(labels[fit].sum()),
                "Matched_Test_Presence": int(labels[test].sum()),
                "Inner0_RF_Fit": len(inner[0][0]), "Inner1_RF_Fit": len(inner[1][0]),
                "Archived_WorldClim_Reusable": bool(valid.all()),
                "Pilot": bool(species in pilot_taxa and fold in (0, 1)),
            })
        require(np.array_equal(np.sort(assignments), np.flatnonzero(valid)),
                f"Test-fold coverage has a gap or duplication: {species}")

    frame = pd.DataFrame(records)
    nrows = int(frame.Matched_Test.sum())
    require(len(frame) == 245 and frame.Original_Test.sum() == 110924,
            "Original outer evaluation coverage mismatch")
    frame.to_csv(RUN / "MATCHED_FOLD_COVERAGE.csv", index=False)
    plan = {
        "status": "PASS", "protocol_sha256": digest(POLICY), "species": 49, "outer_folds": 245,
        "matched_evaluation_rows": nrows, "original_evaluation_rows": 110924,
        "dropped_presences": int(roster().n_presence.sum() - frame.Matched_Test_Presence.sum()),
        "dropped_background_rows": int(110924 - nrows - roster().n_presence.sum()
                                       + frame.Matched_Test_Presence.sum()),
        "refit_worldclim_cases": int((~frame.Archived_WorldClim_Reusable).sum()),
        "pilot_taxa": pilot_taxa, "pilot_folds": [0, 1],
    }
    write_json(RUN / "MATCHED_PREFLIGHT.json", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)


@lru_cache(maxsize=1)
def model_modules():
    sys.path.insert(0, str(ENGINE / "74_QK_normalized_attention"))
    sys.path.insert(0, str(RF_RESULTS))
    import exp74_common as engine
    import refit_upstream as upstream
    if not engine.torch.cuda.is_available():
        raise RuntimeError("The audited GPU runtime is unavailable")
    engine.pause_check = pause_check
    return engine, upstream


def pause_check():
    if (RUN / "PAUSE.flag").exists():
        raise RuntimeError("Voluntary pause requested. Completed checkpoints are retained.")


def fingerprint(X, y, sample_ids, fit, test, inner, engine, upstream, product, fold):
    h = hashlib.sha256()
    for file in [Path(__file__), POLICY, Path(upstream.__file__), Path(engine.__file__),
                 Path(engine.base.__file__), Path(engine.prior.__file__),
                 ENGINE / "56_Joint_complete_ablation/exp56_common.py",
                 ENGINE / "51_Ordered_optimization/exp51_common.py",
                 ENGINE / "03_code/model_snapshot/brflcf/core.py"]:
        h.update(file.read_bytes())
    h.update(f"{product}:{fold}:{engine.torch.__version__}".encode())
    h.update(pd.util.hash_pandas_object(sample_ids, index=False).to_numpy().tobytes())
    for value in [X[fit], y[fit], X[test], fit, test, *(indices for group in inner for indices in group)]:
        value = np.ascontiguousarray(value)
        h.update(str((value.dtype, value.shape)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def retainable_fit(engine, X, y, tests, prep, mask, seed, offset, guide, knots, checkpoint):
    if checkpoint is None:
        return engine.fit_predict(X, y, tests, prep, mask, "Full", seed, offset, guide, knots)
    collected = []
    original = engine.prior.ParameterEMA

    class RetainEMA(original):
        def __init__(self, model):
            super().__init__(model)
            collected.append(self)

    engine.prior.ParameterEMA = RetainEMA
    try:
        result = engine.fit_predict(X, y, tests, prep, mask, "Full", seed, offset, guide, knots)
    finally:
        engine.prior.ParameterEMA = original
    require(len(collected) == 1, "Expected one fitted map model")
    state = {key: value.detach().cpu() for key, value in collected[0].model.state_dict().items()}
    temporary = checkpoint.with_suffix(".tmp.pt")
    engine.torch.save(state, temporary)
    temporary.replace(checkpoint)
    return result


def fit_one(job, prepared=None):
    product, species, fold = job
    start = time.monotonic()
    pause_check()
    engine, upstream = model_modules()
    frame, values, valid = aligned_species(species) if prepared is None else prepared
    X, labels = values[product], frame.label.to_numpy(int)
    split = read_splits(species, fold)
    fit, test, inner = matched_partitions(split, valid, labels, job)
    key = fingerprint(X, labels, frame.Stable_Sample_ID, fit, test, inner, engine, upstream, product, fold)
    folder = RUN / "cases" / product / safe_name(species) / f"fold{fold:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "COMPLETE.json"
    if report_path.exists():
        cached = json.loads(report_path.read_text(encoding="utf-8"))
        require(cached["key"] == key, f"Saved case inputs differ: {job}")
        for filename, expected in cached["files"].items():
            require(digest(folder / filename) == expected, f"Cached case file changed: {filename}")
        return cached

    guide = np.full(len(fit), np.nan)
    for j, (fit_rf, val_rf, slots) in enumerate(inner):
        guide[slots] = upstream.rf(X[fit_rf], labels[fit_rf], X[val_rf], 142 + 100 * fold + j)
    require(bool(np.isfinite(guide).all()), f"Incomplete training-only RF guidance: {job}")
    seed = 142 + fold
    rf_test = upstream.rf(X[fit], labels[fit], X[test], seed)
    scaler = StandardScaler().fit(X[fit])
    scaled = scaler.transform(X[fit]).astype(np.float32)
    mask = upstream.selector(scaled, labels[fit], seed)
    knots = np.quantile(scaled, np.linspace(0, 1, 5), axis=0).T.astype(np.float32)
    prep = {"scaler": scaler, "scaled": scaled, "selected": mask}
    map_case = species == MAP_SPECIES and fold == MAP_FOLD
    member_values, details, filenames = [], [], []
    for offset in OFFSETS:
        pause_check()
        cache = folder / f"member_{offset}.npz"
        state = folder / f"ema_{offset}.pt" if map_case else None
        if cache.exists() and (state is None or state.exists()):
            with np.load(cache) as saved:
                require(str(saved["key"]) == key, f"Cached fit inputs differ: {job} {offset}")
                raw = saved["raw"].copy()
                seconds = float(saved["seconds"])
                updates = int(saved["updates"])
                expected_map = str(saved["map_sha256"])
            if state is not None:
                require(digest(state) == expected_map, f"Map weights changed: {state}")
        else:
            raw, _, losses, seconds, _, updates = retainable_fit(
                engine, X[fit], labels[fit], X[test], prep, mask, seed, offset, guide, knots, state
            )
            require(len(losses) == 60 and np.isfinite(losses).all(), f"Invalid training losses: {job} {offset}")
            expected_map = digest(state) if state else ""
            tmp = cache.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, key=key, raw=raw, losses=losses, seconds=seconds,
                                updates=updates, map_sha256=expected_map)
            tmp.replace(cache)
        require(raw.shape == (len(test),) and np.isfinite(raw).all(), f"Invalid predictions: {job}")
        member_values.append(engine.prior.mapped(raw, labels[fit], "Full"))
        details.append({"offset": offset, "seconds": seconds, "ema_updates": updates})
        filenames.append(cache.name)
        if state is not None:
            filenames.append(state.name)
        print(f"FIT {product} | {species} | {fold} | {offset} | {seconds:.1f} s", flush=True)

    full_test = .5 * (rf_test + np.mean(member_values, axis=0))
    output = pd.DataFrame({
        "Stable_Sample_ID": frame.iloc[test].Stable_Sample_ID.to_numpy(), "Observed": labels[test],
        "B-RF-LCF": full_test, "RF": rf_test,
    })
    output.to_parquet(folder / "predictions.parquet", index=False)
    filenames.append("predictions.parquet")
    result = {
        "status": "PASS", "product": product, "species": species, "fold": fold, "key": key,
        "train_rows": len(fit), "test_rows": len(test), "test_presence": int(labels[test].sum()),
        "selected_columns": [BIO[col] for col in mask], "seed": seed, "members": details,
        "seconds": time.monotonic() - start,
        "files": {name: digest(folder / name) for name in filenames},
    }
    write_json(report_path, result)
    return result


def run_jobs(stage, workers):
    pre = json.loads((RUN / "MATCHED_PREFLIGHT.json").read_text(encoding="utf-8"))
    require(pre["status"] == "PASS" and pre["protocol_sha256"] == digest(POLICY),
            "Review the preflight results before training")
    replay = json.loads((RUN / "worldclim_replay/REPLAY_REPORT.json").read_text(encoding="utf-8"))
    require(replay["status"] == "PASS", "WorldClim reproduction gate did not pass")
    coverage = pd.read_csv(RUN / "MATCHED_FOLD_COVERAGE.csv")
    if stage == "pilot":
        coverage = coverage[coverage.Pilot]

    chelsa = [("CHELSA", row.Species, int(row.Fold)) for row in coverage.itertuples(index=False)]
    wc = [("WorldClim", row.Species, int(row.Fold)) for row in coverage.itertuples(index=False)
          if not row.Archived_WorldClim_Reusable or (row.Species, row.Fold) == (MAP_SPECIES, MAP_FOLD)]
    jobs = chelsa + wc
    if stage == "full":
        pilot = json.loads((RUN / "PILOT_STATUS.json").read_text(encoding="utf-8"))
        require(pilot["status"] == "COMPLETE", "The measured pilot must finish before expansion")
        # Interleave changed-support WorldClim jobs so neither product waits behind the whole queue.
        jobs = [item for pair in zip(chelsa, wc) for item in pair] + chelsa[len(wc):] + wc[len(chelsa):]

    started = time.monotonic()
    elapsed = []
    status_path = RUN / f"{stage.upper()}_STATUS.json"
    write_json(status_path, {"status": "RUNNING", "expected_cases": len(jobs),
                             "completed_cases": 0, "workers": workers})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fit_one, job): job for job in jobs}
        try:
            for future in as_completed(futures):
                row = future.result()
                elapsed.append(row["seconds"])
                print(f"COMPLETE {len(elapsed)}/{len(jobs)} {futures[future]}", flush=True)
                write_json(status_path, {
                    "status": "RUNNING", "expected_cases": len(jobs),
                    "completed_cases": len(elapsed), "workers": workers,
                    "elapsed_seconds": time.monotonic() - started,
                })
        except BaseException as error:
            failed_job = futures.get(future)
            for pending in futures:
                pending.cancel()
            write_json(status_path, {
                "status": "FAILED", "expected_cases": len(jobs), "completed_cases": len(elapsed),
                "error": repr(error), "failed_job": failed_job,
            })
            raise

    wall = time.monotonic() - started
    write_json(status_path, {
        "status": "COMPLETE", "expected_cases": len(jobs), "completed_cases": len(elapsed),
        "workers": workers, "elapsed_seconds": wall, "case_median_seconds": float(np.median(elapsed)),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "pilot", "full"])
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=3)
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight()
    else:
        run_jobs(args.stage, args.workers)


if __name__ == "__main__":
    main()
