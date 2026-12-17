"""Rebuild supplementary analyses from the prepared study inputs."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = Path(os.environ["BR_RUN"]).resolve()
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf8"))
MAP = "Asplenium hookerianum"
LAND = ("Podocarpus laetus", "Pilosella officinarum")
SURVEY = "Pterophylla racemosa"


def reference_index():
    index = {}
    with (REPO / "inputs/index.csv").open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        assert {"part", "path", "sha256"} <= set(reader.fieldnames), reader.fieldnames
        for row in reader:
            index["/".join(row["path"].split("/")[-2:])] = row
    required = set()
    for job in CASES["study"]:
        if job["kind"] == "sensitivity":
            names = ["predictions.parquet", "training_oof.parquet", "metrics.csv", "selection.json"]
        elif job["kind"] == "external3":
            names = ["external_predictions.parquet", "metrics.csv", "selection.json"]
        elif job["kind"] == "illustration":
            names = ["permutation_importance.csv", "response_curves.csv", "SHAP.npz", "suitability_maps.tif"]
        elif job["species"] in LAND:
            names = ["PA_with_LCDB.parquet"]
        else:
            continue
        required.update(job["id"] + "/" + name for name in names)
    required.update(job["id"] + "/predictions.parquet" for job in CASES["nested"])
    assert required <= set(index), sorted(required - set(index))[:5]
    for part in {index[k]["part"] for k in required}:
        assert (REPO / "inputs" / part).is_file(), part
    return index


def unpack():
    reference_index()
    with (HERE / "inventory.csv").open(encoding="utf8") as f:
        expected = {a["path"]: a for a in csv.DictReader(f)}
    for name in ("sensitivity.zip", "survey.zip"):
        with zipfile.ZipFile(HERE / name) as pack:
            for key in pack.namelist():
                dest = (RUN / key).resolve()
                assert dest.is_relative_to(RUN) and not dest.exists(), key
                row = expected.pop(key)
                raw = pack.read(key)
                assert len(raw) == int(row["bytes"]) and hashlib.sha256(raw).hexdigest() == row["sha256"], key
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
    assert not expected
    for j in CASES["study"]:
        if j["kind"] == "sensitivity":
            base = RUN / "sensitivity" / j["scenario"] / j["species"].replace(" ", "_")
            assert base.with_suffix(".parquet").is_file()
            assert (base / f"fold{j['fold']:02d}.npz").is_file()
    for j in CASES["nested"]:
        assert (RUN / "forest" / j["split_path"]).is_file()
    print("Verified supplementary input files and split coverage.")


def select(mode):
    chosen = []
    for j in CASES["study"]:
        kind, sp = j["kind"], j["species"]
        if mode or (kind == "sensitivity" and sp == "Aciphylla aurea" and j["fold"] == 0) or (
            kind == "external3" and sp == "Coprosma dumosa"
        ) or (kind == "production" and sp in (*LAND, MAP)) or kind == "illustration":
            chosen.append(j)
    return chosen


def study(suite, all_cases):
    import jobs85 as models
    import worker89 as forest
    import worker90 as nested
    from common85 import complete, torch
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    if suite == "forest":
        selected = [j for j in CASES["forest"] if all_cases or j["species"] == SURVEY]
        for sp in sorted({j["species"] for j in selected}):
            print("Fit survey model", sp, flush=True)
            forest.fit_model(dict(species=sp))
            assert complete(forest.model_path(sp))
            thresholds = json.loads((forest.model_path(sp) / "bundle.json").read_text())["thresholds"]
            for kind in ("prediction", "calibration"):
                for j in selected:
                    if j["kind"] == kind and j["species"] == sp:
                        print(j["id"], flush=True)
                        forest.run(dict(j, thresholds=thresholds))
                        assert complete(forest.folder(j))
            for j in CASES["nested"]:
                if j["species"] == sp:
                    nested.run(j)
                    assert complete(nested.folder(j))
        return
    if suite == "external3":
        import run_three_predictor_benchmark as benchmark
        benchmark.main(None if all_cases else "Coprosma dumosa")
        torch.set_num_threads(1)
    if suite == "illustration":
        import figures85
        function = figures85.illustration
    else:
        function = getattr(models, suite)
    for j in select(all_cases):
        if j["kind"] == suite:
            print("Fit", j["id"], flush=True)
            function(j)
            assert complete(models.folder(j))
            models.prior.clear_cache()


def audit(all_cases):
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.io import MemoryFile
    from common85 import complete
    index = reference_index()
    differences = []

    def record(name, error, n, tol=1e-8):
        assert np.isfinite(error) and error <= tol, (name, error, tol)
        differences.append(dict(item=name, n=int(n), max_abs_error=float(error), tolerance=tol))

    def archived(key):
        item = index[key]
        with zipfile.ZipFile(REPO / "inputs" / item["part"]) as pack:
            raw = pack.read(item["path"])
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        return raw

    def check(folder, name):
        key = folder.name + "/" + name
        raw = archived(key)
        target = folder / name
        if name == "selection.json":
            a = json.loads(raw)["thresholds"]
            b = json.loads(target.read_bytes())["thresholds"]
            assert set(a) == set(b)
            record(key, max(abs(a[k]-b[k]) for k in a), len(a))
            return
        read = pd.read_parquet if name.endswith(".parquet") else lambda p: pd.read_csv(p, float_precision="round_trip")
        a, b = read(io.BytesIO(raw)), read(target)
        assert len(a) == len(b) and set(a) <= set(b), key
        maximum = 0.
        for col in a:
            u, v = a[col], b[col]
            if pd.api.types.is_numeric_dtype(u):
                x, y = u.to_numpy(float), v.to_numpy(float)
                assert np.array_equal(np.isnan(x), np.isnan(y)), (key, col)
                maximum = max(maximum, np.max(abs(x[~np.isnan(x)]-y[~np.isnan(x)]), initial=0.))
            else:
                assert np.array_equal(u.astype(str), v.astype(str)), (key, col)
        record(key, maximum, len(a))

    for job in select(all_cases):
        folder = RUN / "study/01_tasks" / job["id"]
        assert complete(folder), folder
        if job["kind"] == "sensitivity":
            for name in ("predictions.parquet", "training_oof.parquet", "metrics.csv", "selection.json"):
                check(folder, name)
        if job["kind"] == "external3":
            for name in ("external_predictions.parquet", "metrics.csv", "selection.json"):
                check(folder, name)
        if job["kind"] == "production" and job["id"]+"/PA_with_LCDB.parquet" in index:
            check(folder, "PA_with_LCDB.parquet")
    for job in CASES["nested"]:
        if all_cases or job["species"] == SURVEY:
            folder = RUN / "nested/01_tasks" / job["id"]
            assert complete(folder)
            check(folder, "predictions.parquet")
    expected = 37 if not all_cases else sum(
        len([k for k in index if k.startswith(j["id"]+"/") and k.split("/")[-1] in
             {"PA_with_LCDB.parquet"}]) for j in CASES["study"] if j["kind"]=="production"
    ) + 1458*4 + 18*3 + 25
    assert len(differences) == expected, (len(differences),expected)
    fig = RUN / "study/01_tasks/illustration"
    for f in ["permutation_importance.csv", "response_curves.csv"]:
        check(fig, f)
    with np.load(fig/"SHAP.npz") as new, np.load(io.BytesIO(archived("illustration/SHAP.npz"))) as old:
        for k in old.files:
            if np.issubdtype(old[k].dtype, np.number):
                record("SHAP/"+k, np.max(abs(old[k]-new[k])), old[k].size, 1e-7)
            else:
                assert np.array_equal(old[k], new[k])
    with MemoryFile(archived("illustration/suitability_maps.tif")) as mf, mf.open() as old, rasterio.open(fig/"suitability_maps.tif") as new:
        assert old.crs == new.crs and old.transform == new.transform and old.count == new.count == 8
        for i in range(1,9):
            x, y = old.read(i), new.read(i)
            assert np.array_equal(np.isfinite(x), np.isfinite(y)) and np.isfinite(x).sum() == 416993
            record("main_map/band_"+str(i),np.nanmax(abs(x-y)),416993,1e-7)
    members = list((RUN/"study").rglob("prediction.npz")) + list((RUN/"forest").rglob("prediction.npz"))
    if not all_cases:
        assert len(members)==96, len(members)
    for f in members:
        with np.load(f) as results:
            assert len(results["losses"]) == 60 and np.isfinite(results["losses"]).all() and np.isfinite(results["q"]).all()
    report = dict(status="PASS", supplementary_fits=len(members), matched_files=expected, comparisons=differences)
    (RUN.parent/"secondary.json").write_text(json.dumps(report,indent=2,allow_nan=False), encoding="utf8")
    print("PASS", expected, "secondary output files, interpretation and maps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["unpack", "sensitivity", "external3", "production", "forest", "illustration", "audit"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python assertions are required.")
    if args.stage == "unpack":
        unpack()
    elif args.stage == "audit":
        audit(args.all)
    else:
        study(args.stage,args.all)
