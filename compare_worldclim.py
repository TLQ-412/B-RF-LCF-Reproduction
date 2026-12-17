"""Compare reconstructed WorldClim inputs with the study and an optional local CSV."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data_S1"
REFERENCE = DATA / "worldclim_reference"
BIO = [f"bio{i}.tif" for i in range(1, 20)]
KEY = ["Species", "Stable_Sample_ID"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip", low_memory=False)


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(values):
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def align(path, known):
    frame = read(path)
    require(set(frame.columns) == set(known.columns) | set(KEY + BIO),
            f"{path.name} must have the columns of WorldClim_model_rows.csv")
    frame = frame.set_index(KEY, verify_integrity=True)
    require(len(frame) == len(known) and known.index.isin(frame.index).all(),
            f"Sample identifiers differ in {path.name}")
    frame = frame.loc[known.index]
    same = frame[known.columns].eq(known) | (frame[known.columns].isna() & known.isna())
    if not same.all().all():
        row, col = np.argwhere(~same.to_numpy())[0]
        raise ValueError(f"{path.name} differs at {known.index[row]}, {known.columns[col]}")
    matrix = frame[BIO].to_numpy("<f4")
    require(np.isfinite(matrix).all(), f"Missing or non-finite predictors in {path.name}")
    return matrix


def compare(candidate, out, reference=None):
    sample = read(DATA / "model_samples.csv").sort_values(["Species", "Input_row"])
    scores = read(DATA / "paired_outer_predictions.csv")
    known = sample.merge(scores, on=KEY + ["Outer_Fold", "Observed"], validate="1:1")
    require(len(known) == len(sample) == len(scores) == 110924, "Study sample coverage")
    index = known.set_index(KEY, verify_integrity=True)
    x = align(candidate, index)
    points = read(REFERENCE / "points.csv").set_index("occurrenceID", verify_integrity=True)
    expected = read(REFERENCE / "variables.csv").set_index(["Species", "variable"], verify_integrity=True)
    require(len(points) == 19039 and len(expected) == 931, "Reference coverage")
    p = points.loc[known.occurrenceID]
    require(np.array_equal(p[["Longitude", "Latitude"]].values, known[["Longitude", "Latitude"]].values)
            and known.occurrenceID.value_counts().reindex(points.index).eq(points.model_rows).all(),
            "Point coordinates or counts differ")
    row_ok = np.array([digest(row) for row in x]) == p.BIO1_to_BIO19_sha256.to_numpy()
    direct = None
    summary = dict(rows=len(x), identifiers=len(points), predictors=19, checked_values=int(x.size),
                   matching_rows=int(row_ok.sum()), local_reference=reference is not None)
    if reference is not None:
        require(not reference.samefile(candidate), "Use a separate CSV for the comparison")
        other = align(reference, index)
        direct = x.view("<u4") != other.view("<u4")
        summary["different_values"] = int(direct.sum())
        summary["max_abs_error"] = float(np.max(np.abs(x.astype(float) - other)))
    records = []
    for sp, loc in known.groupby("Species").indices.items():
        for j in range(19):
            var = "BIO" + str(j + 1)
            record = expected.loc[(sp, var)]
            require(int(record.model_rows) == len(loc), f"Unexpected sample count for {sp}")
            checksum = digest(x[loc, j])
            row = dict(Species=sp, variable=var, model_rows=len(loc),
                       study_sha256=record.sha256, rebuilt_sha256=checksum, match=record.sha256 == checksum)
            if direct is not None:
                row["differences_from_local_csv"] = int(direct[loc, j].sum())
            records.append(row)
    result = pd.DataFrame(records)
    summary["matching_columns"] = int(result.match.sum())
    fail = ~row_ok
    if direct is not None:
        fail |= direct.any(axis=1)
    discrepancy = known.loc[fail, KEY + ["occurrenceID", "Input_row", "Longitude", "Latitude"]].copy()
    discrepancy["matches_study"] = row_ok[fail]
    if direct is not None:
        discrepancy["variables_different_from_local_csv"] = [
            " ".join("BIO" + str(j + 1) for j in np.flatnonzero(row)) for row in direct[fail]]
    ok = not fail.any() and len(result) == 931 and result.match.all()
    summary["status"] = "PASS" if ok else "FAILED"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "WorldClim_columns.csv", index=False)
    discrepancy.to_csv(out / "WorldClim_differences.csv", index=False)
    (out / "WorldClim_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("WorldClim comparison", summary, flush=True)
    require(ok, "WorldClim comparison failed. See WorldClim_columns.csv and WorldClim_differences.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-csv", type=Path, help="Optional separate local study-format CSV")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(ROOT) or (args.out.exists() and any(args.out.iterdir())):
        parser.error("Use a new or empty output folder outside the repository.")
    compare(args.candidate, args.out, args.reference_csv)
