"""Verify file links, the worked fold, and optional native WorldClim inputs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BIO = [f"bio{i}.tif" for i in range(1, 20)]


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def verify():
    result = json.loads((ROOT / "example_fold/REPLAY_REPORT.json").read_text(encoding="utf-8"))
    rows = csv_rows(ROOT / "example_fold/coordinates_to_heldout_predictions.csv")
    membership = csv_rows(ROOT / "example_fold/sample_roles_and_coordinates.csv")
    observed = np.asarray([int(row["label"]) for row in rows])
    ids = {row["Stable_Sample_ID"] for row in membership if row["Role"] == "held_out"}
    assert len(membership) == 2035 and len(ids) == len(rows) == 479
    assert ids == {row["Stable_Sample_ID"] for row in rows}
    differences = {}
    for model in ["B-RF-LCF", "RF"]:
        p = np.asarray([float(row["Replayed_" + model]) for row in rows])
        q = np.asarray([float(row["Archived_" + model]) for row in rows])
        from_report = result["checks"][model]["metrics"]
        differences[model] = float(np.max(np.abs(p - q)))
        assert differences[model] < 1e-8
        assert abs(average_precision_score(observed, p) - from_report["PR_AUC"]) < 1e-12
        assert abs(roc_auc_score(observed, p) - from_report["ROC_AUC"]) < 1e-12
    return membership, differences


def extract(folder, rows, output):
    import sys
    import pandas as pd
    sys.path.insert(0, str(ROOT/"code/archive_entry_points"))
    from reconstruct_climate import extract as extract_grid
    coordinates = pd.DataFrame({k:[float(row[k]) for row in rows] for k in ["Longitude","Latitude"]})
    matrix = extract_grid(coordinates,folder)[BIO].to_numpy("<f4")
    checksum = sha256(matrix.tobytes(order="C")).hexdigest()
    expected = json.loads((ROOT / "example_fold/WORLDCLIM_EXPECTED.json").read_text(encoding="utf-8"))
    if checksum != expected["float32_row_major_sha256"]:
        raise ValueError(f"Input hash differs. Expected {expected['float32_row_major_sha256']}, got {checksum}")
    if output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Choose a local output folder outside Data S1 for the provider values.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Stable_Sample_ID", *BIO])
        for row, values in zip(rows, matrix):
            writer.writerow([row["Stable_Sample_ID"], *values])
    print(f"PASS: {len(rows)} x {len(BIO)} input matrix SHA-256 {checksum}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worldclim-dir", type=Path, help="Unpacked official 30 arc-second BIO TIFFs")
    parser.add_argument("--output", type=Path, help="Local output CSV outside the review bundle")
    args = parser.parse_args()
    rows, metrics = verify()
    print("PASS: 479 held-out IDs, AP, ROC-AUC and archived/retrained scores.")
    print(json.dumps(metrics, sort_keys=True))
    if args.worldclim_dir:
        if args.output is None:
            parser.error("--output is required when --worldclim-dir is given")
        extract(args.worldclim_dir, rows, args.output)
