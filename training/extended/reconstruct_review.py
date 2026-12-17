"""Create the model input tables in a private run directory using provider grids."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

from prepare_maps import build
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "Data_S1/code/archive_entry_points"))
from reconstruct_climate import extract, BIO


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest()


def reconstruct(run, grids):
    expected = json.loads((HERE/"features.json").read_text(encoding="utf8"))
    cells = {}
    for key in expected:
        rows = pd.read_parquet(run/key, columns=["WC_grid_row", "WC_grid_col"])
        cells[key] = rows.WC_grid_row.to_numpy(np.int64)*43200 + rows.WC_grid_col.to_numpy(np.int64)
    unique = np.unique(np.concatenate(list(cells.values())))
    r, c = np.divmod(unique, 43200)
    centers = pd.DataFrame(dict(Longitude=-180.+(c+.5)/120., Latitude=90.-(r+.5)/120.))
    values = extract(centers, grids)[BIO].to_numpy("float32")
    results = {}
    for key, index in cells.items():
        frame = pd.read_parquet(run/key)
        matrix = values[np.searchsorted(unique, index)]
        if "Climate_Valid" in frame:
            matrix[~frame.Climate_Valid.to_numpy(bool)] = np.nan
            matrix = matrix.astype("float64")
        if digest(matrix) != expected[key]:
            raise ValueError(f"Predictor mismatch for {key}")
        frame = frame.drop(columns=["WC_grid_row", "WC_grid_col"])
        frame[BIO] = matrix
        frame.to_parquet(run/key, index=False, compression="zstd")
        results[key] = dict(rows=len(frame), sha256=digest(matrix))
    build(ROOT/"Data_S1/maps/paired_suitability_WGS84.tif", grids, run/"projection.parquet")
    points = pd.read_parquet(run/"projection.parquet")[BIO].to_numpy("float32")
    if digest(points) != (HERE/"projection.sha256").read_text().strip():
        raise ValueError("Map cell predictor mismatch")
    report = dict(status="PASS", verified_matrices=len(results), grid_cells=len(unique),
                  projection_rows=len(points), projection_sha256=digest(points), matrices=results)
    (run/"reconstruction.json").write_text(json.dumps(report, indent=2),encoding="utf8")
    print("Checked", len(results), "secondary matrices and", len(points), "projection rows.")


if __name__ == "__main__":
    reconstruct(Path(sys.argv[1]), Path(sys.argv[2]))
