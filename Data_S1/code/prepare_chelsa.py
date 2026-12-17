"""Fetch official CHELSA windows and extract the frozen study coordinates."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import json
import math

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from rasterio.windows import Window, from_bounds

import os
DATA = Path(__file__).resolve().parents[1]
RUN = Path(os.environ["SDM_RUN"])
WC = RUN / "worldclim_local_inputs"
OUT = RUN / "chelsa_local_inputs"
BASE_URL = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/"
GRID_BOUNDS = (166.0, -47.5, 179.0, -34.0)
COLUMNS = [f"bio{i}.tif" for i in range(1, 20)]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def head(url):
    with urlopen(Request(url, method="HEAD"), timeout=25) as response:
        return {key: response.headers.get(key) for key in ["ETag", "Last-Modified", "Content-Length"]}


def extract_layer(i, longitude, latitude, bounds):
    name = f"CHELSA_bio{i}_1981-2010_V.2.1.tif"
    url = BASE_URL + name
    path = OUT / "rasters" / name
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata["url"] != url or metadata["clip_sha256"] != sha256(path):
            raise ValueError(f"Clip provenance mismatch: {path}")
    else:
        headers = head(url)
        options = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_HTTP_TIMEOUT": "40",
            "GDAL_HTTP_CONNECTTIMEOUT": "12",
            "GDAL_HTTP_MAX_RETRY": "2",
            "GDAL_HTTP_RETRY_DELAY": "2",
            "CPL_VSIL_CURL_CHUNK_SIZE": "524288",
            "CPL_VSIL_CURL_CACHE_SIZE": "67108864",
        }
        with rasterio.Env(**options), rasterio.open("/vsicurl/" + url) as source:
            if source.crs.to_epsg() != 4326 or source.count != 1:
                raise ValueError(f"Unexpected CHELSA grid: {url}")
            requested = from_bounds(*bounds, transform=source.transform)
            r0 = math.floor(requested.row_off) - 2
            c0 = math.floor(requested.col_off) - 2
            r1 = math.ceil(requested.row_off + requested.height) + 2
            c1 = math.ceil(requested.col_off + requested.width) + 2
            window = Window(c0, r0, c1 - c0, r1 - r0)
            metadata = {
                "url": url,
                "remote_headers": headers,
                "source_shape": list(source.shape),
                "source_transform": tuple(source.transform),
                "source_window": [r0, c0, r1 - r0, c1 - c0],
                "dtype": source.dtypes[0],
                "scale": source.scales[0],
                "offset": source.offsets[0],
                "nodata": source.nodata,
                "band_tags": source.tags(1),
                "band_unit": source.units[0],
            }
            values = source.read(1, window=window, masked=True)
            profile = {
                "driver": "GTiff", "height": values.shape[0], "width": values.shape[1],
                "count": 1, "dtype": values.dtype, "crs": source.crs,
                "transform": source.window_transform(window), "compress": "deflate", "tiled": True,
                "nodata": source.nodata,
            }
            tmp = path.with_suffix(".tmp.tif")
            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(tmp, "w", **profile) as out:
                out.write(values.data, 1)
                if np.any(np.ma.getmaskarray(values)):
                    out.write_mask((~np.ma.getmaskarray(values)).astype(np.uint8) * 255)
                out.scales = source.scales
                out.offsets = source.offsets
            if head(url) != headers:
                raise ValueError(f"Source changed during ranged reading: {url}")
        tmp.replace(path)
        metadata["clip_sha256"] = sha256(path)
        write_json(sidecar, metadata)

    # Use the original global transform for cell assignment. This preserves the
    # source row/column mapping at grid boundaries after translating the crop.
    from affine import Affine
    original = Affine(*metadata["source_transform"][:6])
    rows, cols = rowcol(original, longitude, latitude)
    r0, c0, _, _ = metadata["source_window"]
    rows, cols = np.asarray(rows) - r0, np.asarray(cols) - c0
    with rasterio.open(path) as src:
        if not ((rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)).all():
            raise ValueError(f"Frozen points outside cropped layer {i}")
        raw = src.read(1, masked=True)[rows, cols]
        decoded = np.ma.array(raw, dtype=np.float64) * src.scales[0] + src.offsets[0]
        values = decoded.filled(np.nan).astype(np.float32)
    values[~np.isfinite(values)] = np.nan
    metadata["n_invalid_at_frozen_coordinates"] = int(np.isnan(values).sum())
    if not np.isfinite(values).any():
        raise ValueError(f"No finite sample values in {name}")
    metadata["decoded_min"] = float(np.nanmin(values))
    metadata["decoded_max"] = float(np.nanmax(values))
    print(f"BIO{i} | {len(values) - metadata['n_invalid_at_frozen_coordinates']} valid | "
          f"{metadata['decoded_min']:.5g} to {metadata['decoded_max']:.5g}", flush=True)
    return values, metadata


def main():
    (OUT / "rasters").mkdir(parents=True, exist_ok=True)
    points = pd.read_parquet(
        WC / "climate_by_occurrenceID.parquet", columns=["occurrenceID", "Longitude", "Latitude"]
    )
    if len(points) != 20084 or not points.occurrenceID.is_unique:
        raise ValueError("Frozen coordinate IDs or count differ from the main analysis")
    lon, lat = points.Longitude.to_numpy(), points.Latitude.to_numpy()
    xmin, ymin, xmax, ymax = GRID_BOUNDS
    bounds = (min(xmin, float(lon.min())), min(ymin, float(lat.min())),
              max(xmax, float(lon.max())), max(ymax, float(lat.max())))
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = list(pool.map(lambda i: extract_layer(i, lon, lat, bounds), range(1, 20)))
    matrix = np.column_stack([values for values, _ in fetched])
    points[COLUMNS] = matrix
    points["CHELSA_valid"] = np.isfinite(matrix).all(axis=1)
    points.to_parquet(OUT / "predictors_by_occurrenceID.parquet", index=False)

    lookup = points.set_index("occurrenceID")
    species_folder = OUT / "species"
    species_folder.mkdir(exist_ok=True)
    rows = []
    for path in sorted((WC / "species").glob("*.parquet")):
        data = pd.read_parquet(path)
        values = lookup.loc[data.occurrenceID, COLUMNS].to_numpy(np.float32)
        keep = np.isfinite(values).all(axis=1)
        label = data.label.to_numpy(int)
        data[COLUMNS] = values
        data.to_parquet(species_folder / path.name, index=False)
        rows.append({
            "Species": path.stem.replace("_", " "),
            "OriginalRows": len(data), "CommonValidRows": int(keep.sum()),
            "RemovedPresence": int((~keep & (label == 1)).sum()),
            "RemovedBackground": int((~keep & (label == 0)).sum()),
            "PredictorSHA256": hashlib.sha256(values.tobytes()).hexdigest(),
        })
    if len(rows) != 49 or sum(row["OriginalRows"] for row in rows) != 110924:
        raise ValueError("Species roster or row count differs from the archive")
    pd.DataFrame(rows).to_csv(OUT / "COVERAGE_BY_SPECIES.csv", index=False)
    write_json(OUT / "SOURCES_AND_COVERAGE.json", {
        "status": "PASS", "source": "CHELSA v2.1 historical climatology 1981–2010",
        "source_documentation": "https://www.chelsa-climate.org/datasets/chelsa_bioclim",
        "global_data_access": "Native raster cells read as ranged windows and copied to local GeoTIFF clips",
        "values": "GeoTIFF band scale and offset applied; original native cell assignment; no interpolation",
        "coordinate_rows": len(points), "valid_coordinates": int(points.CHELSA_valid.sum()),
        "original_species_rows": sum(row["OriginalRows"] for row in rows),
        "common_valid_species_rows": sum(row["CommonValidRows"] for row in rows),
        "layers": [metadata for _, metadata in fetched],
    })
    print(f"CHELSA INPUTS COMPLETE | {int(points.CHELSA_valid.sum())}/{len(points)} coordinates", flush=True)


if __name__ == "__main__":
    main()
