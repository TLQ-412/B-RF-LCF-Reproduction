"""Render paired fold-0 suitability maps on their shared native-coordinate support."""
from pathlib import Path
import json
import math
import time

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.transform import array_bounds, rowcol
from rasterio.windows import Window, from_bounds
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from run_sensitivity import (
    BIO, MAP_FOLD, MAP_SPECIES, OFFSETS, RUN, aligned_species, digest, frozen_predictions,
    matched_partitions, model_modules, read_splits, require, safe_name, write_json,
)

BOUNDS = (166.0, -47.5, 179.0, -34.0)
import os
WC_RASTERS = Path(os.environ["SDM_BIO"])

def wc_grid(i):
    p = WC_RASTERS / f"wc2.1_30s_bio_{i}.tif"
    return p if p.exists() else WC_RASTERS / BIO[i-1]
CHELSA_RASTERS = RUN / "chelsa_local_inputs/rasters"
OUT = RUN / "maps"
PRODUCTS = ["WorldClim", "CHELSA"]


def intersecting_window(bounds, transform):
    w = from_bounds(*bounds, transform=transform)
    r0, c0 = math.floor(w.row_off), math.floor(w.col_off)
    r1, c1 = math.ceil(w.row_off + w.height), math.ceil(w.col_off + w.width)
    return Window(c0, r0, c1 - c0, r1 - r0)


def first_grid():
    with rasterio.open(wc_grid(1)) as src:
        require(src.crs.to_epsg() == 4326, "WorldClim map grid did not have WGS84 CRS")
        window = intersecting_window(BOUNDS, src.transform)
        transform = src.window_transform(window)
        band = src.read(1, window=window, masked=True).astype(np.float32).filled(np.nan)
    rows, cols = np.nonzero(np.isfinite(band))
    x, y = rasterio.transform.xy(transform, rows, cols)
    return band.shape, transform, rows, cols, np.asarray(x), np.asarray(y)


def sampled_values(path, x, y, transform=None, origin=(0, 0), decode=False):
    with rasterio.open(path) as grid:
        src = transform if transform is not None else grid.transform
        rows, cols = rowcol(src, x, y)
        rows, cols = np.asarray(rows) - origin[0], np.asarray(cols) - origin[1]
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        require(0 <= r0 < r1 <= grid.height and 0 <= c0 < c1 <= grid.width,
                f"Map points outside raster coverage: {path}")
        raw = grid.read(1, window=Window(c0, r0, c1-c0, r1-r0), masked=True)[rows-r0, cols-c0]
        if decode:
            raw = raw.astype(np.float64) * grid.scales[0] + grid.offsets[0]
        return raw.astype(np.float32).filled(np.nan)


def map_features(x, y):
    wc, chelsa = [], []
    if WC_RASTERS.is_file() and WC_RASTERS.suffix.lower()=='.csv':
        import pandas as pd
        points=pd.read_parquet(WC_RASTERS.parent/'projection.parquet')
        require(np.array_equal(points.Longitude,x) and np.array_equal(points.Latitude,y),'Projection grid mismatch')
        wc=list(points[BIO].to_numpy('float32').T)
    for i, name in enumerate(BIO, 1):
        if not WC_RASTERS.is_file():
            wc.append(sampled_values(wc_grid(i), x, y))
        path = CHELSA_RASTERS / f"CHELSA_bio{i}_1981-2010_V.2.1.tif"
        source = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        require(digest(path) == source["clip_sha256"], f"CHELSA crop changed: {path}")
        origin = source["source_window"][:2]
        chelsa.append(sampled_values(path, x, y, Affine(*source["source_transform"][:6]), origin, True))
    features = {"WorldClim": np.column_stack(wc), "CHELSA": np.column_stack(chelsa)}
    valid = np.isfinite(features["WorldClim"]).all(axis=1) & np.isfinite(features["CHELSA"]).all(axis=1)
    require(valid.any(), "No common map cells")
    return {key: value[valid] for key, value in features.items()}, valid


def make_predictions(pixels, engine, upstream):
    frame, X, valid = aligned_species(MAP_SPECIES)
    split = read_splits(MAP_SPECIES, MAP_FOLD)
    y = frame.label.to_numpy(int)
    fit, test, _ = matched_partitions(split, valid, y, (MAP_SPECIES, MAP_FOLD))
    score = {}
    evidence = {}
    for product in PRODUCTS:
        folder = RUN / "cases" / product / safe_name(MAP_SPECIES) / f"fold{MAP_FOLD:02d}"
        report = json.loads((folder / "COMPLETE.json").read_text(encoding="utf-8"))
        require(all(digest(folder / name) == known for name, known in report["files"].items()),
                f"Saved fold checkpoints changed: {product}")
        archived = pd.read_parquet(folder / "predictions.parquet")
        scaler = StandardScaler().fit(X[product][fit])
        scaled = scaler.transform(X[product][fit]).astype(np.float32)
        selected = upstream.selector(scaled, y[fit], report["seed"])
        require([BIO[i] for i in selected] == report["selected_columns"],
                f"Map refit selected a different variable list: {product}")
        knots = np.quantile(scaled, np.linspace(0, 1, 5), axis=0).T.astype(np.float32)

        models = []
        for offset in OFFSETS:
            model = engine.build_model(selected, "Full", report["seed"], offset, knots)
            model.load_state_dict(engine.torch.load(folder / f"ema_{offset}.pt", weights_only=True,
                                                  map_location=engine.core.DEVICE))
            model.eval()
            models.append(model)

        def neural_batches(feature_matrix, batch_size=2048):
            output = []
            with engine.torch.no_grad(), engine.torch.jit.optimized_execution(False):
                for start in range(0, len(feature_matrix), batch_size):
                    block = scaler.transform(feature_matrix[start:start + batch_size]).astype(np.float32)
                    inputs = engine.torch.from_numpy(block).to(engine.core.DEVICE)
                    member_scores = [
                        engine.prior.mapped(engine.torch.sigmoid(model(inputs)).cpu().numpy(), y[fit], "Full")
                        for model in models
                    ]
                    output.append(np.mean(member_scores, axis=0))
            return np.concatenate(output)

        test_score = .5 * (archived.RF.to_numpy() + neural_batches(X[product][test]))
        discrepancy = float(np.max(np.abs(test_score - archived["B-RF-LCF"])))
        require(discrepancy <= 1e-8, f"Reloaded map models did not reproduce the heldout scores: {product}")
        reference_discrepancy = None
        if product == "WorldClim" and valid.all():
            reference = frozen_predictions(MAP_SPECIES, MAP_FOLD, frame, test, "predictions.parquet")
            reference_discrepancy = float(np.max(np.abs(test_score - reference["B-RF-LCF"])))
            require(reference_discrepancy <= 1e-8, "Map WorldClim refit differs from the frozen prediction")

        tree = upstream.rf(X[product][fit], y[fit], pixels[product], report["seed"])
        score[product] = .5 * (tree + neural_batches(pixels[product]))
        require(np.isfinite(score[product]).all() and (score[product] >= 0).all()
                and (score[product] <= 1).all(), f"Map scores outside [0,1]: {product}")
        evidence[product] = {
            "retained_fold_test_rows": len(test),
            "reloaded_vs_saved_fold_max_abs_error": discrepancy,
            "reloaded_vs_frozen_worldclim_max_abs_error": reference_discrepancy,
        }
        print(f"MAP SCORES {product}: {len(score[product])}", flush=True)
    return score, evidence


def render(bands, extent, destination):
    style = {
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "savefig.facecolor": "white", "axes.edgecolor": "#5F6772",
    }
    with mpl.rc_context(style):
        fig, axs = plt.subplots(1, 3, figsize=(8, 4.1), sharex=True, sharey=True,
                                layout="constrained")
        titles = ["WorldClim 2.1\n1970–2000", "CHELSA 2.1\n1981–2010", "CHELSA − WorldClim"]
        seq = mpl.colormaps["viridis"].with_extremes(bad="#EEF0F2")
        diff = mpl.colormaps["RdBu_r"].with_extremes(bad="#EEF0F2")
        for panel, ax in enumerate(axs):
            low, high = (0, 1) if panel < 2 else (-1, 1)
            image = ax.imshow(np.ma.masked_invalid(bands[panel]), extent=extent, origin="upper",
                              interpolation="nearest", vmin=low, vmax=high,
                              cmap=seq if panel < 2 else diff)
            ax.set_title(titles[panel], fontweight="medium")
            ax.set_aspect(1 / np.cos(np.deg2rad((extent[2]+extent[3])/2)))
            ax.set_xticks([170, 175], ["170° E", "175° E"])
            ax.set_yticks([-45, -40, -35], ["45° S", "40° S", "35° S"])
            ax.tick_params(length=3, color="#5F6772", pad=2)
            if panel == 1:
                fig.colorbar(image, ax=axs[:2], orientation="horizontal", pad=.055,
                             shrink=.85, label="Relative suitability score", ticks=[0, .25, .5, .75, 1])
            if panel == 2:
                fig.colorbar(image, ax=ax, orientation="horizontal", pad=.055,
                             label="Difference in score", ticks=[-1, -.5, 0, .5, 1])
        fig.suptitle(r"$\it{Asplenium\ hookerianum}$  |  B-RF-LCF, outer fold 0", fontsize=12)
        fig.savefig(destination / "suitability_map_comparison.png", dpi=600)
        fig.savefig(destination / "suitability_map_comparison.pdf", dpi=600)
        plt.close(fig)


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=True)
    shape, transform, rows, cols, x, y = first_grid()
    features, valid = map_features(x, y)
    engine, upstream = model_modules()
    score, evidence = make_predictions(features, engine, upstream)
    bands = np.full((3, *shape), np.nan, dtype=np.float32)
    bands[0, rows[valid], cols[valid]] = score["WorldClim"]
    bands[1, rows[valid], cols[valid]] = score["CHELSA"]
    bands[2, rows[valid], cols[valid]] = score["CHELSA"] - score["WorldClim"]
    path = OUT / "paired_suitability_WGS84.tif"
    stored = np.where(np.isfinite(bands), bands, -9999.0)
    with rasterio.open(path, "w", driver="GTiff", crs="EPSG:4326", dtype="float32",
                       width=shape[1], height=shape[0], count=3, transform=transform,
                       compress="deflate", tiled=True, predictor=3, nodata=-9999.0) as dst:
        dst.write(stored)
        for i, label in enumerate(["WorldClim score", "CHELSA score", "CHELSA minus WorldClim score"], 1):
            dst.set_band_description(i, label)
        dst.update_tags(Species=MAP_SPECIES, Model="B-RF-LCF Full", OuterFold=MAP_FOLD,
                        PredictorExtraction="nearest native source cell at the same WGS84 query coordinates",
                        Target="relative environmental suitability under the study sampling design")
    west, south, east, north = array_bounds(*shape, transform)
    render(bands, (west, east, south, north), OUT)
    with rasterio.open(path) as check:
        require(check.crs.to_epsg() == 4326 and np.array_equal(check.read(), stored),
                "GeoTIFF readback or CRS does not match the computed array")
    change = score["CHELSA"] - score["WorldClim"]
    report = {
        "status": "PASS", "species": MAP_SPECIES, "fold": MAP_FOLD,
        "crs": "EPSG:4326", "bounds": [west, south, east, north], "shape": shape,
        "grid_resolution_degrees": [transform.a, abs(transform.e)],
        "shared_valid_grid_cells": int(valid.sum()), "worldclim_bio1_natural_mask_cells": len(valid),
        "common_cells_sampled_at_native_resolution": True,
        "missing_color": "#EEF0F2", "score_color_limits": [0, 1], "difference_color_limits": [-1, 1],
        "score_spatial_spearman": float(spearmanr(score["WorldClim"], score["CHELSA"]).statistic),
        "mean_abs_score_change": float(np.mean(np.abs(change))),
        "fold_inference_reload_checks": evidence, "elapsed_seconds": time.monotonic() - started,
        "TIF_sha256": digest(path),
    }
    write_json(OUT / "MAP_REPORT.json", report)
    (OUT / "CAPTION.txt").write_text(
        "Illustrative fold-matched B-RF-LCF suitability predictions for Asplenium hookerianum. "
        "The two models use identical original outer-fold training rows and independent fits to WorldClim or "
        "CHELSA. Both are projected to common 30-arcsecond cell centers and use a shared color scale. "
        "The gray background indicates cells outside common input support. These scores reflect relative "
        "suitability under the presence–background sample design. The map rank correlation is descriptive "
        "because neighboring grid cells are spatially dependent. Different source periods are part of "
        "the product sensitivity.\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
