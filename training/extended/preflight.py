"""Validate all point matrices, fold indices and survey joins without model fitting."""
from bench import *
import numpy as np
import pandas as pd
import rasterio
sys.path.insert(0, str(REPO / "Data_S1/code/archive_entry_points"))
from reconstruct_climate import extract, BIO


def validate():
    data = REPO / "Data_S1"
    frame = pd.read_csv(data / "model_samples.csv", float_precision="round_trip")
    hashes = pd.read_csv(data / "example_fold/worldclim_input_matches.csv").set_index("file")
    points = extract(frame.drop_duplicates("occurrenceID"), RUN/"WorldClim_model_rows.csv")
    values = points.set_index("occurrenceID")[BIO]
    assert len(frame) == 110924 and frame.Species.nunique() == 49
    for sp, df in frame.groupby("Species"):
        name = sp.replace(" ","_")
        df = df.sort_values("Input_row")
        x = values.loc[df.occurrenceID].to_numpy("float32")
        assert hashlib.sha256(x.tobytes()).hexdigest() == hashes.at[name+".parquet","predictor_sha256"], sp
        weights = RUN / "weights" / (name+".parquet")
        if weights.is_file():
            prior = pd.read_parquet(weights)
            assert np.array_equal(prior.Stable_Sample_ID, df.Stable_Sample_ID)
            assert np.array_equal(prior.Observed, df.Observed)
    print("49 WorldClim matrices match study digests.", flush=True)
    count = 0
    for cfg in (RUN/"sensitivity").iterdir():
        for f in cfg.glob("*.parquet"):
            df = pd.read_parquet(f)
            assert df.Stable_Sample_ID.is_unique and np.isfinite(df[BIO].to_numpy()).all()
            for partition in f.with_suffix("").glob("*.npz"):
                with np.load(partition) as split:
                    a,v,g = split["train"], split["test"], split["groups"]
                    assert np.array_equal(np.sort(np.r_[a,v]), np.arange(len(df)))
                    assert not np.intersect1d(g[a],g[v]).size
                    inner = []
                    for k in ("inner0","inner1"):
                        i,j = split[k+"_fit"],split[k+"_val"]
                        assert np.array_equal(np.sort(np.r_[i,j]), np.arange(len(a)))
                        assert not np.intersect1d(g[a[i]], g[a[j]]).size
                        inner.extend(j)
                    assert np.array_equal(np.sort(inner), np.arange(len(a)))
                    count += 1
    assert count == 1458, count
    print(count,"sensitivity splits with disjoint spatial groups.",flush=True)
    survey = pd.read_parquet(RUN/"forest/01_data/external_PA_audited.parquet")
    for case in CASES["nested"]:
        selected = survey[survey.Species.eq(case["species"]) & survey.Dataset.eq(case["dataset"]) & survey[case["eligibility_column"]]]
        with np.load(RUN / "forest" / case["split_path"]) as z:
            assert np.array_equal(selected.Plot_ID.astype(str),z["Plot_ID"]),case["id"]
            for level in np.unique(z["folds"]):
                take = z["folds"]==level
                assert not np.intersect1d(z["groups"][take],z["groups"][~take]).size
    projection = pd.read_parquet(RUN/"projection.parquet")
    with rasterio.open(data/"maps/paired_suitability_WGS84.tif") as f:
        x,y = rasterio.transform.xy(f.transform,*np.nonzero(f.read_masks(1)))
        assert np.array_equal(projection.Longitude,x) and np.array_equal(projection.Latitude,y)
        assert len(x)==416993 and np.isfinite(projection[BIO].to_numpy()).all()
    print("All 25 nested survey partitions and 416,993 projection rows verified.",flush=True)


if __name__=="__main__":
    validate()
