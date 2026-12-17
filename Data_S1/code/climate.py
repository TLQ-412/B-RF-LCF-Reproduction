"""Check both sets of climate inputs using the accompanying Data S1 files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
DATA=HERE.parent
ROOT=DATA.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE/"archive_entry_points"))


def inputs(work,bio):
    import pandas as pd
    from join_inputs import build,load
    from reconstruct_climate import extract
    from compare_worldclim import compare
    from worldclim import obtain
    grids=obtain(work/"WorldClim",bio)
    xy=["occurrenceID","Longitude","Latitude"]
    source=pd.concat([load(DATA/name)[xy] for name in
                      ("occurrences_named.csv","background_points.csv")],ignore_index=True)
    if len(source)!=20084 or not source.occurrenceID.is_unique:
        raise ValueError("Source location count or identifiers")
    raw=extract(source,grids)
    locations=work/"WorldClim_at_points.csv"
    raw.to_csv(locations,index=False,float_format="%.17g")
    wc=work/"WorldClim_model_rows.csv"
    build(wc,locations)
    ref=DATA/"worldclim_reference/WorldClim_model_rows.csv"
    compare(wc,work/"comparison",ref if ref.exists() else None)
    build(work/"CHELSA_model_rows.csv")
    result={}
    for prod in ("WorldClim","CHELSA"):
        frame=load(work/(prod+"_model_rows.csv"))
        if prod=="WorldClim":
            known=load(DATA/"example_fold/worldclim_input_matches.csv").set_index("file")
            hashes={sp:known.at[sp.replace(" ","_")+".parquet","predictor_sha256"] for sp in frame.Species.unique()}
            cols=[f"bio{i}.tif" for i in range(1,20)]
        else:
            hashes=load(DATA/"sources/CHELSA_INPUT_HASHES.csv").set_index("Species").PredictorSHA256.to_dict()
            cols=[f"CHELSA_Bio{i}" for i in range(1,20)]
        passes=0
        for sp,g in frame.groupby("Species"):
            a=g.sort_values("Input_row")[cols].to_numpy("<f4")
            if hashlib.sha256(a.tobytes()).hexdigest()!=hashes[sp]:
                raise ValueError(sp+" predictor mismatch")
            passes+=1
        if passes!=49 or frame.groupby(["Species","Outer_Fold"]).ngroups!=245:
            raise ValueError("Incomplete folds")
        result[prod]=passes
    from verify_tables import run
    run(work/"paired")
    result.update(status="PASS",species_folds=245,rows=len(frame),source_points=len(raw))
    (work/"input_checks.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["inputs","example","maps","case","replay","full"])
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--bio-dir",type=Path)
    parser.add_argument("--release",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--workers",type=int,choices=[1],default=1,help=argparse.SUPPRESS)
    a=parser.parse_args()
    work=a.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error("Use a working folder outside the study package")
    work.mkdir(parents=True,exist_ok=True)
    bio=a.bio_dir.resolve() if a.bio_dir else None
    if a.stage=="inputs":
        inputs(work,bio)
    else:
        stage={"replay":"case","maps":"example"}.get(a.stage,a.stage)
        extra=["--bio-dir",str(bio)] if bio else []
        subprocess.run([sys.executable,"-B",str(ROOT/"review.py"),stage,
                        "--work",str(work),*extra],check=True)


if __name__=="__main__":
    main()
