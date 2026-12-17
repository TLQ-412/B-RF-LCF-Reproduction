"""Rebuild the article results from archived held-out predictions and plot data."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data_S1"
INPUT = ROOT / "inputs"
TABLES = ROOT / "tables"
ANALYSIS = ROOT / "analysis"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def integrity():
    items = csv_rows(ROOT/"checksums.csv")
    for item in items:
        path = (ROOT / item["path"]).resolve()
        check(path.is_relative_to(ROOT) and path.is_file(), "Missing file: "+str(path))
        check(sha(path)==item["sha256"], "Checksum mismatch: "+str(path))
    print(f"Verified {len(items)} input and source files.", flush=True)
    return len(items)

def unpack(work):
    index = {i["path"]: i for i in csv_rows(INPUT/"index.csv")}
    for part in sorted(INPUT.glob("*.zip")):
        with ZipFile(part) as z:
            for name in z.namelist():
                item = index.pop(name)
                target = (work/name).resolve()
                check(target.is_relative_to(work) and item["part"]==part.name, name)
                target.parent.mkdir(parents=True,exist_ok=True)
                content = z.read(name)
                check(hashlib.sha256(content).hexdigest()==item["sha256"],name)
                target.write_bytes(content)
    check(not index,"Missing input parts")
    for folder in ["data","tables","figures"]:
        (work/folder).mkdir(exist_ok=True)
    for name in ["species_manifest.csv","occurrences_named.csv"]:
        shutil.copyfile(DATA/name,work/"data"/name)
    shutil.copyfile(INPUT/"Main_outer_test_predictions.csv.gz",work/"data/Main_outer_test_predictions.csv.gz")
    shutil.copyfile(INPUT/"Predictor_correlations.csv",work/"tables/Predictor_correlations.csv")
    shutil.copyfile(INPUT/"FIGURE_INDEX.csv",work/"figures/FIGURE_INDEX.csv")
    for p in TABLES.glob("S*.csv"):
        shutil.copyfile(p,work/"tables"/p.name)

def run(file,*args):
    subprocess.run([sys.executable,"-B","-X","utf8",str(file),*map(str,args)],check=True)

def plots(work,out):
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    run(ANALYSIS/"render_figures.py",work)
    run(DATA/"code/render_figure2.py",work,out)
    run(DATA/"code/render_figure8.py",figures)
    shutil.copyfile(INPUT/"Figure_03.pdf",figures/"Figure_03.pdf")
    run(ANALYSIS/"figure_s1.py",DATA/"maps/paired_suitability_WGS84.tif",figures)
    for label in [f"{n:02d}" for n in range(1,12)]+["S1"]:
        p = figures/f"Figure_{label}.pdf"
        check(p.is_file() and p.read_bytes().startswith(b"%PDF-"),str(p))

def audit(work,out):
    run(ANALYSIS/"verify_all.py","--root",work,"--output",out)

def climate(out):
    run(DATA/"code/verify_worked_fold.py")
    run(DATA/"code/verify_tables.py","--output",out/"climate")
    run(DATA/"code/join_inputs.py",out/"CHELSA_model_rows.csv")
    import pandas as pd
    df=pd.read_csv(out/"CHELSA_model_rows.csv",float_precision="round_trip",low_memory=False)
    pick=df[(df.Species=="Asplenium hookerianum") & (df.Outer_Fold==0)]
    case=pd.read_csv(DATA/"example_fold/point_to_prediction.csv",float_precision="round_trip")
    check(len(case)==len(pick)==479,"Worked example coverage")
    pd.testing.assert_frame_equal(pick.set_index("Stable_Sample_ID").sort_index()[case.set_index("Stable_Sample_ID").columns],case.set_index("Stable_Sample_ID").sort_index(),check_dtype=False,rtol=0,atol=1e-12)
    refs=csv_rows(DATA/"sources/S20_ITIS_TSN_crosscheck.csv")
    check(len(refs)==49 and sum(bool(x["ITIS_accepted_TSN"]) for x in refs)==11,"Taxonomic crosswalk")
    check([x["Modelling_name"] for x in refs]==[x["species_name"] for x in csv_rows(DATA/"species_manifest.csv")],"Taxonomic roster")
    for j,name in enumerate(["paired_effects","species_paired_results","fold_metrics"],21):
        check(sha(next(TABLES.glob(f"S{j}_*.csv")))==sha(DATA/"paired_results"/(name+".csv")),name)
    for j,src in [(19,"example_fold/point_to_prediction.csv"),(20,"sources/S20_ITIS_TSN_crosscheck.csv")]:
        check(sha(next(TABLES.glob(f"S{j}_*.csv")))==sha(DATA/src),src)
    print("Verified S19–S23.",flush=True)

def collect(out):
    import pandas as pd
    expected=sorted((ROOT/"expected").glob("Manuscript_*.csv"))
    check(len(expected)==11,"Main table count")
    for p in expected:
        a=pd.read_csv(p)
        b=pd.read_csv(out/"tables"/p.name)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=0)
    sup=out/"supplementary_tables"
    sup.mkdir()
    for i in range(1,24):
        f=next(TABLES.glob(f"S{i}_*.csv"))
        if i<=18:
            source=out/f"S{i}.csv"
        elif i<=20:
            source=DATA/["example_fold/point_to_prediction.csv","sources/S20_ITIS_TSN_crosscheck.csv"][i-19]
        else:
            source=out/"climate"/["paired_effects.csv","species_paired_results.csv","fold_metrics.csv"][i-21]
        check(len(csv_rows(f))==len(csv_rows(source)), f.name)
        shutil.copyfile(source,sup/f.name)
    report=json.loads((out/"VERIFICATION_REPORT.json").read_text())
    check(report["status"]=="PASS","Original analyses")
    return {"main_tables":11,"supplementary_tables":23,"max_absolute_difference":max(x.get("max_abs_difference",0) for x in report["checks"])}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["all","check","climate","figures"],nargs="?",default="all")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs")
    args=parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run Python without optimization so validation checks are enabled.")
    count=integrity()
    if args.mode=="check":return
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose an empty output directory with --out.")
    out.mkdir(exist_ok=True,parents=True)
    os.environ.update(BRFLCF_OUTPUT=str(out),PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    report=dict(mode=args.mode,files_checked=count,models_retrained=False)
    if args.mode=="climate":
        climate(out)
    else:
        with tempfile.TemporaryDirectory(prefix="plant_") as tmp:
            work=Path(tmp).resolve()
            unpack(work)
            if args.mode=="figures":
                plots(work,out)
            else:
                with ThreadPoolExecutor(2) as pool:
                    a=pool.submit(audit,work,out)
                    b=pool.submit(plots,work,out)
                    run(ANALYSIS/"render_tables.py",work)
                    climate(out)
                    a.result()
                    b.result()
                report.update(collect(out))
            report.update(redrawn_main_figures=10,restored_diagram=3,supplementary_map=1)
    report["status"]="PASS"
    (out/"RESULTS.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

