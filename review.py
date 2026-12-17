"""Run the reviewer workflow with Python 3.11. See README.md for data and hardware requirements."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import venv
import webbrowser
from datetime import datetime

ROOT = Path(__file__).resolve().parent
STUDY_CSV = ROOT / "Data_S1/worldclim_reference/WorldClim_model_rows.csv"
TRAIN = ("example", "case", "full")
MODES = ("review", "inputs", *TRAIN)
DEFAULT = ROOT.parent / "B-RF-LCF-runs"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run(log, *command):
    command = list(map(str, command))
    print("\n>", " ".join(command[:6]), flush=True)
    with log.open("a", encoding="utf-8") as f:
        print("\n>", " ".join(command), file=f, flush=True)
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                f.write(line)
                f.flush()
                if not line.startswith(("Requirement already satisfied", "  Using cached", "Downloading ")):
                    print(line.rstrip(), flush=True)
            if process.wait():
                raise RuntimeError(f"{Path(command[0]).name} exited with code {process.returncode}. See {log}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def setup(a, log, work):
    extended = a.mode == "rapid"
    gpu = a.mode in TRAIN or extended
    requirements = ROOT / "requirements.txt"
    version = digest(requirements)[:12] + ("-cuda" if gpu else "-cpu")
    if extended:
        version += '-shap051'
    if a.use_current:
        python = Path(sys.executable)
    else:
        home = work / "environments" / version
        python = home / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
        if not python.exists():
            print("Creating isolated Python 3.11 environment", flush=True)
            venv.EnvBuilder(with_pip=True).create(home)
        marker = home / "installed.json"
        if not marker.exists():
            pip = [python, "-m", "pip", "--disable-pip-version-check", "install", "--retries", "4", "--timeout", "180"]
            if extended:
                run(log, *pip, "pip==25.3")
                pip.extend(["--resume-retries", "8"])
            run(log, *pip, "-r", requirements)
            if gpu:
                run(log, *pip, "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cu118")
                run(log, *pip, "-c", requirements, "elapid==1.0.3", "optuna==4.9.0", "xgboost==3.2.0")
                if extended:
                    run(log, *pip, "-c", requirements, "shap==0.51.0", "numba==0.65.1", "llvmlite==0.47.0")
            run(log, python, "-m", "pip", "check")
            write(marker, {"environment": version})
    if gpu:
        run(log, python, "-c", "import torch,elapid,optuna,xgboost; "
            "print('PyTorch',torch.__version__); "
            "raise SystemExit(0 if torch.cuda.is_available() else 'A CUDA GPU is required for training. Use review or inputs on CPU.')")
    return python


def summary(folder, report):
    def link(path, name):
        if (folder/path).is_file():
            return f'<a href="{path}">{html.escape(name)}</a>'
        return ""
    links = [link("execution.log", "Execution log"), link("report.json","Run metadata"),
             link("results/VERIFICATION_REPORT.json","Numerical checks"),
             link("results/CHELSA_model_rows.csv","CHELSA inputs and scores"),
             link("matrices/WorldClim_model_rows.csv","WorldClim inputs and scores (local use)"),
             link("comparison/WorldClim_columns.csv","Study and reconstructed column hashes"),
             link("comparison/WorldClim_differences.csv","Rows with differences"),
             link("comparison/WorldClim_comparison.json","WorldClim comparison summary"),
             link("matrices/CHELSA_input_check.json","CHELSA matrix checks"),
             link("matrices/WorldClim_input_check.json","WorldClim matrix checks"),
             link("training/maps/suitability_map_comparison.pdf","Projected Figure S1"),
             link("training/maps/paired_suitability_WGS84.tif","Projected GeoTIFF"),
             link("training/paired_refits.csv","Paired refits"),
             link("training/world/comparison.csv","WorldClim refit comparisons"),
             link("training/rebuilt/paired_effects.csv","Climate effects from refitted scores")]
    cards = []
    if "comparison" in report:
        comp=report["comparison"]
        text=(f'<section><b>WorldClim · {comp["status"]}</b>'
              f'<h2>{comp["matching_rows"]:,} of {comp["rows"]:,} rows match</h2>'
              f'{comp["matching_columns"]} of 931 species–variable columns match study hashes.<br>')
        if comp["local_reference"]:
            source = html.escape(report.get("comparison_source", "local CSV"))
            text += (f'Compared with {source} · {comp["different_values"]:,} differences in '
                     f'{comp["checked_values"]:,} values. Maximum absolute difference {comp["max_abs_error"]:.3g}.')
        else:
            text += 'Reference checks use point, column and species matrix hashes.'
        cards.append(text+'</section>')
    for prod, val in report.get("rf",{}).items():
        cards.append(f'<section><b>{prod} · random forest</b><h2>{val["test"]} held-out rows</h2>'
                     f'Average precision {val["average_precision"]:.6f}<br>Maximum score difference {val["max_error"]:.3g}<br>'
                     + link(f'example/{prod}_RF.csv',"Inspect sample predictions") + '</section>')
    if "map" in report:
        val=report["map"]
        cards.append(f'<section><b>New projections · Figure S1</b><h2>{val["shared_valid_grid_cells"]:,} cells</h2>'
                     f'Maximum band difference {max(val["max_abs_band_errors"]):.3g}<br>'
                     +link("training/maps/MAP_REPORT.json","Projection checks")+'</section>')
    if "fresh_comparison" in report:
        val=report["fresh_comparison"]
        cards.append(f'<section><b>New model fits</b><h2>{val["paired_rows"]:,} paired rows</h2>'
                     f'WorldClim model–fold comparisons {val["worldclim_model_folds"]:,}<br>'
                     f'CHELSA model–fold comparisons {val["chelsa_model_folds"]:,}<br>'
                     +link("training/summary.json","Score differences")+'</section>')
    if report.get("results"):
        cards.append('<section><b>Archived predictions</b><h2>11 tables · 23 supplements</h2>10 main figures and Figure S1 redrawn. Figure 3 is the original architecture diagram.</section>')
    groups = []
    for title, pattern in [("Main tables","tables/Manuscript_*.csv"),("Supplementary tables","supplementary_tables/*.csv"),("Figures","figures/*.pdf")]:
        files = sorted((folder/"results").glob(pattern))
        if files:
            groups.append(f"<h2>{title}</h2>"+"".join(link(f.relative_to(folder).as_posix(),f.stem.replace('_',' ')) for f in files))
    new = sorted((folder/"training/rebuilt").glob("*.csv"))
    if new:
        groups.insert(0, "<h2>Tables from refitted scores</h2>"+"".join(
            link(f.relative_to(folder).as_posix(),f.stem) for f in new))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B-RF-LCF | Reproduction report</title>
<style>body{margin:4% auto;padding:0 5%;max-width:1020px;color:#173835;font:16px/1.6 system-ui;background:#f5f7f3}
header{background:#113e3c;color:#fff;padding:25px;border-radius:12px}h1,h2{margin:9px 0}
h2{font-size:20px}section{background:#fff;border:1px solid #d6e0db;border-radius:8px;padding:17px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin:20px 0}
a{display:inline-block;margin:4px 12px 4px 0;color:#086058;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#922}</style>"""
    page += f'<header>B-RF-LCF · {report["mode"]}<h1>{report["status"]}</h1>{report["started"]}</header>'
    page += '<p>'+html.escape(report["scope"])+'</p>'
    if "error" in report:
        page += "<pre>"+html.escape(report["error"])+"</pre>"
    page += ''.join(links)+'<main>'+''.join(cards)+'</main>'+''.join(groups)+'</html>'
    (folder/"index.html").write_text(page, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES, default="review", nargs="?")
    parser.add_argument("--work", type=Path, default=DEFAULT, help="Writable directory outside the repository")
    parser.add_argument("--bio-dir", type=Path, help="Existing WorldClim 30s BIO directory or official ZIP")
    parser.add_argument("--reference-csv", type=Path, help="Use a separate local WorldClim CSV for direct comparison")
    parser.add_argument("--use-current", action="store_true", help="Use an existing provisioned environment without installing packages")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=False, help="Open the local HTML report")
    a = parser.parse_args()
    if sys.maxsize < 2**32 or sys.version_info[:2] != (3,11) or not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Use 64-bit Python 3.11 without optimization.")
    if a.reference_csv:
        a.reference_csv = a.reference_csv.resolve()
        if a.mode == "review" or not a.reference_csv.is_file():
            parser.error("--reference-csv requires a local CSV and a WorldClim mode.")
    if a.mode == "review" and a.bio_dir:
        parser.error("To include WorldClim, select inputs, example, case or full.")
    work = a.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error("Choose a work directory outside the repository.")
    if a.bio_dir:
        a.bio_dir = a.bio_dir.resolve()
        if not a.bio_dir.exists():
            parser.error("The supplied WorldClim path does not exist.")
    now = datetime.now().astimezone()
    batch = work / "reports" / now.strftime("%Y%m%d-%H%M%S-%f")
    batch.mkdir(parents=True)
    log = batch / "execution.log"
    report = dict(started=now.isoformat(), mode=a.mode, status="RUNNING", rf={},
                  scope="Tables and figures use archived predictions and plot data in the results folder. New fits are reported separately.")
    os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("Run folder:",batch,flush=True)
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    code = 1
    try:
        run(log, sys.executable, "-B", "reproduce.py", "check")
        report["manifest_sha256"] = digest(ROOT/"checksums.csv")
        write(batch/"report.json",report)
        py = setup(a, log, work)
        report["python"] = str(py)
        def call(*args):
            run(log,py,"-B","-u",*args)
        def load(rel):
            return json.loads((batch/rel).read_text(encoding="utf8"))
        for prod in (["CHELSA"] if a.mode=="review" else ["CHELSA","WorldClim"]):
            extra = []
            if prod == "WorldClim":
                from worldclim import obtain
                bio = obtain(work/"WorldClim",a.bio_dir)
                report["worldclim_source"] = "local" if a.bio_dir else "provider or verified cache"
                extra = ["--bio-dir",bio]
            call("refit.py","--inputs-only","--all","--out",batch/"matrices",*extra)
            matrices=load(f"matrices/{prod}_input_check.json")
            if len(matrices)!=49 or sum(m["rows"] for m in matrices)!=110924:
                raise ValueError("Incomplete matrix checks")
            report[prod+"_matrices"] = len(matrices)
            if prod == "WorldClim":
                reference = a.reference_csv or (STUDY_CSV if STUDY_CSV.is_file() else None)
                report["comparison_source"] = ("study CSV" if reference == STUDY_CSV else
                                               "user-supplied CSV" if reference else "study checksums")
                options = ["--reference-csv", reference] if reference else []
                try:
                    call("compare_worldclim.py", batch/"matrices/WorldClim_model_rows.csv",
                         "--out", batch/"comparison", *options)
                finally:
                    filename = "comparison/WorldClim_comparison.json"
                    if (batch/filename).is_file():
                        report["comparison"] = load(filename)
                        write(batch/"report.json", report)
            call("training/check_rf.py","--out",batch/"example",*extra)
            report["rf"][prod] = load(f"example/{prod}_RF.json")
            write(batch/"report.json",report)
        if a.mode == "full":
            call("training/collect.py", "--preflight")
        if a.mode in TRAIN:
            train = work / "fits" / report["manifest_sha256"][:16] / a.mode
            report["training_cache"] = str(train)
            if a.mode=="example":
                for prod, options in (("CHELSA",[]),("WorldClim",["--bio-dir",bio])):
                    call("refit.py","--out",train,*options)
                    report[prod+"_case"] = json.loads((train/f"{prod}_comparison.json").read_text())
            else:
                cases = ["--all"] if a.mode=="full" else []
                call("training/rebuild.py","--bio-dir",bio,"--out",train/"world",*cases)
                call("refit.py","--out",train/"paired",*cases)
                call("training/collect.py","--source",train,"--out",batch/"training",*cases)
                report["fresh_comparison"] = load("training/summary.json")
            paired = train if a.mode=="example" else train/"paired"
            if a.mode!="example":
                call("refit.py","--out",paired,"--bio-dir",bio)
            call("training/project.py","--bio-dir",bio,"--fits",paired,"--out",batch/"training/maps")
            report["map"] = load("training/maps/MAP_REPORT.json")
            report["scope"] += " RF and B-RF-LCF were refitted for both products, with verified checkpoints reused on resume."
            if a.mode in ("case","full"):
                report["scope"] += " The WorldClim comparison includes ten main models and four ablations."
        call("reproduce.py","all","--out",batch/"results")
        report["results"] = load("results/RESULTS.json")
        if report["results"]["status"] != "PASS":
            raise ValueError("Result verification failed")
        report["status"] = "PASS"
        code = 0
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="FAILED",error=str(exc) or "Interrupted")
        with log.open("a",encoding="utf8") as f:
            traceback.print_exc(file=f)
        print("FAILED:",report["error"],flush=True)
    finally:
        report["finished"]=datetime.now().astimezone().isoformat()
        write(batch/"report.json",report)
        summary(batch,report)
        print("Report:",batch/"index.html",flush=True)
        if a.open:
            webbrowser.open((batch/"index.html").as_uri())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
