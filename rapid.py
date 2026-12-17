"""Reconstruct WorldClim inputs and refit representative cases for each analysis."""
import argparse
import csv
from datetime import datetime
import html
import json
import os
from pathlib import Path
import sys
import traceback
import webbrowser

import review

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "training/extended"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def finish(out, report):
    review.write(out/"status.json", report)
    links = [("secondary/WorldClim_model_rows.csv","WorldClim model table (CSV, 110,924 rows)"),
             ("comparison/WorldClim_columns.csv","Checks by species and predictor"),
             ("comparison/WorldClim_differences.csv","Rows with differences"),
             ("secondary/reconstruction.json","Reconstructed matrices"), ("comparison/WorldClim_comparison.json","WorldClim input checks"), ("status.json","Run status"), ("execution.log","Execution log"),
             ("world/comparison.csv","Fourteen model comparisons"),
             ("training/summary.json","Paired test scores"),
             ("maps/MAP_REPORT.json","Figure S1"), ("secondary.json","Supplementary fits and map differences")]
    items = "".join(f'<li><a href="{path}">{label}</a></li>' for path,label in links if (out/path).exists())
    rows = "".join(f"<tr><td>{html.escape(line['stage'])}</td><td>{line['status']}</td></tr>" for line in report["steps"])
    result = report["status"]
    description = html.escape(report.get("error",""))
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <title>B-RF-LCF training check</title><style>body{{max-width:820px;margin:4% auto;font:16px/1.6 system-ui;color:#143e38;padding:12px}}
    td{{border-bottom:1px solid #ccd;padding:6px 16px}}a{{color:#006960}}table{{width:100%}}pre{{white-space:pre-wrap}}</style>
    <h1>B-RF-LCF training check &middot; {result}</h1>
    <p>{html.escape(report['scope'])}</p><p>Prepared observations, backgrounds, split assignments and settings are fixed.
    Survey and map models refit their random forest guidance and use fixed training-side scores for ensemble weights and cutoffs.
    This run does not repeat model selection or validate every primary fold.</p>
    <pre>{description}</pre><ul>{items}</ul><table>{rows}</table></html>"""
    (out/"index.html").write_text(doc, encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=review.DEFAULT)
    p.add_argument("--open", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-current", action="store_true", help="Skip environment creation and use installed training dependencies")
    p.add_argument("--all-secondary", action="store_true", help="Expand supplementary experiments to all registered cases. Primary fit remains one fold.")
    p.add_argument("--bio-dir", type=Path, help="WorldClim BIO 30s directory or official ZIP")
    p.add_argument("--prepare-only", action="store_true", help="Rebuild all inputs and validate spatial splits without a GPU")
    a = p.parse_args()
    if a.bio_dir:
        a.bio_dir = a.bio_dir.resolve()
        if not a.bio_dir.exists():
            p.error("The chosen WorldClim source does not exist.")
    if not __debug__ or sys.version_info[:2] != (3,11) or sys.maxsize < 2**32 or os.getenv("PYTHONOPTIMIZE"):
        p.error("Use 64-bit Python 3.11 with assertions enabled.")
    work = a.work.resolve()
    if work.is_relative_to(ROOT):
        p.error("Choose a work folder outside the repository.")
    out = work/"quick"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    log = out/"execution.log"
    sys.stdout.reconfigure(line_buffering=True)
    print("Results:",out)
    scope = "Primary fold 0 for Asplenium hookerianum with 10 models, four ablations and two climate products. "
    scope += ("All registered secondary cases." if a.all_secondary else
              "Six sensitivity settings, two survey resolutions, grouped forest calibration, land cover, interpretation and projections for selected species.")
    report = dict(started=now(), scope=scope, status="RUNNING", steps=[], manifest_sha256=review.digest(ROOT/"checksums.csv"))
    def step(title, function, *args):
        row = dict(stage=title, started=now(), status="RUNNING")
        report["steps"].append(row)
        finish(out,report)
        print("\n", title)
        try:
            value = function(*args)
            row.update(status="PASS", finished=now())
            return value
        except (Exception, KeyboardInterrupt):
            row.update(status="FAILED", finished=now())
            raise
    try:
        os.environ.update(BR_RUN=str(out/"secondary"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
        os.environ.pop("PYTHONPATH",None)
        if a.prepare_only:
            report["scope"] = "Input reconstruction and partition checks only. No models were fitted."
        a.mode = "inputs" if a.prepare_only else "rapid"
        import reproduce
        step("Repository checksums",reproduce.integrity)
        python = step("Python environment" if a.prepare_only else "Python environment and CUDA", review.setup, a, log, work)
        def run(title, *args):
            step(title, review.run, log, python, "-B", "-u", *args)
        bench = EXT/"bench.py"
        run("Check and extract input archives",bench,"unpack")
        from worldclim import obtain
        grids = step("WorldClim source grids", obtain, work/"WorldClim", a.bio_dir)
        inputs = out/"secondary"
        wc = inputs/"WorldClim_model_rows.csv"
        run("WorldClim point predictors","refit.py","--inputs-only","--all","--bio-dir",grids,"--out",inputs)
        run("Verify point predictors","compare_worldclim.py",wc,"--out",out/"comparison")
        report["climate_inputs"] = json.loads((out/"comparison/WorldClim_comparison.json").read_text(encoding="utf8"))
        run("Rebuild survey, sensitivity and projection inputs", EXT/"reconstruct_review.py",inputs,grids)
        run("Spatial partitions and climate matrices", EXT/"preflight.py")
        if a.prepare_only:
            report.update(status="PASS", finished=now())
            finish(out,report)
            print("Input validation passed.",out/"index.html")
            if a.open:
                webbrowser.open((out/"index.html").as_uri())
            return 0
        run("Verify training imports","-c","import shap,torch,rasterio,elapid,optuna,xgboost; print('SHAP',shap.__version__,'GPU',torch.cuda.get_device_name())")
        run("WorldClim models and ablations","training/rebuild.py","--bio-dir",wc,"--out",out/"world")
        run("CHELSA pair","refit.py","--out",out/"paired")
        run("Paired comparison","training/collect.py","--source",out,"--out",out/"training")
        run("WorldClim pair","refit.py","--bio-dir",wc,"--out",out/"paired")
        run("Figure S1 projection","training/project.py","--bio-dir",wc,"--fits",out/"paired","--out",out/"maps")
        for stage, title in [
            ("sensitivity","Spatial blocks, background ratios and seeds"),
            ("external3","Three-predictor surveys at 200 and 250 m"),
            ("forest","Survey fitting and nested calibration"),
            ("production","Land cover and full-sample fits"),
            ("illustration","Permutation, responses, SHAP and eight map bands"),
            ("audit","Supplementary comparisons against archived outputs")]:
            run(title,bench,stage,*(["--all"] if a.all_secondary else []))
        with (out/"world/comparison.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==14 and all(r["passed"]=="True" for r in rows)
        report["primary_max_score_error"]=max(float(r["test_error"]) for r in rows)
        extra=json.loads((out/"secondary.json").read_text())
        report["supplementary_max_error"]=max(r["max_abs_error"] for r in extra["comparisons"])
        report["paired_map_errors"]=json.loads((out/"maps/MAP_REPORT.json").read_text())["max_abs_band_errors"]
        report["status"]="PASS"
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status="FAILED",error=str(exc))
        traceback.print_exc()
        with log.open("a",encoding="utf8") as f:
            traceback.print_exc(file=f)
    report["finished"]=now()
    finish(out, report)
    print(report["status"],out/"index.html")
    if a.open:
        webbrowser.open((out/"index.html").as_uri())
    return int(report["status"]!="PASS")


if __name__ == "__main__":
    raise SystemExit(main())
