"""Unified, working-directory-independent numerical reproduction entry point."""
from pathlib import Path
import argparse,csv,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=['all','verify','tables','figures','integrity']);p.add_argument('--output',type=Path,default=ROOT/'reproduction_output');a=p.parse_args()
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True);logs=a.output/'logs';logs.mkdir(exist_ok=True)
    if a.task=='integrity':
        with (ROOT/'SHA256SUMS.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
        for row in rows:
            target=(ROOT/row['File']).resolve()
            if not target.is_relative_to(ROOT):raise ValueError('Unsafe manifest path')
            if digest(target)!=row['SHA256']:raise ValueError('Checksum mismatch: '+row['File'])
        print('PASS integrity',len(rows));return
    stages=['verify','tables','figures']if a.task=='all'else[a.task];times=[]
    for stage in stages:
        script={'verify':'verify_all.py','tables':'render_tables.py','figures':'render_figures.py'}[stage];cmd=[sys.executable,str(ROOT/'reproduce'/script)]
        if stage=='verify':cmd+=['--output',str(a.output)]
        env=os.environ.copy();env['BRFLCF_OUTPUT']=str(a.output);started=time.perf_counter()
        with (logs/(stage+'.log')).open('w',encoding='utf8')as f:r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        print(stage,'PASS'if r.returncode==0 else 'FAILED',round(time.perf_counter()-started,2),'s',flush=True)
        if r.returncode:raise RuntimeError('See '+str(logs/(stage+'.log')))
        times.append(dict(stage=stage,seconds=time.perf_counter()-started))
    if a.task=='all':
        import pandas as pd
        from PIL import Image,ImageChops
        tables=[];figures=[]
        supplementary=a.output/'supplementary_tables';supplementary.mkdir(exist_ok=True)
        index=pd.read_csv(ROOT/'tables/TABLE_INDEX.csv')
        for row in index.itertuples():
            expected=pd.read_csv(ROOT/'tables'/row.File)
            if row.Table=='S5':
                expected=expected.drop(columns=['PR_AUC','ROC_AUC','TSS','F1','Brier_Score','Log_Loss']).merge(pd.read_csv(a.output/'main_prediction_metrics.csv'),on=['Species','Fold','Model'],validate='one_to_one')
                computed=expected
            else:computed=pd.read_csv(a.output/(row.Table+'.csv'))
            computed[expected.columns].to_csv(supplementary/row.File,index=False)
        for f in sorted((a.output/'tables').glob('Manuscript_*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(ROOT/'tables'/f.name),check_exact=False,atol=1e-12,rtol=0);tables.append(f.name)
        for f in sorted((a.output/'figures').glob('*.png')):
            with Image.open(f)as x,Image.open(ROOT/'figures'/f.name)as y:
                if x.size!=y.size:raise AssertionError((f.name,'Different dimensions'))
                figures.append(dict(file=f.name,pixels=list(x.size),dpi=list(x.info.get('dpi',[])),pixels_identical=ImageChops.difference(x.convert('RGB'),y.convert('RGB')).getbbox()is None))
        if len(tables)!=13 or len(figures)!=13:raise AssertionError('Expected13 manuscript tables and13 figures')
        report=dict(status='PASS',numerical_verification=json.loads((a.output/'VERIFICATION_REPORT.json').read_text())['status'],manuscript_tables=tables,figures=figures,stages=times,scope='Recompute statistics from archived predictions, regenerate manuscript table CSVs and redraw numerical figures. Visio architecture restored from its canonical source. This is separate from full neural and baseline retraining; execution times are archived measurements, not identical fresh runtime promises.')
        (a.output/'FULL_REPRODUCTION_REPORT.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print('ALL RESULT REPRODUCTION STAGES PASS; see FULL_REPRODUCTION_REPORT.json',flush=True)
if __name__=='__main__':main()
