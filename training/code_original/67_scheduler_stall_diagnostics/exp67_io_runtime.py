"""Bounded retries for denied file opens/atomic replaces; no training changes."""
from pathlib import Path
import builtins,io,os,time,json,traceback,functools
HERE=Path(__file__).resolve().parent
BASE_OPEN=builtins.open
BASE_IO_OPEN=io.open
BASE_REPLACE=os.replace
INSTALLED=False

def denied(exc):return isinstance(exc,PermissionError) and (getattr(exc,'winerror',None) in [5,32,33] or exc.errno==13)
def event(kind,operation,args,attempt,exc):
    try:
        record=dict(at=time.time(),pid=os.getpid(),event=kind,operation=operation,paths=[str(v) for v in args[:2]],attempt=attempt,error=str(exc))
        if kind=='IO_FAILURE':record['stack']=''.join(traceback.format_stack(limit=12))
        with BASE_OPEN(HERE/f'io_events_{os.getpid()}.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    except OSError:pass  # Preserve the original error if even diagnostics cannot be written.

def retry(fn,args,kwargs,operation,timeout=2.):
    start=time.monotonic();attempt=0
    while True:
        try:return fn(*args,**kwargs)
        except PermissionError as exc:
            if not denied(exc):raise
            attempt+=1
            if time.monotonic()-start>=timeout:
                event('IO_FAILURE',operation,args,attempt,exc)
                exc.add_note(f'Bounded file retry exhausted: {operation} {args[:2]!r}')
                raise
            event('IO_RETRY',operation,args,attempt,exc);time.sleep(min(.1,.01*2**min(attempt,4)))

def install():
    global INSTALLED
    if INSTALLED:return
    def file_open(*args,**kwargs):return retry(BASE_OPEN,args,kwargs,'open')
    def io_open(*args,**kwargs):return retry(BASE_IO_OPEN,args,kwargs,'io.open')
    def replace(*args,**kwargs):return retry(BASE_REPLACE,args,kwargs,'os.replace')
    builtins.open=file_open;io.open=io_open;os.replace=replace;INSTALLED=True

def restore():
    global INSTALLED
    builtins.open=BASE_OPEN;io.open=BASE_IO_OPEN;os.replace=BASE_REPLACE;INSTALLED=False
