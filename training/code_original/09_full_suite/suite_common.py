from pathlib import Path
import hashlib
import json
import os
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
MAIN = ROOT / '06_paper_rerun'
sys.path.insert(0, str(ROOT / '03_code/model_snapshot'))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
CONFIG = json.loads((ROOT/'ACTIVE_DATASET.json').read_text(encoding='utf-8'))
SPECIES = CONFIG['species']
SCENARIOS = {
    'block_50km': dict(block=50, thin=1, ratio=10, seed=142, origin='R1'),
    'block_150km': dict(block=150, thin=1, ratio=10, seed=142, origin='R1'),
    'background_ratio_5': dict(block=100, thin=1, ratio=5, seed=142, origin='R1'),
    'background_ratio_20': dict(block=100, thin=1, ratio=20, seed=142, origin='R1'),
    'seed_242': dict(block=100, thin=1, ratio=10, seed=242, origin='R1'),
    'seed_342': dict(block=100, thin=1, ratio=10, seed=342, origin='R1'),
    'thin_2km': dict(block=100, thin=2, ratio=10, seed=142, origin='NEW'),
    'thin_5km': dict(block=100, thin=5, ratio=10, seed=142, origin='NEW'),
}
ABLATIONS = ['No L1 selection','No local convolution','No Transformer','Weighted BCE gamma0']

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024*1024): h.update(block)
    return h.hexdigest()

def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

def core_fold_paths(species, fold):
    folder = MAIN/('01_main_six_models' if SPECIES.index(species)<25 else '01_main_six_models_part2')
    stem = f'{species}_r00_f{fold:02d}'
    return folder, stem

def load_master():
    import pandas as pd
    from brflcf.comparative_experiments import ensure_sample_identity
    return ensure_sample_identity(pd.read_parquet(ROOT/CONFIG['cache_path']))

def dataset(master, species, scenario=None):
    from brflcf import experiment as ex
    s = scenario or dict(ratio=10,thin=1,seed=142)
    return ex.prepare_species_dataset(master,species,s['ratio'],s['thin']*1000,s['seed'])
