from pathlib import Path
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / '48_Fixed_seed_ensemble_W50'))
import exp48_common as prior
np, pd = prior.np, prior.pd
old, digest, atomic_json = prior.old, prior.digest, prior.atomic_json
PRIMARY, EXTRA = prior.PRIMARY, prior.EXTRA
VARIANTS, BASELINES = prior.VARIANTS, prior.COMPARATORS
REFERENCE = 'Arithmetic W50 reference'
OPS = {'Geometric_r0': 0., 'SquareRoot_r05': .5}
EPSILON = 1e-7
def model_name(op, variant='Full'):
    return op + ' | ' + variant
MODELS = BASELINES + [REFERENCE] + [model_name(op, v) for op in OPS for v in ['Full'] + VARIANTS + ['Matched Equal3']]
class Paused(Exception):
    pass
def pause_check():
    if (HERE / 'PAUSE.flag').exists():
        raise Paused('Completed folds retained; resume_detached.ps1 resumes missing folds')
def complete(folder):
    return prior.complete(folder)
def folder_for(species, fold):
    return HERE / '01_cases' / species.replace(' ', '_') / f'fold{fold:02d}'
def source_folder(species, fold):
    return ROOT / '48_Fixed_seed_ensemble_W50/01_cases' / species.replace(' ', '_') / f'fold{fold:02d}'
def protocol():
    p = json.loads((HERE / 'PROTOCOL.json').read_text(encoding='utf-8'))
    for n, h in p['code_sha256'].items():
        assert digest(HERE / n) == h, n
    for n, h in p['dependency_sha256'].items():
        assert digest(ROOT / n) == h, n
    assert digest(HERE / '00_inputs/case_manifest.csv') == p['case_manifest_sha256']
    return p
def verify_case(species, fold):
    m = pd.read_csv(HERE / '00_inputs/case_manifest.csv')
    row = m[m.Species.eq(species) & m.Fold.eq(fold)].iloc[0]
    for n, h in json.loads(row.Sources_JSON).items():
        assert digest(ROOT / n) == h, n
def generalized_pool(probabilities, order):
    """Equal expert weights; normalize BOTH binary class masses, never only p(y=1)."""
    x = np.asarray(probabilities, dtype=float)
    assert x.ndim == 2 and x.shape[0] >= 2 and np.isfinite(x).all()
    assert x.min() >= -1e-12 and x.max() <= 1 + 1e-12
    if order == 1:
        return np.clip(x, 0, 1).mean(axis=0)
    x = np.clip(x, EPSILON, 1 - EPSILON)
    if order == 0:
        log_odds = (np.log(x) - np.log1p(-x)).mean(axis=0)
        return 1 / (1 + np.exp(-log_odds))
    assert order == .5
    positive = np.sqrt(x).mean(axis=0) ** 2
    negative = np.sqrt(1 - x).mean(axis=0) ** 2
    return positive / (positive + negative)
def read_sources(species, fold):
    folder = source_folder(species, fold)
    assert complete(folder)
    output, audit = [], []
    for filename in ['training_oof.parquet', 'predictions.parquet']:
        raw = pd.read_parquet(folder / filename)
        assert not raw.Stable_Sample_ID.duplicated().any()
        assert raw.Observed.isin([0, 1]).all()
        meta = raw[['Stable_Sample_ID', 'Observed'] + (['Inner_Fold'] if 'Inner_Fold' in raw else [])].copy()
        b = {k: prior.probability(raw[k]) for k in BASELINES}
        b['NN'] = b['L-Conformer SeedMean']
        b[REFERENCE] = prior.probability(raw[prior.MAIN])
        assert np.allclose(.5 * (b['RF'] + b['NN']), b[REFERENCE], atol=1e-14, rtol=0)
        for v in VARIANTS:
            b[v] = prior.probability(2 * raw[v].to_numpy() - b['RF'])
            assert np.allclose(.5 * (b['RF'] + b[v]), raw[v], atol=1e-14, rtol=0)
        output.append((meta, b))
        audit.append(dict(Source=filename, N=len(meta), Members_Already_Mapped_Then_Mean=3,
                          Recovered_Mapped_NN=True, No_Remap=True, Arithmetic_Reproduced=True))
    assert not set(output[0][0].Stable_Sample_ID) & set(output[1][0].Stable_Sample_ID)
    return output[0], output[1], audit
def build_probabilities(branches):
    # No labels, fitting, weights search, species choice or test-data normalization.
    out = {k: branches[k] for k in BASELINES + [REFERENCE]}
    for op, order in OPS.items():
        for variant in ['Full'] + VARIANTS:
            nn = branches['NN'] if variant == 'Full' else branches[variant]
            out[model_name(op, variant)] = generalized_pool([branches['RF'], nn], order)
        out[model_name(op, 'Matched Equal3')] = generalized_pool([branches['RF'], branches['NN'], branches['GAM']], order)
    assert set(out) == set(MODELS)
    return out
