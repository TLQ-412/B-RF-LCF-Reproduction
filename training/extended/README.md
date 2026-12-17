# Training the secondary models

From the repository root run `python rapid.py --open`. The Windows launcher is `Quick_Review.cmd`. The first run installs packages from PyPI and the PyTorch wheel index. The optional `--use-current` flag skips package installation. Use Python 3.11, the root requirements, PyTorch 2.7.1 with CUDA 11.8, elapid 1.0.3, Optuna 4.9.0, XGBoost 3.2.0, SHAP 0.51.0, Numba 0.65.1 and llvmlite 0.47.0. The review workflow obtains WorldClim 2.1 from the provider or a local copy, reconstructs the inputs and retains the original epochs, inner splits and neural initializations. On CPU use `python review.py` to inspect archived results.

## What runs

| Component | Representative training and comparison |
| --- | --- |
| WorldClim and CHELSA | Asplenium hookerianum, outer fold 0. Fit the 10 main methods including ensembles, four component variants and the paired RF and B-RF-LCF models. Compare held-out scores, thresholds, metrics and Figure S1 on 416,993 cells. |
| Spatial sensitivity | Aciphylla aurea, fold 0 at 50 and 150 km, background ratios 5 and 20, seeds 242 and 342. Compare inner predictions, test predictions, thresholds and metrics to the sources of Table S18. |
| Independent survey | Coprosma dumosa at 200 and 250 m. Refit the five reference methods and the three-variable fusion model. Compare scores and metrics underlying S8–S10. The 1,741 survey observations have environmental groups because their original coordinates were withheld. |
| Forest validation | Pterophylla racemosa with Root and Bark survey buffers. Refit the species model and run grouped calibration for the five eligible conditions, including nested selection. Root 10 km has 6 positives and 8 negatives and yields raw metrics only. Check scores from S12–S14. |
| Land cover | Podocarpus laetus and Pilosella officinarum. Refit species models and compare survey scores and context labels used for S15–S16. |
| Interpretation | Full-sample Asplenium hookerianum. Recompute 19 permutation summaries, 950 response points, KernelSHAP and eight map bands. |

Run `python rapid.py --all-secondary` to expand the supplementary schedule to 1,458 sensitivity folds, 18 three-variable tasks, 11 production fits and all registered forest cases, including 25 eligible nested calibrations. This option is computationally intensive. It retains the single primary fold. Use `python review.py full` separately for all 245 primary folds with provider grids and the main analysis settings. Neither workflow repeats taxonomic searches, background design or hyperparameter searches.

## Reading results

A fresh time-stamped folder under `B-RF-LCF-runs/quick` contains index.html, status.json, execution.log, world/comparison.csv, training/summary.json, maps/MAP_REPORT.json and secondary.json. The last file gives the number of matched files, errors by output and tolerances. The supplementary checks use 1e-8 for predictions, thresholds and tabular metrics, and 1e-7 for map and SHAP values. A changed identifier, missing output or excessive error stops the run. GPU and library differences can affect scores. A failed comparison is reported without increasing the tolerance. Repeating the command creates a new run. To reproduce full paper summaries from archived outputs, use `python review.py` separately.

## Input provenance and file layout

The [source register](../../Data_S1/sources/DATA_SOURCES.csv) and [terms](../../LICENSES.md) apply. The two ZIP files contain study-specific Parquet tables and NumPy arrays. [inventory.csv](inventory.csv) lists paths, byte counts and SHA-256 digests. [cases.json](cases.json) lists species, conditions, eligibility and split paths. Inspect a table with pandas.read_parquet or a partition with numpy.load(..., allow_pickle=False) after extraction.

* **sensitivity.zip** contains the ordered CHR and background rows with stable IDs, WGS84 longitude and latitude, label (1 for a record and 0 for background) and the WorldClim grid addresses. Each split stores zero-based outer indices, spatial groups, and training-relative inner indices. The code verifies spatial disjointness before fitting.
* **survey.zip** contains CHR and background matrices augmented with NZEnvDS predictors, the nine-species survey response subset, identifiers and name mapping. Model inputs are precip_driestQtr, solRad_winter and temp_minColdMonth. External observations are used for evaluation and survey-side calibration. Forest and land-cover tables retain pseudonymous plot keys, response labels, eligibility, climate grid addresses, LCDB context or group assignments as applicable. The point joins use preassigned classes. Pseudonyms replace site names and identifiers. Group100 codes identify shared 100 km blocks. The nested partition files align survey rows by Plot_ID.
* **weights/** inside survey.zip contains training-side out-of-fold scores for the full-sample fits. RF guidance is refitted across all five folds and checked. The fixed non-RF scores determine ensemble weights and decision thresholds. No fitted network or tree is supplied. The Map parameters file holds the selected settings for four classical baselines.
* **projection.parquet** is generated locally from provider grids. It contains the 19 climate variables for 416,993 cell centres. The main table is generated locally as secondary/WorldClim_model_rows.csv. Its score columns are excluded from training. CHELSA uses the supplied regional rasters.

## WorldClim reconstruction for review

Run `python rapid.py --prepare-only` to check the study inputs without fitting models. To reuse a local copy, append `--bio-dir "PATH_TO_BIO"` to either command. The directory must contain the official 30 arc-second BIO1 to BIO19 files. The provider ZIP is also supported. The default first download is 10.4 GB. Allow 26 GB for climate data plus space for the Python environment and outputs.

The survey and sensitivity tables store WC_grid_row and WC_grid_col, zero-based indices on the 21,600 by 43,200 global WorldClim 2.1 grid. Longitude is −180 + (column + 0.5)/120 and latitude is 90 − (row + 0.5)/120. Cell centres identify climate samples and do not represent precise plot locations. The four forest rows marked Climate_Valid = false remain missing. The external three-variable benchmark uses its published environmental variables and has no WorldClim dependency.

[reconstruct_review.py](reconstruct_review.py) reads the grid cells and checks the 297 reconstructed feature matrices and the map matrix against SHA-256 digests of their ordered float32 values. The 49 main matrices are verified independently. An input mismatch stops the run. Locally generated WorldClim files remain subject to provider terms.
