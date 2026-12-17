# Training and numerical checks

The [quick training workflow](extended/README.md) rebuilds WorldClim predictors from the original grids. Run `python rapid.py --open` from the repository root for one representative case of each analysis. The original review.py commands below use provider grids for the WorldClim fits.


The [reviewer workflow](../README.md#start-here) starts from the fixed model sample and spatial folds. It uses the hyperparameters selected in the study. It does not repeat the specimen selection, background draw or hyperparameter search.

## Grid indexing

The 19,039 distinct occurrence and background identifiers contribute 110,924 species–sample rows. The WorldClim extraction uses the original 30 arc-second study grid to locate each cell. The corresponding global cell lies 14,307 rows south and 140 columns east of the study grid origin. At three points for *Kunzea ericoides*, the floating-point inverse of the global transform alone selects the adjacent row on a cell boundary. [The extractor](../Data_S1/code/archive_entry_points/reconstruct_climate.py) uses the study transform for every point, then adds the integer offsets. There is no resampling. SHA-256 checks cover the ordered float32 matrices of each species.

## Fitting

- [Fold indices](folds/) refer to rows sorted by Input_row within species. The inner partitions supply out-of-fold scores for training, threshold selection and ensemble weighting.
- [Selected parameters](parameters.csv) record the four tuned baselines for each of 245 folds. The [additional RF splits](rf_subsplits.zip) contain integer indices and seeds for the two inner training sets per fold. These are the original training settings and partitions for the fixed sample.
- [CPU example](check_rf.py) fits a 500-tree balanced random forest on 1,556 training rows and compares predictions for 479 held-out rows.
- [WorldClim models](rebuild.py) fit RF, GAM, Lasso, MaxEnt, XGBoost, BRT, L-Conformer and B-RF-LCF, construct Equal3 and Weighted3, and evaluate NoL1, NoConv, NoTransformer and BCE. The [MaxEnt compatibility functions](maxent_compatibility.py) handle tied hinge knots. Neural fits use three initializations per phase.
- [Paired models](../refit.py) use the same held-out samples for each climate product. [Projection](project.py) uses the grid and valid-cell mask of the published Figure S1. The refitted models predict all 416,993 cells. The program checks the two score bands and their difference against the supplied GeoTIFF.

## Numerical precision

XGBoost produces single-precision scores. The log-loss calculation uses float32 inputs for this model, including scores read back from CSV or a cache. This preserves the original clipping and logarithm precision in both the test-fold results and the paired bootstrap intervals. Other models retain their original precision. Run `python training/collect.py --preflight` from the package root to check this arithmetic across all folds with archived scores and thresholds.

## Reading a run

The report folder contains the tables and plots from archived data under **results**. The **example** directory contains CPU RF predictions and absolute differences. The **training** directory contains projection checks for GPU runs and, for case and full, the paired refits and the WorldClim comparison. The training cache path is in **report.json**. In that cache, **test.parquet** contains outer test scores and **oof.parquet** contains training predictions from the inner splits.

The WorldClim comparison checks test scores, thresholds, performance metrics and available training predictions. Absolute limits are 1e-7 for classical fits and 1e-8 for neural and ensemble scores. Map bands use 1e-7. The [full aggregation](collect.py) also checks new S1, S4–S5 and S7 estimates within 1e-7 and S2, S6 and S21–S23 within 1e-12. A small change in rank can affect a summary statistic. Inspect the individual comparison records if hardware or numerical libraries produce different values.
