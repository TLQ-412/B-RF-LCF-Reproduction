# Data S1 | Herbarium records, climate predictors and spatial validation

Start with the [reviewer workflow](../README.md#start-here). The WorldClim option downloads the provider files, reconstructs 110,924 model rows and compares the reconstructed rows, columns and species matrices with the study checksums. The report links to the two input tables, the [WorldClim comparison](worldclim_reference/README.md) and the example RF fits.

## From one specimen to its predictions

Each row of [Table S19](example_fold/point_to_prediction.csv) contains the coordinates, label, 19 CHELSA variables and four held-out scores for one observation. The first record is a specimen of *Asplenium hookerianum* in outer fold 0.

| Field | Value |
|---|---|
| Species and fold | Asplenium hookerianum, outer fold 0 |
| Stable_Sample_ID | e32a2a246ff7b3bc40536929 |
| Longitude and latitude | 176.008082, −39.898948 |
| CHELSA Bio1 and Bio12 | 7.95 °C and 1,575.2 mm per year |
| CHELSA fusion and RF | 0.05027 and 0.04600 |
| WorldClim fusion and RF | 0.15139 and 0.21200 |

The [sample assignments](example_fold/sample_roles_and_coordinates.csv) identify the 1,556 training rows and 479 test rows for this fold. The two model scores for each climate product refer to the same test record.

## Linking records across all species

1. [Herbarium records](occurrences_named.csv) and [candidate background points](background_points.csv) contain 10,084 and 10,000 records, respectively. Of the candidate points, 8,955 occur in the model sample. Reuse across species accounts for 100,840 background rows.
2. Join [model samples](model_samples.csv) to [CHELSA predictors](CHELSA_predictors_at_points.csv) by **occurrenceID**. Sort each species by **Input_row** to restore its model input order.
3. Join [predictions](paired_outer_predictions.csv) by **Species**, **Stable_Sample_ID** and **Outer_Fold**. The resulting table has 110,924 rows. The [review workflow](../README.md) writes it to **results/CHELSA_model_rows.csv** under the run report. Standalone runs of reproduce.py use **outputs/CHELSA_model_rows.csv**.

See the [field guide](FIELD_GUIDE.md) for units, missing values and QGIS settings. The [layer register](predictor_sources.csv), [CHELSA raster windows](CHELSA_NZ_rasters/), [Figure S1 data](maps/), [spatial metadata](metadata_iso19139.xml) and [XML validation report](metadata_validation.json) document the grids. The [source register](sources/DATA_SOURCES.csv) and [license guide](../LICENSES.md) give terms for each component.

## Check the paired results

Run the following commands from **Data_S1** in a Python 3.11 environment. They use the supplied predictions and CHELSA point values.

    python -m pip install -r code/requirements_check.txt
    python code/verify_worked_fold.py
    python code/verify_tables.py --output ../checks
    python code/join_inputs.py ../checks/CHELSA_model_rows.csv

The first check compares the 479 archived and refitted test scores and their average precision (AP) and area under the receiver operating characteristic curve (ROC-AUC). Maximum absolute errors in our run were 5.55e-17. The second reconstructs the CHELSA matrices from the point CSV and verifies all 49 SHA-256 digests. It then recalculates the results from the paired predictions with an absolute tolerance of 1e-12.

| Output in checks | Table | Expected size |
|---|---|---|
| fold_metrics.csv | S23 | 980 rows, with 245 folds × 2 products × 2 models |
| species_paired_results.csv | S22 | 49 rows, one per species |
| paired_effects.csv | S21 | 6 rows, three contrasts per metric |

Each test fold contributes one fifth of the species mean. The paired bootstrap draws the same 49 species indices for every product and model in each of 5,000 replicates (NumPy default_rng, seed 142). The mean AP gains are 0.01312512 for WorldClim and 0.01672916 for CHELSA. The difference is 0.00360403 and the paired 95% interval spans −0.00114654 to 0.00773435.

## WorldClim inputs for one species

[Download WorldClim BIO1–BIO19 (ZIP, 10.4 GB)](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip) · [WorldClim 2.1 data page](https://www.worldclim.org/data/worldclim21.html) · [Terms of use](https://www.worldclim.org/about.html)

Use the 1970–2000 bioclimatic variables at 30 arc-seconds. Run this command from the **repository root** using the environment in the [README](../README.md). The example assumes the 19 extracted GeoTIFFs are in a directory named **bio** next to the repository.

    python Data_S1/code/verify_worked_fold.py --worldclim-dir ../bio --output ../checks/WorldClim_example.csv

The script checks the 2,035 × 19 matrix against the [reference digest](example_fold/WORLDCLIM_EXPECTED.json) before writing the CSV. Join the output to [sample roles and coordinates](example_fold/sample_roles_and_coordinates.csv) by **Stable_Sample_ID**. For all species, use the [input checks](../README.md#check-the-input-matrices).

## Species names and identifiers

The [species list](species_manifest.csv) records the original taxonomic assignments. The ITIS search covered 986 names, including the 49 modelling names, synonyms and earlier combinations. Nine names matched directly and two through synonyms. Six candidate matches were excluded. No species-level match was verified for the remaining 32 names. The [crosswalk](sources/S20_ITIS_TSN_crosscheck.csv) retains the original identifiers where a Taxonomic Serial Number could not be assigned.

[Exact-name results](sources/ITIS_exact_20261125.csv) · [Follow-up queries](sources/itis_followup_search.json) · [Evidence for each decision](sources/ITIS_evidence.json)

To repeat the queries from **Data_S1**, use a fresh output directory. The live service may return different candidates.

    python code/query_itis_names.py ../itis_new


## All 49 species

Use [Review_WorldClim.cmd](../Review_WorldClim.cmd) or `python review.py inputs --open` from the package root. The [complete instructions](../README.md) cover installation, optional local rasters and the GPU training modes. The Windows launcher opens the report in the default browser.

For an independent input check with an existing Python 3.11 environment, install [the CPU requirements](../requirements.txt). Run these commands from the package root. Replace ../bio with the directory holding the official grids. Omitting --bio-dir retrieves them from WorldClim.

    python Data_S1/code/climate.py inputs --work ../climate_check --bio-dir ../bio
    python Data_S1/code/join_inputs.py ../climate_check/second_export.csv --worldclim ../climate_check/WorldClim_at_points.csv

The first command creates the point table and both 39-column model tables, verifies the 98 predictor matrices, checks the folds and recalculates S21–S23. The second exports the same WorldClim model table from the point file. All local input files stay outside the package. Field definitions are in [FIELD_GUIDE.md](FIELD_GUIDE.md).

## Study records

The [protocol](paired_results/EXPERIMENT_PROTOCOL.md) describes the original experiment and its local working files. The [reconstruction workflow](../README.md#reconstruct-and-compare-worldclim-inputs) extracts the predictors at the study coordinates and compares them with the original checksums. The [manifest](../checksums.csv) covers every distributed file except the manifest itself.
