# Comparing reconstructed WorldClim inputs

Start with the [recommended reconstruction](../../README.md#start-here). The workflow downloads WorldClim 2.1 BIO1–BIO19 for 1970–2000 at 30 arc-seconds directly from the provider. It extracts the values at the study coordinates, checks the 49 species matrices and writes **matrices/WorldClim_model_rows.csv** locally. Review the [WorldClim terms](https://www.worldclim.org/about.html) before reuse. This package retains the gridded values at source and supplies reference hashes for all study rows and columns.

## Compare with the processed study table

The [point table](points.csv) identifies 19,039 occurrence and background records, their WGS84 coordinates, how many model rows refer to each record and the SHA-256 digest of its 19 climate values. Join by **occurrenceID**. Each row of the [column table](variables.csv) gives the digest of one variable across all rows for a species. Both tables were computed from the processed study CSV after checking the [original matrix digests](../example_fold/worldclim_input_matches.csv). They contain no climate values.

All WorldClim modes check both sets of reference hashes automatically. Predictor extraction and model fitting use the provider grids. For a complete match, the report shows **110,924 of 110,924 rows** and **931 of 931 species–variable columns**. In the comparison folder, **WorldClim_columns.csv** places both column digests side by side. **WorldClim_differences.csv** lists affected sample IDs and coordinates. A header alone indicates no row differences. Errors during grid or matrix validation stop the workflow before this step and appear in **execution.log**.

## Use another comparison table

For an additional value-by-value comparison, specify a study-format table from another run. Keep the alternative table outside the repository.

    python review.py inputs --reference-csv "../previous/WorldClim_model_rows.csv" --open

To check two existing tables without downloading the grids or retraining, use the Python environment with the [analysis dependencies](../../requirements.txt) and a new output folder.

    python compare_worldclim.py "../current/WorldClim_model_rows.csv" --reference-csv "../previous/WorldClim_model_rows.csv" --out "../comparison"

The program matches rows by **Species** and **Stable_Sample_ID**. It checks all other sample fields, coordinates, labels and prediction scores against the study records. It rejects duplicate or missing keys. For two CSVs, the report includes the number of different predictor entries, their maximum absolute difference and the variable names for each affected row.

## Numerical convention

The 19 columns run from **bio1.tif** to **bio19.tif** in numerical order. Hashes use the contiguous little-endian float32 bytes supplied to the models. A point digest covers one vector of 19 values. A column digest covers all values for one species in ascending **Input_row** order. The direct comparison checks the same float32 representations across 2,107,556 entries. Row order and line endings in the CSV can differ. Preserve the original precision when opening files in a spreadsheet.
