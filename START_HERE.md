# Data S1 · B-RF-LCF

Extract the complete package before use. Leave the ZIP parts inside **inputs** intact. No account is required after extraction. Use 64-bit Python 3.11.

For a CPU check of all 245 folds using archived scores, run `python training/collect.py --preflight` from this directory after installing `requirements.txt`. This command needs no climate download. It tests summary calculations without fitting models.

For a representative training check on a CUDA GPU, double-click **Quick_Review.cmd** or run `python rapid.py --open`. The first launch installs the dependencies and rebuilds WorldClim inputs from provider grids. For the scope and optional CPU input checks, see the [training guide](training/extended/README.md). The report links to the reconstructed 39-column CSV and the input checks.

1. Open [one specimen and its predictions](Data_S1/example_fold/point_to_prediction.csv) or inspect the [sample table](Data_S1/model_samples.csv) and [field definitions](Data_S1/FIELD_GUIDE.md).
2. Double-click **Review.cmd** for the CPU check. It reconstructs the CHELSA matrices, fits the example random forest and verifies the results calculated from archived predictions.
3. To inspect both complete input tables, double-click **Review_WorldClim.cmd**. The first run retrieves 10.4 GB directly from WorldClim. Allow at least 26 GB free. The [data terms](LICENSES.md) describe reuse conditions.
4. Open the local report to follow each sample from its coordinates to its predictors and scores. [Instructions](README.md) cover reusing downloaded rasters, GPU training, output locations and numerical checks.

[Supplementary table index](tables/TABLE_INDEX.csv) · [Climate input checks](Data_S1/START_HERE.md#all-49-species) · [Metadata](Data_S1/metadata_iso19139.xml) · [Software](Data_S1/software_inventory.csv)
