# B-RF-LCF | Spatial prediction for 49 New Zealand plant species

## [Windows · Download, verify and extract Data S1 in one click](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/Download_Data_S1.cmd)

Save [Download_Data_S1.cmd](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/Download_Data_S1.cmd) in a short, writable folder and double-click it. The script downloads the **298 MB** release, automatically retries interrupted transfers, verifies the ZIP, then extracts and checks all 625 files in `Data_S1_v1.0.2\B-RF-LCF` beside the script. Open `START_HERE.md` there.

**[Direct ZIP for all platforms](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/SData1_Review_Data_and_Code.zip)** · [View the Windows script](Download_Data_S1.cmd) · [Release notes](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/tag/v1.0.2)

[Supplementary Information (PDF)](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/08_Supplementary_Information.pdf) · [Tables S1–S23 (ZIP)](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/Supplementary_Tables_S1-S23.zip)

The downloader uses Windows PowerShell and the built-in `curl.exe`. It needs about 1 GB of free space. If the connection stays offline or you close the window, run the same script in the same folder to continue. Downloading Data S1 does not install software or run any models.

For the direct ZIP, extract it before use. Run `Review.cmd` for CPU checks or `Quick_Review.cmd` for representative GPU training on Windows. The WorldClim workflows download 10.4 GB of climate grids separately from the provider.

<details>
<summary>Verify the download or resume from a terminal</summary>

SHA-256 of `Download_Data_S1.cmd`

```text
ffe11a224767df3861eab486940f440a1b4a3c2b2c22851d422c2403ba75dc25
```

The file `SData1_Review_Data_and_Code.zip` contains 625 files (297,918,477 bytes). Its SHA-256 checksum is

```text
1ec6604ec1ae53e500335f2a176d1f9d631a2b9304ef2899b2dab20cd475b2b8
```

For a resumable download, open a terminal in a writable folder and run the command below. If it stops, run the same command again in the same folder. It continues from the bytes already saved by curl. Use a fresh folder if it contains a different file with the same name.

```powershell
curl.exe -fL -C - -o SData1_Review_Data_and_Code.zip "https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/download/v1.0.2/SData1_Review_Data_and_Code.zip"
```

On Linux or macOS, use `curl` in place of `curl.exe`. To check the completed file on Windows, run `Get-FileHash .\SData1_Review_Data_and_Code.zip -Algorithm SHA256` in PowerShell and compare the result with the value above.

**Code → Download ZIP** downloads the current branch. GitHub generates that ZIP separately, so its archive checksum differs. Each package includes a `checksums.csv` file for checking the extracted files.

</details>

We compared a random forest (RF) with a model that combines its predictions with those of a neural network (B-RF-LCF). Each model ranks herbarium records against sampled background locations in spatially held-out areas. Scores measure relative environmental suitability under this sampling design.

[Example predictions](Data_S1/example_fold/point_to_prediction.csv) · [Data guide](Data_S1/START_HERE.md) · [Supplementary tables](tables/TABLE_INDEX.csv) · [Licenses and attribution](LICENSES.md)

## Supplementary materials and study data

* [Supplementary Information (PDF)](supplementary/Supplementary_Information.pdf) includes the species register, metric definitions, Figure S1 and a worked example. Table S19 lists 19 CHELSA predictors and four scores for 479 held-out records. Page 5 explains how to link these records to the WorldClim predictors reconstructed locally.
* [Table index](tables/TABLE_INDEX.csv) · [Tables S1–S23 as individual CSV files](tables/) · [All 23 tables and the index (ZIP)](supplementary/Supplementary_Tables_S1-S23.zip)
* [Figure S1 (PDF)](Data_S1/maps/Figure_S1.pdf) · [Mapped predictions (GeoTIFF)](Data_S1/maps/paired_suitability_WGS84.tif)
* **Data S1** comprises the data, code and documentation in this repository. The [version 1.0.2 release](https://github.com/TLQ-412/B-RF-LCF-Reproduction/releases/tag/v1.0.2) preserves the study package.

The data needed to reproduce the analyses are available free of charge for academic use. This repository provides the study records, survey inputs, CHELSA values, spatial folds and predictions. The software retrieves WorldClim grids directly from the provider and creates the full input table on your computer. See [data use and attribution](LICENSES.md) before sharing or adapting the data.

## Quick training check for peer review

Extract the entire Data S1 package before running the checks. Leave the numbered archives inside `inputs/` intact. All commands below run from the folder containing `rapid.py`. The programs retrieve the climate grids from WorldClim and build the input tables on your computer. No login is needed to run the extracted files.

On Windows, extract the package to a short path and double-click **Quick_Review.cmd**. The equivalent command is `python rapid.py --open`. Use 64-bit Python 3.11 and an NVIDIA GPU compatible with CUDA 11.8. The first launch installs packages, acquires the WorldClim grids and verifies the reconstructed inputs. Use `--bio-dir "PATH_TO_BIO"` to reuse a local copy. The CPU command `python rapid.py --prepare-only` checks input reconstruction and all sensitivity partitions without neural training.

For the GPU workflow, allow 40 GB of free space for the download, grids, environment and outputs. On completion, open `../B-RF-LCF-runs/quick/<run>/index.html`. The first link opens **WorldClim_model_rows.csv**, the complete 39-column model table reconstructed locally. The comparison report checks the 19 predictors of each row at the precision used for fitting. The four archived score columns are included for comparison and are excluded from the training features.

The [training guide](training/extended/README.md) lists the representative species, six sensitivity settings, two external resolutions, grouped calibration, land cover and map checks. Each rapid.py invocation uses a new output directory. For full article summaries from archived predictions, run **Review.cmd**.

## Reconstruct and compare WorldClim inputs

To examine the inputs without training a neural network, choose **Review_WorldClim.cmd**. To check the 49 primary matrices, 297 additional matrices and 416,993 projection cells without fitting any model, run `python rapid.py --prepare-only`.

Use **Review_WorldClim.cmd** on Windows or run `python review.py inputs --open` with 64-bit Python 3.11. The first run downloads the official [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) ZIP (10.4 GB). Allow 26 GB of free space. The [provider's terms](https://www.worldclim.org/about.html) require prior permission for redistribution. The workflow rebuilds the inputs from the provider grids and checks them against the study matrices and the row and column checksums.

The [field definitions](Data_S1/FIELD_GUIDE.md) identify each of the 39 columns in the two model tables. The repository includes the point coordinates and reference checksums. It creates WorldClim predictor values locally.

1. Open **WorldClim inputs and scores** in the report to inspect the 110,924 reconstructed model rows, including coordinates, labels, BIO1–BIO19 and archived predictions.
2. Check **WorldClim comparison summary**. The workflow compares every reconstructed row with the [study point checksums](Data_S1/worldclim_reference/points.csv) and each species’ 19 input columns with the [study column checksums](Data_S1/worldclim_reference/variables.csv). These checksums come from the processed study table.
3. The 110,924 rows cover 2,107,556 climate entries. To compare two independently reconstructed files value by value, use the [comparison options](Data_S1/worldclim_reference/README.md).

## Start here

Extract the repository and leave the numbered ZIP files inside `inputs/` intact. Use **64-bit Python 3.11** with pip and venv. On Windows, double-click a launcher. For a smaller run that skips WorldClim, use **Review.cmd**. The first run installs packages in a separate environment.

| Windows | Terminal command | Scope |
| --- | --- | --- |
| **Quick_Review.cmd** | `python rapid.py` | NVIDIA GPU. Rebuild the inputs, fit representative cases and compare predictions, metrics and maps. |
| **Review.cmd** | `python review.py` | CPU. Verify the files and all 49 CHELSA input matrices, refit RF for one fold and reproduce the article tables and figures. |
| **Review_WorldClim.cmd** | `python review.py inputs` | CPU. Download WorldClim (10.4 GB), check all 98 matrices and refit RF on the same 479 held-out records for each product. |
| **Review_Models.cmd** | `python review.py case` | NVIDIA GPU. Include all 10 WorldClim models and 4 ablations, the paired CHELSA fits and a new projection for Figure S1 on the example fold. |

On Linux or macOS use `python3.11` for the CPU commands. Windows launchers open **index.html** when the run ends. Terminal users can add `--open`. This local report links to input rows, predictions, numerical checks, tables, figures and logs. **PASS** applies to the selected run. Both CPU runs train RF and calculate the article tables from archived predictions.

Each `review.py` report has a separate directory in `../B-RF-LCF-runs/reports/`. Use `--work "../runs"` to choose another location outside the repository. Choose a short, writable path on Windows. Allow several GB for the CPU run, at least 26 GB for the WorldClim run and additional space for GPU packages and checkpoints. Run one process per working directory. Repeat the same command after an interruption to reuse completed downloads and fits. Choose a new directory for an independent run.

## Training options

Run `python training/collect.py --preflight` in the CPU environment to test the summary calculations before fitting. This check reads the archived predictions and thresholds for 245 folds, verifies 3,430 model–fold results and checks Tables S1–S2, S4–S7 and S21–S23. It needs no GPU or climate download. The full workflow runs it automatically before training. A pass here establishes that the stored scores reproduce these summaries. Training and external analyses have the separate scopes below.

The GPU modes require a compatible NVIDIA driver. The installer requests PyTorch 2.7.1 from the CUDA 11.8 wheel index, elapid 1.0.3, Optuna 4.9.0 and XGBoost 3.2.0. Append `--use-current` to use a provisioned environment.

| Command | Scope of new fits |
| --- | --- |
| `python review.py example` | RF and B-RF-LCF for *Asplenium hookerianum*, fold 0, with both climate products |
| `python review.py case` | All 14 WorldClim comparisons and the paired CHELSA fits for this fold |
| `python review.py full` | The same comparisons across 49 species and five folds, with 110,924 paired rows and new summaries for S1, S2, S4–S7 and S21–S23 |

Each review.py GPU mode includes the input and article checks and projects the example models over the published Figure S1 footprint. The full run may take days. Test the example first. For the GPU workflow, allow 40 GB of free space for the download, grids, environment and outputs. On completion, open `../B-RF-LCF-runs/quick/<run>/index.html`. The first link opens **WorldClim_model_rows.csv**, the complete 39-column model table reconstructed locally. The comparison report checks the 19 predictors of each row at the precision used for fitting. The four archived score columns are included for comparison and are excluded from the training features.

The [training guide](training/README.md) explains the fixed sample, tuning decisions and tolerances. The review.py modes use archived predictions for external and sensitivity summaries. Use rapid.py for representative refits. The [input index](inputs/index.csv) identifies the reference records used in these analyses. All required study files accompany this workflow. The [software inventory](Data_S1/software_inventory.csv) lists package versions and licenses.

## WorldClim data


[Download WorldClim BIO1–BIO19 (ZIP, 10.4 GB)](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip) · [WorldClim 2.1 data page](https://www.worldclim.org/data/worldclim21.html) · [Terms of use](https://www.worldclim.org/about.html)

The main analysis uses **WorldClim 2.1, 1970–2000, BIO1–BIO19, 30 arc-seconds**. WorldClim modes retrieve the files from the provider, resume interrupted downloads and check each extracted GeoTIFF against the [study hashes](Data_S1/sources/WORLDCLIM_ALL19_COMPARISON.json). Review the provider’s terms before using these modes. Keep downloaded grids and reconstructed tables local unless you have permission to redistribute them.

To reuse a download, supply the official ZIP or a folder containing `wc2.1_30s_bio_1.tif` through `wc2.1_30s_bio_19.tif`. The matrix checks apply to both options.

    python review.py inputs --bio-dir "../wc2.1_30s_bio.zip"
    python review.py inputs --bio-dir "../bio"

The report links to `matrices/WorldClim_model_rows.csv` and `results/CHELSA_model_rows.csv`. Both have 39 fields. Each contains coordinates, identifiers, labels, spatial groups, inner and outer folds, 19 predictors and four archived scores. [Grid indexing](training/README.md#grid-indexing) documents points on cell boundaries.

Fick, S. E. & Hijmans, R. J. (2017). [WorldClim 2: new 1 km spatial resolution climate surfaces for global land areas](https://doi.org/10.1002/joc.5086). *International Journal of Climatology*, 37, 4302–4315.

## Individual commands for the tables and figures

Run the commands from the directory containing `reproduce.py`. Use Python 3.11 and allow several GB of working space. Leave the numbered ZIP files in `inputs/` intact.

**Windows PowerShell**

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe reproduce.py all

**Linux or macOS**

    python3.11 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python reproduce.py all

After installation, the analysis runs offline on the CPU. For a second run, specify an empty directory with `--out another_run`. The modes `check`, `climate` and `figures` run the file check, the paired climate analysis and the figure workflow separately.

A successful `reproduce.py all` run writes `PASS` to `outputs/RESULTS.json`. See `outputs/VERIFICATION_REPORT.json` for numerical checks and tolerances.

| Output under `outputs/` | Calculation |
| --- | --- |
| `tables/` | The program builds 11 manuscript tables from study settings and results and compares them with the [reference tables](expected/). |
| Tables S1–S18 in `supplementary_tables/` | The analysis checks fold metrics against the stored predictions before using archived full-precision summaries for downstream comparisons. |
| Tables S19–S20 | The program checks the 479 records in the example fold and the taxonomic crosswalk for 49 species. |
| Tables S21–S23 | The analysis computes paired effects, species summaries and fold metrics from 110,924 samples in 245 species–fold combinations. |
| `CHELSA_model_rows.csv` | The sample table links identifiers, coordinates, labels, 19 CHELSA values and four scores in the original within-species order. |
| `figures/` | The plotting scripts draw Figures 1, 2 and 4–11 from stored plot data, copy the architecture diagram for Figure 3 and draw Figure S1 from the supplied raster. |

## Check the input matrices

In the following commands, `python` denotes the interpreter from the environment above (`.\.venv\Scripts\python.exe` in Windows PowerShell or `.venv/bin/python` on Linux and macOS). Replace `../bio` with the path to the extracted WorldClim files if needed.

    python refit.py --inputs-only --all
    python refit.py --inputs-only --all --bio-dir ../bio

Each command checks 49 predictor matrices against stored SHA-256 digests. The first uses [CHELSA point values](Data_S1/CHELSA_predictors_at_points.csv). The second reads the WorldClim rasters at the original coordinates. The reports are `refits/CHELSA_input_check.json` and `refits/WorldClim_input_check.json`. To inspect one species in a spreadsheet, follow the [worked example](Data_S1/START_HERE.md#worldclim-inputs-for-one-species).

## Refit the paired models

Use a separate Python 3.11 environment with requirements.txt and PyTorch 2.7.1. The tested runtime used the CUDA 11.8 build. Use a compatible NVIDIA driver. These commands assume the training environment is active.

    python -m pip install -r requirements.txt
    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
    python refit.py
    python refit.py --bio-dir ../bio

By default both commands use *Asplenium hookerianum*, outer fold 0. Each fit uses the frozen training groups, training-only random forest guidance and three 60-epoch neural fits. The output compares the 479 test scores by sample identifier and label. Inspect refits/CHELSA_comparison.json and refits/WorldClim_comparison.json. Maximum absolute differences must be at most 1e-7 for RF and 1e-8 for B-RF-LCF. Hardware and library changes can affect fitted values.

Select another fold with `--species "Aciphylla aurea" --fold 1` or run all 245 folds per product as follows.

    python refit.py --all --out chelsa_runs
    python refit.py --all --bio-dir ../bio --out worldclim_runs

Completed cases are reused after validation. Choose a new directory for an independent run. Keep the training outputs and locally acquired grids out of version control.

## Data and software

[Dataset sources](Data_S1/sources/DATA_SOURCES.csv) · [Main software packages, versions and licenses](Data_S1/software_inventory.csv) · [MIT license for author code](LICENSE_CODE_MIT.txt) · [Data use and attribution](LICENSES.md)
