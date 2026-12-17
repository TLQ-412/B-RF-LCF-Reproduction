# Licenses and attribution

## What can I download and reuse?

**Academic access is free.** Download the repository for the study records, survey inputs, regional CHELSA layers, analysis code, model results and supplementary materials. Run `Review_WorldClim.cmd` or `python review.py inputs` to obtain the original WorldClim grids from the provider and reconstruct the model table locally.

**To reuse the materials**, credit the original data providers and retain record identifiers and license notices where required. The forest survey data are for noncommercial use with attribution. Ask WorldClim for permission before redistributing its data. You may modify and share the authors' software if you keep the MIT license and copyright notice. The table below links to each source's terms.

## Research code

The authors release their software and its accompanying software documentation under the [MIT License](LICENSE_CODE_MIT.txt). Include the copyright and permission notices in copies or substantial portions of the software. The second [copy of the notice](Data_S1/sources/LICENSE_CODE_MIT.txt) accompanies Data S1.

## Research data

The [source register](Data_S1/sources/DATA_SOURCES.csv) identifies nine sources. The [component guide](Data_S1/sources/ARCHIVE_COMPONENT_LICENCES.md) connects each source to the files and analyses in this repository. Each source retains its own terms. The code license grants no additional rights over data, third-party software or botanical references.

| Material | Terms for reuse |
| --- | --- |
| Allan Herbarium (CHR) | The [provider catalogue](https://ipt.landcareresearch.co.nz/resource?r=allan_herbarium) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All 10,084 [specimen records](Data_S1/occurrences_named.csv) link to [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/). Keep the record identifiers, attribution and individual license links. |
| WorldClim 2.1 | [WorldClim](https://www.worldclim.org/about.html) permits academic and other noncommercial use. Redistribution or commercial use requires prior permission. The provider separately permits maps in academic articles. |
| CHELSA-bioclim v2.1 | The [provider](https://www.chelsa-climate.org/datasets/chelsa_bioclim) specifies [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The regional windows retain the native grid. Point values include the band scale and offset. |
| Plant traits, NZEnvDS and the nine-species survey | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the relevant dataset and version, retain the license link and identify changes. |
| Forest vegetation survey | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve attribution and the noncommercial restriction when reusing covered survey material, including the locations used in spatial joins. |
| LCDB land cover | The [WMS capabilities](https://maps.scinfo.org.nz/lcdb/wms?SERVICE=WMS&REQUEST=GetCapabilities) identify [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/) for the spatial data served. Track the survey terms separately for joined records. |

### WorldClim files

[Download WorldClim BIO1–BIO19 (ZIP, 10.4 GB)](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip) · [WorldClim 2.1 data page](https://www.worldclim.org/data/worldclim21.html) · [Terms of use](https://www.worldclim.org/about.html)

The analysis uses the 1970–2000 bioclimatic normals at 30 arc-seconds. The repository supplies the coordinates and reference checksums. The analysis obtains the original grids from WorldClim and creates the model table locally. Separate provider terms apply to the grids and extracted values. See the [input checks](README.md#check-the-input-matrices).

### Software dependencies

The [software inventory](Data_S1/software_inventory.csv) lists the package versions, uses, licenses and release pages for the analysis and model training. Install dependencies from their publishers. Their distributions include the applicable notices, including those for bundled components. The CUDA runtime has separate [NVIDIA terms](https://docs.nvidia.com/cuda/eula/index.html).

## Supplementary training files

The [input guide](training/extended/README.md) identifies reduced CHR samples, derived grid indices, pseudonymous survey keys, LCDB classes, nine-species survey observations and spatial partitions. Retain the original sources and attribution in [DATA_SOURCES.csv](Data_S1/sources/DATA_SOURCES.csv). Forest data retain the noncommercial restriction. WorldClim grids and feature matrices are reconstructed locally and remain subject to the provider's terms.
