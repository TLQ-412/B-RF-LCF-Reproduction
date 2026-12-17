# Data S1 | Sources and reuse

[Data register](DATA_SOURCES.csv) · [Software inventory](../software_inventory.csv) · [MIT notice for author code](LICENSE_CODE_MIT.txt) · [Repository terms](../../LICENSES.md)

The register lists the source versions used in the study. The files below identify the material available in this repository.

## Herbarium and climate records

- **Allan Herbarium (CHR), Landcare Research, version 1.228.** The [catalogue](https://ipt.landcareresearch.co.nz/resource?r=allan_herbarium) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The `license` column of [occurrences_named.csv](../occurrences_named.csv) retains [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/) links from the individual records. Cite the herbarium and retain the original record identifiers and rights fields.
- **WorldClim 2.1, 1970–2000.** [BIO1–BIO19, 30 arc-seconds](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip). The extraction code generates the values locally. Obtain the grids directly from [WorldClim](https://www.worldclim.org/data/worldclim21.html). The [provider terms](https://www.worldclim.org/about.html) require prior permission for redistribution and commercial use. The [comparison record](WORLDCLIM_ALL19_COMPARISON.json) and [species checksums](../example_fold/worldclim_input_matches.csv) document the grids and extracted matrices.
- **CHELSA-bioclim v2.1, 1981–2010.** [Dataset record](https://www.chelsa-climate.org/datasets/chelsa_bioclim), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [regional windows](../CHELSA_NZ_rasters/) and [point extracts](../CHELSA_predictors_at_points.csv) are linked by the [layer register](../predictor_sources.csv).

## Trait and survey sources

| Source | Study use | Terms |
| --- | --- | --- |
| Kramer-Walter et al., [Root, stem, and leaf traits and relationships with soil nutrients](https://doi.org/10.7931/V17P47) | Trait data in the archived analyses | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Richardson et al., [New Zealand Bark Thickness 2015](https://doi.org/10.7931/V1RP4W) | Bark trait data in the archived analyses | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Rossignaud, [Forest vegetation survey and adjacent land cover across spatial scales 2002–2007](https://doi.org/10.7931/4621-ys12) | Survey locations and linked land-cover context | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| McCarthy et al., [New Zealand Environmental Data Stack](https://doi.org/10.7931/m6rm-vz40), version 1.1 | Three environmental layers in the external benchmark | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Vanderhoorn et al., [modern vegetation survey data](https://doi.org/10.17608/k6.auckland.24164427.v2), version 2 | Nine-species presence–absence comparison | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Manaaki Whenua – Landcare Research, [LCDB WMS](https://maps.scinfo.org.nz/lcdb/wms?SERVICE=WMS&REQUEST=GetCapabilities), layer `lcdb_lcdb6` | Land-cover classes at survey locations | [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/) for service data |

The [input index](../../inputs/index.csv) locates the archived predictions and land-cover assignments. The survey locations and the LCDB attributes have separate terms. Preserve both sources when reusing covered material from a joined table.

## Taxonomic identifiers

The [species manifest](../species_manifest.csv) and [ITIS crosswalk](S20_ITIS_TSN_crosscheck.csv) link the model names to their authorities. Cite the relevant ITIS, GBIF, Flora of New Zealand or New Zealand Plant Conservation Network records when using those determinations. The [search evidence](ITIS_evidence.json) records both accepted and excluded candidates.
