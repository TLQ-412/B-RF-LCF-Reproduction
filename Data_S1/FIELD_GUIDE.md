# Fields and units

Import CSV files as comma-delimited text with a header row and a decimal point. Keep identifiers as text. In QGIS, set the X field to Longitude, the Y field to Latitude and the coordinate reference system to EPSG:4326. The decimal places preserve recorded values. Positional uncertainty is a separate field.

[Sample table](model_samples.csv) · [Predictor register](predictor_sources.csv) · [WorldClim extraction](START_HERE.md#worldclim-inputs-for-one-species) · [Data licenses](../LICENSES.md)

| Field | Interpretation |
|---|---|
| Species or species_name | Scientific name used for modeling, matched to Tables S17 and S20. |
| occurrenceID | Source record ID or generated background ID. One point can contribute model rows for several species. |
| Stable_Sample_ID | Sample key within a species. Join the score and sample tables with Species, Stable_Sample_ID and Outer_Fold. |
| Input_row | Zero-based position in the original input matrix for a species. Sort within species before computing array checksums. |
| Longitude, Latitude | East-positive longitude and north-positive latitude in WGS84 decimal degrees (EPSG 4326). |
| x, y | NZMG projected coordinates in metres (EPSG 27200) where supplied. |
| block_x, block_y | Integer floor of projected easting and northing divided by 100,000. They define the 100 km spatial groups. |
| coordinateUncertaintyInMeters | Unreported for 10,083 of 10,084 specimens. Blank for generated background points. |
| Observed or label | 1 for a specimen, 0 for sampled background. Occurrence records in occurrences_named.csv are all positive. A background row is not a confirmed absence. |
| Outer_Fold or Outer_Test_Fold | Zero-based index of the outer test fold. An observation is held out once per species. |
| Inner_val_outer_i | For outer fold i, 0 or 1 is the validation fold within the training set. A value of -1 denotes the outer test set. The remaining inner fold supplies the fit set. |
| bio1.tif … bio19.tif | Native-cell predictor fields in model order. The file name or the product prefix identifies the climate product. The locally generated WorldClim_model_rows.csv uses bio1.tif … bio19.tif. The joined CHELSA table uses CHELSA_Bio1 … CHELSA_Bio19. |
| WorldClim_B-RF-LCF, WorldClim_RF, CHELSA_B-RF-LCF, CHELSA_RF | Held-out scores. Each pair refers to one product. Scores describe relative environmental suitability in the presence–background sample. |
| AP, PR_AUC | Average precision, calculated with average_precision_score. |
| ROC_AUC | Area under the receiver operating characteristic curve. |
| ITIS_accepted_TSN | A blank means no verified assignment at species rank in the documented searches. The source identifier remains in Model_taxon_ID. Excluded candidates are not assignments. |

## Reading the model tables

Each 39-column table has 16 sample fields, 19 predictors and four held-out scores. The two block indices and five inner validation assignments belong to the sample fields. The two climate products share the same sample identifiers and scores. Only the 19 predictor columns change. For the first specimen in the worked example, match Stable_Sample_ID e32a2a246ff7b3bc40536929 under Asplenium hookerianum.

## Climate values and raster bands

The [layer register](predictor_sources.csv) lists file names, periods and band transforms. CHELSA columns are decoded values, computed as the stored value times the band scale plus the offset. Use the supplied GeoTIFF metadata for exact numerical replication. Do not apply the transformation a second time to CSV values. The native band masks mark 148 Bio12 values at 65535 as valid, equivalent to 828 species rows. See the [precipitation check](sources/PRECIPITATION_CEILING_QA.json).

The three bands of maps/paired_suitability_WGS84.tif give WorldClim, CHELSA and CHELSA minus WorldClim scores for the same model, species and fold. Figure S1 uses 416,993 shared cells. The scores are spatially correlated. The paired bootstrap resamples species, not cells.

## Interpreting the two products

The [CHELSA variable descriptions](https://www.chelsa-climate.org/datasets/chelsa_bioclim) and the storage conventions in the released GeoTIFFs serve different purposes. We used the decoded native values in both products. For BIO3, the CHELSA values are close to the ratio BIO2/BIO7, whereas WorldClim represents this ratio multiplied by 100. The CHELSA website describes the latter convention. The stored CHELSA values were decoded once, without any additional conversion. Do not compare their raw magnitudes as a temperature difference. BIO4 uses hundredths of a degree on the numerical scale of these data. BIO15 expresses a coefficient of variation. BIO16–BIO19 retain each product’s native quarterly precipitation convention. The reference periods also differ. The paired analysis assesses the combined product and period change.
