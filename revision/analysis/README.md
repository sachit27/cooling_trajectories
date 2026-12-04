# Journal revision analyses

From the repository root, run the baseline first and then the 13 revision
analyses. The baseline runner validates its inputs before computing results.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r revision/analysis/requirements-verified.txt
MPLBACKEND=Agg python pipeline/run_analysis.py
python revision/analysis/robustness_analyses.py
MPLBACKEND=Agg python revision/analysis/robustness_figures.py
```

The revision scripts write their results to `outputs_revision/robustness/`
and their four figures to `figures/robustness/`. Set `REV_OUT` to use a
different results directory. To run a subset, pass section names, for example
`python revision/analysis/robustness_analyses.py covgp traits`. The default
run uses 3,000 calendar-block bootstrap resamples, 300 station-trait block
resamples and 10,000 random-weight draws.

Compare the regenerated `robustness_numbers.json` with the
[reference values](reference_results/robustness_numbers.json). A JSON `null`
marks a cooling-delay median that could not be estimated. The audit used
Python 3.12.8 and the package versions listed in
[`requirements-verified.txt`](requirements-verified.txt). The fresh baseline
reproduced the reported results. A change of one scenario selection for each
of two cells shifted a diagnostic rank correlation from 0.81559 to 0.81539.
The baseline selection, overlap with the dusk selection and set of stable
cells were identical.

## Spatial inputs

The modelling code uses the original prepared 100 m grid, plus two tables
of spatial measurements extracted for the revision. The input validator
checks the SHA-256 of all three tables.

- [Elevation](../../data/inputs/revision_dem_elevation.csv) is the mean
  of swissALTI3D 2 m pixels within 50 m of the station and screening-cell
  coordinates. The [tile manifest](../data/swissalti3d_2m/manifest.csv)
  lists the swisstopo 2026 tile URLs and checksums.
- [Buffer covariates](../../data/inputs/revision_buffer_covariates.csv)
  give the canopy and building fractions within 100, 250 and 500 m of
  the stations and their matched grid-cell centres. Building fractions use
  [swisstopo swissTLM3D 2.4](../data/buildings/source.txt) polygons.
  Canopy fractions use pixels at least 3 m high from Meta and World
  Resources Institute's 2026 CHMv2 product (source imagery © Vantor).
  The raster was accessed on 1 October 2026 under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [CHMv2 catalogue](https://registry.opendata.aws/dataforgood-fb-forestsv2/)
  · [Raster URL and checksum](../data/meta_chmv2_download.json).

The extraction functions remain in `robustness_analyses.py`. To rerun
them from the source data in a separate checkout, remove the two extracted
tables from that checkout after running the baseline and place the rasters
and clipped footprint GeoPackage at the locations defined in the script.
For the main screening grid, the archived population records match the
[Canton of Zurich's GIS-ZH 63.1 grid](https://geolion.zh.ch/geodatensatz/1966)
for 31 December 2025. A historical building-file inventory matches the
May 2024 swissBUILDINGS3D 2.0 release. The archived input values are
reproducible from the prepared grid. The earlier workflow that produced
every attribute in that grid is only partially documented.

After running the baseline, use `python revision/analysis/robustness_analyses.py n15` to refit the map and repeat the screening and temporal comparisons after excluding N15’s 2021 readings. The reference registry includes 46 values for this check.
