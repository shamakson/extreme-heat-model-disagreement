# Supplementary figure provenance

This map follows **Subthreshold_NC_v2-29.pdf**, main manuscript, and the final Supplementary Information captions. The figure identity is determined by the output PDF filenames used by the SI LaTeX.

**Every plotted value must come from the original observations, CMIP6 data, or computed diagnostics.** The historical standalone S9 script with rounded hard-coded values is deliberately excluded.

| Figure | Final SI PDF filename | Content | Generating scientific source | Required inputs |
|---|---|---|---|---|
| S1 | figureS1_nc_absolute_threshold_exceedance_expansion.pdf | Fixed absolute thresholds (25 / 27.5 degC): rank correlations, matched directionality and temperature-controlled partial ranks | 16_absolute_threshold_recruitment_robustness.py + 22_supplement_S6_absolute_threshold_controls.py | E-OBS reference diagnostics, source E-OBS daily file, Natural Earth boundaries |
| S2 | figureS2_percentile_threshold_exceedance_expansion.pdf | P90, P95, P97.5: 1 degree expansion share, match quartile response, geographic directional consistency | 11_threshold_sensitivity.py | E-OBS daily, strict reference diagnostics, Natural Earth boundaries |
| S3 | FigS_Fig5_ensemble_robustness.pdf | 22-model crossed-factorial leave-one-out sensitivity | 09_fig5_ensemble_robustness.py | Fig4_common_grid_future_decomposition.nc, shift-response NetCDF, 22-model inventory |
| S4 | FigS_multimember_internal_variability.pdf | 19 realisations across 5 models: ΔB, I, X, D | 10_multimember_internal_variability.py | CMIP6 Google Cloud; 22-model inventory and common-grid file |
| S5 | FigS_common_GWL_sensitivity.pdf | +2 degC GWL sensitivity relative to 1850–1900 | 11_common_gwl_sensitivity.py | CMIP6 piControl/historical/future data; inventory, common grid |
| S6 | FigS_metric_robustness_equalwarming_crossed.pdf | P95 exceedance frequency, persistent heat and P99 EHD controlled warming; 22x22 P95 frequency | 12_metric_robustness_compute.py + 12b_metric_robustness_plot.py | Additional daily CMIP6 cloud inputs, common-grid field |
| S7 | FigS_metric_robustness_future.pdf | Actual future changes in alternative extreme heat measures | 12_metric_robustness_compute.py + 12b_metric_robustness_plot.py | Shares metric analysis outputs with S6 |
| S8 | Supp_variance_diagnostics_revised.pdf | Original-pairing vs crossed variance; signed variance allocations for simulated futures | new_fig6_sup2.py (cos-latitude weights) | Final Fig4 common-grid NetCDF and crossed shift response |
| S9 | FigS9_clean.pdf | Model- and institution-held-out validation | plot_supplementary.py (data-driven S9 panel) | Unrounded diagnostics/ensemble/Fig7_validation_summary.json |

## Critical methodological alignment

- Observational analysis: E-OBS v31.0e, 1991–2020 JJA, 0.5° diagnostic blocks, locally fixed historical P95, 1,000 randomised matchings.
- Global CMIP6 analyses: 22 model-selected historical simulations, 1985–2014, each grid cell's fixed warmest historical three-month season; SSP2–4.5, 2071–2100.
- Supplementary S3/S8 and manuscript Figure 6: cosine-latitude weighted common 5° crossed cells with complete 22-model support. This differs from model-native diagnostic aggregation weights.
- Supplementary S4: expansion is **X**. The pre-existing CSV/NetCDF variable `R` is an internal legacy name for the same quantity and has not been renamed in calculations.
- Supplementary S9: computed from the same 22 model-level errors and 14 institution groups as final main Figure 7, with daily 5° JJA temperatures aggregated **before** historical P95 estimation. Percent improvements are calculated from unrounded RMSE values, not the three-decimal manuscript display.
- Reproducing numerical outputs, especially the published crossed fractions and group-validation RMSEs, requires running on the original raw data and comparing output diagnostics with the manuscript. Passing Python syntax tests alone is not a scientific reproduction check.

## Commands

```bash
python plot_supplementary.py --list
python plot_supplementary.py --dry-run --all
python plot_supplementary.py --all --resume
python plot_supplementary.py --figures S1 S2
python plot_supplementary.py --figures S3 S8 S9
python plot_supplementary.py --check
```

All nine PDF outputs are in `figures/supplementary/`; missing raw data will cause an explicit error. The `--skip-existing` option does not assert that a previously generated file agrees numerically with the final manuscript.
