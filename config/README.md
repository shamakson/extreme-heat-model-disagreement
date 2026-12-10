# Historical Temperature Distributions and Projected Warming in Extreme Heat

This repository is organised into **two analysis workflows** and **seven main-figure plotting scripts and one supplementary figure entry point** for the manuscript *Separating projected warming and historical temperature distributions as sources of climate-model disagreement in future extreme heat*.

## Repository structure

```text
run.py
config/data_paths.example.json
workflows/
  observations/source/  # E-OBS reference, matched blocks, tail diagnostics
  cmip6/source/         # 22-model historical, SSP2–4.5, crossed, Figure 7
threshold_recruitment/   # documented reconstructed functions, original package not supplied
cmip6_inventory/        # 22 selected models and original 35-entry catalog
figures/
  01_observed_matched_climates.py
  02_observed_distribution.py
  03_identical_warming.py
  04_future_decomposition.py
  05_intermodel_spread.py
  06_crossed_attribution.py
  07_historical_model_evaluation.py
plot_supplementary.py             # single entry point for S1–S9
supplementary/source/             # original supplementary analysis scripts
```

## Install

```bash
conda env create -f environment.yml
conda activate extreme-heat-reproduction
cp config/data_paths.example.json config/data_paths.json
```

Edit `config/data_paths.json` and specify the **absolute path of the original E-OBS v31.0e daily NetCDF**. The workflow links that file to `data/raw/` without copying it. The CMIP6 workflow reads the Zarr URLs in `cmip6_inventory/cmip6_tas_historical_ssp245_inventory.csv` and does not require the raw archive in the GitHub repository.

**CMIP6 cloud sources:** the two ensemble members absent from the archived 35-entry selection are resolved **automatically** from the Pangeo cloud catalog when `python run.py cmip6` is executed. The resolver searches the exact manuscript-selected model/member/grid, pins the resulting URLs in the 22-model inventory, and refuses substitutions. No hand-entered data URL is required. If a selected member is not hosted in the catalog, the workflow reports that specific missing dataset rather than running a different member. See `cmip6_inventory/README.md`. If needed, set `cmip6_catalog_csv` in `config/data_paths.json` to a downloaded Pangeo catalog CSV; leave it empty to fetch the current cloud catalog directly.

## 1. Reproduce observational analyses (Figures 1–2)

```bash
python run.py observations
```

Executed in order: reference E-OBS JJA P95/EHD, strict AR6 × European-land mask, 0.5° warming curves, 1,000 one-to-one matching replicates, standard warm-tail diagnostics, and joint partial-rank analyses. Uses 1991–2020 JJA, local native-grid P95, fixed thresholds, 0–4°C shifts and at least 12 contributing native cells per observational block in the main matching analysis. The Natural Earth 1:50m country layer is downloaded by the original masking script if not cached.

## 2. Reproduce CMIP6 analyses (Figures 3–7)

```bash
python run.py cmip6
```

Executed in order: historical native-grid diagnostics (1985–2014), equal-warming counterfactuals, SSP2–4.5 future decomposition (2071–2100), common-grid response preparation, historical response curves, and **Figure 7 validation on JJA daily temperatures aggregated to 5° BEFORE P95 estimation**.


## Plot the seven final main figures

```bash
python run.py figures
# or a subset
python run.py figures 1 2
python run.py figures 3 4 5 6 7
```

These are **seven plotting scripts**, one per figure. All manuscript numerical results are loaded from generated observational or CMIP6 products. In particular, Figure 2's logarithmic-variance terms, three deeper-source-interval correlations, and historical-descriptor correlations are calculated upstream and loaded from four generated CSVs; they are no longer hard-coded in the plotting script.

## Supplementary Figures S1–S9

The single public entry point is `plot_supplementary.py`; it calls the original
research analysis scripts under `supplementary/source/`. Its nine PDF filenames
match the submitted Supplementary Information exactly.

```bash
python plot_supplementary.py --list
python plot_supplementary.py --dry-run --all
python plot_supplementary.py --all --resume
# or a subset
python plot_supplementary.py --figures S1 S2 S8 S9
python plot_supplementary.py --check
```

Run `python run.py observations` and `python run.py cmip6`, then the final
Figure 4 plotting script (`python run.py figures 4`) before generating the
supplementary figures. E-OBS must be linked in `config/data_paths.json`.
The S4 multi-member and S5 GWL analyses, and S6/S7 alternative-metric
analyses, fetch additional CMIP6 data from the cloud and may be computationally
expensive. `--resume` uses supported checkpoints.

S9 is generated from **unrounded**, data-derived `Fig7_validation_summary.json`,
not from the rounded numbers printed in the manuscript. S4 panel c uses the
symbol X, while its internal original variable remains named `R`.
S3 and S8 use the cosine-latitude spatial weighting specified for the
crossed factorial analysis in the submitted Methods. Other original source
algorithms have been kept intact.

See `docs/SUPPLEMENTARY_FIGURE_MAP.md` for source scripts, input requirements,
published panel definitions and verification limits.

## Data availability and exclusions

Raw E-OBS and CMIP6 data are **not included**. GitHub does not need these large scientific archives. Input paths are configured locally; intermediate NetCDF and CSV output, local paths and the final figures are gitignored. The archived full 35-row catalog is retained only for source-tracing and is never substituted for the study's selected 22 models.

This repository contains the two analytical workflows, seven main plotting scripts, and a single supplementary plotting entry point with its source calculations. Older figure alternatives are excluded.

```bash
python run.py check
pytest -q tests
```

## Licensing

The author has not selected a license. Choose one before making the repository public; see `LICENSE-NOT-SET.md`.
